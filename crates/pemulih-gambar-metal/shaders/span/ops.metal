#include "../common/math.h"
#include "../common/tiling_helpers.h"

// SPAN non-Winograd ops:
// - PackRgb / fused PackRgbTiled (planar or uint8 page -> NHWC 8ch zero-padded)
// - MixAdd48 (out += W0 * first + W1 * saved + W2 * hidden, 3x 1x1 48->48 fused)
// - ShuffleRgb / fused ShuffleCopyTiled / ShufflePlanarTiled (NHWC 16ch -> 2x RGB)

template <typename T>
static void span_pack_rgb_impl(
    device T* data,
    device const float* rgb_in,
    constant Push& op,
    uint gid
) {
    int plane = op.h * op.w;
    int i = int(gid);
    if (i >= op.batch * plane) return;
    int n = i / plane;
    int rem = i - n * plane;
    int src = op.offsets.x + n * 3 * plane + rem;
    int dst = op.output_offset + i * 8;
    store4(data, dst, float4(rgb_in[src], rgb_in[src + plane], rgb_in[src + 2 * plane], 0.0f), op.mixed);
    store4(data, dst + 4, float4(0.0f), op.mixed);
}

kernel void span_pack_rgb_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_out;
    span_pack_rgb_impl<half>(data, rgb_in, op, gid);
}

kernel void span_pack_rgb_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_out;
    span_pack_rgb_impl<float>(data, rgb_in, op, gid);
}

// Fused tiling_extract + PackRgb (reads uint8 page directly into NHWC 8ch).
template <typename T>
static void span_pack_tiled_impl(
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

    int width = grid.width;
    int height = grid.height;
    uint tile = uint(first_column) + uint(slot);
    int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, width,
                           grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even);
    int top = tile_origin(grid.row + first_row + int(tile / uint(grid.columns)), grid.page_rows, height,
                          grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even);
    int px_in = left - grid.context + x;
    int py_in = top - grid.context + y;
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

kernel void span_pack_tiled_f16(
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
    span_pack_tiled_impl<half>(data, page_bytes, args_raw, op, tg, lane, lut);
}

kernel void span_pack_tiled_f32(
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
    span_pack_tiled_impl<float>(data, page_bytes, args_raw, op, tg, lane, lut);
}

// Fused 1x1 mix addition for SPAN:
//   data[output_offset] += W0 * data[offsets.x] + W1 * data[offsets.y] + W2 * data[offsets.z]
// Uses 6 simdgroups (192 threads), M=8 pixels per threadgroup (N=48 = 6 x 8).
// Wait: M=16 pixels (1 row per SG? 6 SGs x 2 M-blocks) reuses weights 2x!
template <typename T, typename SGMat>
static void span_mix_add48_impl(
    device T* data,
    device const uint* packed,
    constant Push& op,
    uint3 tg,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup T* a_stage,
    threadgroup float* c_stage
) {
    constexpr int C = 48;
    constexpr int M_BLOCK = 16;
    int pixels = op.batch * op.h * op.w;
    int m0 = int(tg.x) * M_BLOCK;
    if (m0 >= pixels) return;
    int valid_m = min(M_BLOCK, pixels - m0);
    int sg_n = int(sg_id) * 8; // 0, 8, ..., 40

    int in_offs[3] = {op.offsets.x, op.offsets.y, op.offsets.z};
    int w_offs[3] = {op.weights.x, op.weights.y, op.weights.z};

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int s = 0; s < 3; ++s) {
        // Load [M_BLOCK, 48] input into TG memory (768 elems).
        for (int i = int(tid); i < M_BLOCK * C; i += 192) {
            int r = i / C;
            int c = i - r * C;
            a_stage[i] = (r < valid_m) ? data[in_offs[s] + (m0 + r) * C + c] : T(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const T* W = reinterpret_cast<device const T*>(packed + (w_offs[s] >> 2)) + sg_n * C;
        #pragma clang loop unroll(full)
        for (int k = 0; k < C; k += 8) {
            SGMat a0, a1, b;
            simdgroup_load(a0, a_stage + k, C, ulong2(0, 0), false);
            simdgroup_load(a1, a_stage + 8 * C + k, C, ulong2(0, 0), false);
            simdgroup_load(b, W + k, C, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, a0, b, acc0);
            simdgroup_multiply_accumulate(acc1, a1, b, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* stage = c_stage + sg_id * 64;
    int lr = int(lane) / 4;
    int lc = int(lane % 4) * 2;
    int st_idx = lr * 8 + lc;
    int col = sg_n + lc;

    for (int mi = 0; mi < 2; ++mi) {
        simdgroup_store(mi == 0 ? acc0 : acc1, stage, 8, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        int row = m0 + mi * 8 + lr;
        if (row < pixels) {
            int rel = op.output_offset + row * C + col;
            float v0 = float(data[rel]) + stage[st_idx];
            float v1 = float(data[rel + 1]) + stage[st_idx + 1];
            if constexpr (is_same_v<T, half>) {
                *reinterpret_cast<device half2*>(data + rel) = half2(half(v0), half(v1));
            } else {
                *reinterpret_cast<device float2*>(data + rel) = float2(v0, v1);
            }
        }
        if (mi == 0) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void span_mix_add48_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half a_stage[16 * 48];
    threadgroup float c_stage[6 * 64];
    span_mix_add48_impl<half, simdgroup_half8x8>(data, packed, op, tg, tid, sg_id, lane, a_stage, c_stage);
}

kernel void span_mix_add48_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float a_stage[16 * 48];
    threadgroup float c_stage[6 * 64];
    span_mix_add48_impl<float, simdgroup_float8x8>(data, packed, op, tg, tid, sg_id, lane, a_stage, c_stage);
}

// ShuffleRgb: [N, ih, iw, 16] -> planar FP32 [N, 3, 2*ih, 2*iw]
template <typename T>
static void span_shuffle_rgb_impl(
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
    int lane_ch = c * 4 + (y & 1) * 2 + (x & 1);
    int src = op.offsets.x + ((n * op.input_h + (y >> 1)) * op.input_w + (x >> 1)) * 16 + lane_ch;
    rgb_out[op.output_offset + i] = load_act(data, src);
}

kernel void span_shuffle_rgb_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_in;
    span_shuffle_rgb_impl<half>(data, rgb_out, op, gid);
}

kernel void span_shuffle_rgb_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_in;
    span_shuffle_rgb_impl<float>(data, rgb_out, op, gid);
}

// Fused ShuffleRgb + tiling_copy (ov == 0) or planar float output (ov > 0).
template <typename T>
static void span_shuffle_tiled_impl(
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
    int base = op.offsets.x + ((slot * op.input_h + (y >> 1)) * op.input_w + (x >> 1)) * 16;
    int sub = (y & 1) * 2 + (x & 1);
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

kernel void span_shuffle_copy_tiled_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    span_shuffle_tiled_impl<half>(data, page_bytes, args_raw, nullptr, op, tg, lane);
}

kernel void span_shuffle_copy_tiled_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    span_shuffle_tiled_impl<float>(data, page_bytes, args_raw, nullptr, op, tg, lane);
}

kernel void span_shuffle_planar_tiled_f16(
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
    span_shuffle_tiled_impl<half>(data, page_bytes, args_raw, planar_out, op, tg, lane);
}

kernel void span_shuffle_planar_tiled_f32(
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
    span_shuffle_tiled_impl<float>(data, page_bytes, args_raw, planar_out, op, tg, lane);
}
