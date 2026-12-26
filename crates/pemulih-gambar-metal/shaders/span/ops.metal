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

// Winograd F(2x2, 3x3) upsampler for SPAN: Cin=48 -> Cout=16 (zero 32-ch padding).
// 4x4 output 2x2 tiles (M=16), 2 simdgroups (64 threads) -> N=8 each (total 16).
// Reuses U[16, 16, 48] layout from append_ohwi_winograd_*.
static inline float4 up_bt_col(float4 d0, float4 d1, float4 d2, float4 d3, int u) {
    if (u == 0) return d0 - d2;
    if (u == 1) return d1 + d2;
    if (u == 2) return d2 - d1;
    return d1 - d3;
}

static inline void up_accum_row(
    float m0, float m1, float m2, float m3, int u,
    thread float& o00, thread float& o01, thread float& o10, thread float& o11
) {
    float t0 = m0 + m1 + m2;
    float t1 = m1 - m2 - m3;
    if (u == 0) { o00 += t0; o01 += t1; }
    else if (u == 1) { o00 += t0; o01 += t1; o10 += t0; o11 += t1; }
    else if (u == 2) { o00 += t0; o01 += t1; o10 -= t0; o11 -= t1; }
    else { o10 -= t0; o11 -= t1; }
}

template <typename T, typename SGMat, bool FloatBias>
static void span_winograd_up_impl(
    device T* data,
    device const uint* packed,
    constant Push& op,
    uint3 tg,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup T* patch_raw,
    threadgroup T* V_raw
) {
    constexpr int TX = 4, TY = 4, TILES = 16, IN = 10, CIN = 48, COUT = 16, THREADS = 64;
    // FP32 K-tile: patch (9,600 B) + V[4][16][24] (6,144 B) = 15,744 B (< 16 KB).
    constexpr int KT = is_same_v<T, half> ? CIN : 24;
    int tiles_x = (op.w + 1) / 2;
    int tiles_y = (op.h + 1) / 2;
    int bx = (tiles_x + TX - 1) / TX;
    int by = (tiles_y + TY - 1) / TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int origin_x = tile_bx * (2 * TX);
    int origin_y = tile_by * (2 * TY);
    int in_base = op.offsets.x + image * op.h * op.w * CIN;
    int row_stride = op.w * CIN;

    threadgroup T (*patch)[IN][KT] = reinterpret_cast<threadgroup T (*)[IN][KT]>(patch_raw);
    threadgroup T (*V)[TILES][KT] = reinterpret_cast<threadgroup T (*)[TILES][KT]>(V_raw);

    constexpr int SLICE_ELEMS = COUT * CIN;
    device const T* U_base = reinterpret_cast<device const T*>(packed + (op.weights.x >> 2));
    int sg_n = int(sg_id) * 8;

    float o00[2][2] = {{0, 0}, {0, 0}};
    float o01[2][2] = {{0, 0}, {0, 0}};
    float o10[2][2] = {{0, 0}, {0, 0}};
    float o11[2][2] = {{0, 0}, {0, 0}};

    constexpr int TOTAL_V4 = IN * IN * (KT / 4);
    constexpr int TX_ITEMS = TILES * (KT / 4);

    for (int k0 = 0; k0 < CIN; k0 += KT) {
        for (int i = int(tid); i < TOTAL_V4; i += THREADS) {
            int c4 = i % (KT / 4);
            int px_idx = i / (KT / 4);
            int lx = px_idx % IN;
            int ly = px_idx / IN;
            int y = origin_y + ly - 1;
            int x = origin_x + lx - 1;
            vec<T, 4> val = vec<T, 4>(0);
            if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
                int addr = in_base + y * row_stride + x * CIN + k0 + c4 * 4;
                val = *reinterpret_cast<device const vec<T, 4>*>(data + addr);
            }
            *reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ly][lx][c4 * 4]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int u = 0; u < 4; ++u) {
            for (int item = int(tid); item < TX_ITEMS; item += THREADS) {
                int t_idx = item / (KT / 4);
                int tch = (item % (KT / 4)) * 4;
                int ty_l = (t_idx / TX) * 2;
                int tx_l = (t_idx % TX) * 2;
                float4 b[4];
                for (int ix = 0; ix < 4; ++ix) {
                    float4 r = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 0][tx_l + ix][tch]));
                    float4 s = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 1][tx_l + ix][tch]));
                    float4 q = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 2][tx_l + ix][tch]));
                    float4 p = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 3][tx_l + ix][tch]));
                    b[ix] = up_bt_col(r, s, q, p, u);
                }
                *reinterpret_cast<threadgroup vec<T, 4>*>(&V[0][t_idx][tch]) = vec<T, 4>(b[0] - b[2]);
                *reinterpret_cast<threadgroup vec<T, 4>*>(&V[1][t_idx][tch]) = vec<T, 4>(b[1] + b[2]);
                *reinterpret_cast<threadgroup vec<T, 4>*>(&V[2][t_idx][tch]) = vec<T, 4>(b[2] - b[1]);
                *reinterpret_cast<threadgroup vec<T, 4>*>(&V[3][t_idx][tch]) = vec<T, 4>(b[1] - b[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float mv[2][4][2];
            for (int v = 0; v < 4; ++v) {
                simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                device const T* U_slice = U_base + (u * 4 + v) * SLICE_ELEMS + sg_n * CIN + k0;
                #pragma clang loop unroll(full)
                for (int k = 0; k < KT; k += 8) {
                    SGMat a0, a1, b;
                    simdgroup_load(a0, &V[v][0][k], KT, ulong2(0, 0), false);
                    simdgroup_load(a1, &V[v][8][k], KT, ulong2(0, 0), false);
                    simdgroup_load(b, U_slice + k, CIN, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, a0, b, acc0);
                    simdgroup_multiply_accumulate(acc1, a1, b, acc1);
                }
                auto t0 = acc0.thread_elements();
                auto t1 = acc1.thread_elements();
                mv[0][v][0] = t0[0]; mv[0][v][1] = t0[1];
                mv[1][v][0] = t1[0]; mv[1][v][1] = t1[1];
            }
            for (int mi = 0; mi < 2; ++mi) {
                up_accum_row(mv[mi][0][0], mv[mi][1][0], mv[mi][2][0], mv[mi][3][0], u,
                             o00[mi][0], o01[mi][0], o10[mi][0], o11[mi][0]);
                up_accum_row(mv[mi][0][1], mv[mi][1][1], mv[mi][2][1], mv[mi][3][1], u,
                             o00[mi][1], o01[mi][1], o10[mi][1], o11[mi][1]);
            }
            if (!(k0 + KT >= CIN && u == 3)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sg_stage = reinterpret_cast<threadgroup float*>(patch_raw) + sg_id * 64;
    int lr = int(lane) / 4;
    int lc = int(lane % 4) * 2;
    int st_idx = lr * 8 + lc;
    int col = sg_n + lc;
    float b0 = op.weights.y >= 0 ? param<FloatBias>(packed, op.weights.y, col) : 0.0f;
    float b1 = op.weights.y >= 0 ? param<FloatBias>(packed, op.weights.y, col + 1) : 0.0f;
    int out_base = op.output_offset + image * op.h * op.w * COUT;

    for (int mi = 0; mi < 2; ++mi) {
        int tile = mi * 8 + lr;
        int py_t = origin_y + (tile / TX) * 2;
        int px_t = origin_x + (tile % TX) * 2;
        for (int corner = 0; corner < 4; ++corner) {
            simdgroup_float8x8 m;
            m.thread_elements()[0] = (corner == 0 ? o00 : corner == 1 ? o01 : corner == 2 ? o10 : o11)[mi][0];
            m.thread_elements()[1] = (corner == 0 ? o00 : corner == 1 ? o01 : corner == 2 ? o10 : o11)[mi][1];
            simdgroup_store(m, sg_stage, 8, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            int py = py_t + (corner >> 1);
            int px = px_t + (corner & 1);
            if (py < op.h && px < op.w) {
                float v0 = sg_stage[st_idx] + b0;
                float v1 = sg_stage[st_idx + 1] + b1;
                int rel = (py * op.w + px) * COUT + col;
                if constexpr (is_same_v<T, half>) {
                    *reinterpret_cast<device half2*>(data + out_base + rel) = half2(half(v0), half(v1));
                } else {
                    *reinterpret_cast<device float2*>(data + out_base + rel) = float2(v0, v1);
                }
            }
            if (!(mi == 1 && corner == 3)) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void span_winograd_up_f16(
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
    threadgroup half patch[10 * 10 * 48];
    threadgroup half V[4 * 16 * 48];
    span_winograd_up_impl<half, simdgroup_half8x8, false>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void span_winograd_up_mixed(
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
    threadgroup half patch[10 * 10 * 48];
    threadgroup half V[4 * 16 * 48];
    span_winograd_up_impl<half, simdgroup_half8x8, true>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void span_winograd_up_f32(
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
    threadgroup float patch[10 * 10 * 24];
    threadgroup float V[4 * 16 * 24];
    span_winograd_up_impl<float, simdgroup_float8x8, true>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}
