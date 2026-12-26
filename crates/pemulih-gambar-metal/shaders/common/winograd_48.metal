#include "math.h"

// Winograd F(2x2, 3x3) convolutions for Cin=48, Cout=48 (optional fused SiLU)
// and Cin=48, Cout=96 with fused TanhGate (+ optional middle skip).
//
// Transformed filter layout (computed on host): U[uv=16, Cout, Cin=48] row-major,
// so each (u, v) slice is [Cout, 48] matching OHWI transpose=true for simdgroup_load
// and mpp::tensor_ops::matmul2d with zero repacking.
//
// Block geometry: TX=4, TY=4 output 2x2 tiles per threadgroup (T=16 tiles, 8x8 output px).
// Halo input patch: 10x10 pixels x 48 channels.
//   FP16/Mixed: input_patch (9,600 B) + V[4][16][48] (6,144 B) = 15,744 B (< 16 KB, high occupancy!).
//               6 simdgroups (192 threads), 1 N=8 block per simdgroup, hardware simdgroup_float8x8.
//   FP32:       K-tiled in W48_F32_KT=24 channel chunks: input_patch (9,600 B) + V[4][16][24] (6,144 B)
//               = 15,744 B (< 16 KB, double occupancy vs the 31,488 B full-Cin layout).
//               6 simdgroups (192 threads), hardware simdgroup_float8x8, 2 K-passes.

constexpr constant int W48_TX = 4;
constexpr constant int W48_TY = 4;
constexpr constant int W48_T = W48_TX * W48_TY; // 16 tiles
constexpr constant int W48_IN_W = 2 * W48_TX + 2; // 10
constexpr constant int W48_IN_H = 2 * W48_TY + 2; // 10
constexpr constant int W48_C = 48;
constexpr constant int W48_F32_KT = 24; // divides W48_C and is a multiple of 8

static inline float4 wino_bt_col(float4 d0, float4 d1, float4 d2, float4 d3, int u) {
    if (u == 0) return d0 - d2;
    if (u == 1) return d1 + d2;
    if (u == 2) return d2 - d1;
    return d1 - d3;
}

static inline float4 wino_in_row(float4 v) {
    return float4(v.x - v.z, v.y + v.z, v.z - v.y, v.y - v.w);
}

static inline void wino_accum_row(
    float m0, float m1, float m2, float m3, int u,
    thread float& o00, thread float& o01, thread float& o10, thread float& o11
) {
    float t0 = m0 + m1 + m2;
    float t1 = m1 - m2 - m3;
    if (u == 0) {
        o00 += t0;
        o01 += t1;
    } else if (u == 1) {
        o00 += t0;
        o01 += t1;
        o10 += t0;
        o11 += t1;
    } else if (u == 2) {
        o00 += t0;
        o01 += t1;
        o10 -= t0;
        o11 -= t1;
    } else {
        o10 -= t0;
        o11 -= t1;
    }
}

template <bool FloatBias, bool FuseTanh>
static void winograd48_sg_impl(
    device half* data,
    device const uint* packed,
    constant Push& op,
    uint3 tg,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup half* patch_raw,
    threadgroup half* V_raw
) {
    constexpr int THREADS = 192; // 6 simdgroups
    int tiles_x = (op.w + 1) / 2;
    int tiles_y = (op.h + 1) / 2;
    int bx = (tiles_x + W48_TX - 1) / W48_TX;
    int by = (tiles_y + W48_TY - 1) / W48_TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int origin_x = tile_bx * (2 * W48_TX);
    int origin_y = tile_by * (2 * W48_TY);
    int in_base = op.offsets.x + image * op.h * op.w * W48_C;
    int row_stride = op.w * W48_C;

    threadgroup half (*patch)[W48_IN_W][W48_C] =
        reinterpret_cast<threadgroup half (*)[W48_IN_W][W48_C]>(patch_raw);
    threadgroup half (*V)[W48_T][W48_C] =
        reinterpret_cast<threadgroup half (*)[W48_T][W48_C]>(V_raw);

    // Load 10x10x48 input patch cooperatively using half4 (100 * 12 = 1200 half4s).
    constexpr int TOTAL_H4 = W48_IN_H * W48_IN_W * (W48_C / 4);
    for (int i = int(tid); i < TOTAL_H4; i += THREADS) {
        int c4 = i % (W48_C / 4);
        int px_idx = i / (W48_C / 4);
        int lx = px_idx % W48_IN_W;
        int ly = px_idx / W48_IN_W;
        int y = origin_y + ly - 1;
        int x = origin_x + lx - 1;
        half4 val = half4(0.0h);
        if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
            int addr = in_base + y * row_stride + x * W48_C + c4 * 4;
            device const half2* p = reinterpret_cast<device const half2*>(data + addr);
            val = half4(p[0], p[1]);
        }
        *reinterpret_cast<threadgroup half4*>(&patch[ly][lx][c4 * 4]) = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int COUT = FuseTanh ? 96 : 48;
    constexpr int SLICE_ELEMS = COUT * W48_C;
    device const half* U_base = reinterpret_cast<device const half*>(packed + (op.weights.x >> 2));
    int sg_n = int(sg_id) * 8;

    // Output accumulators in registers: 2 M-blocks (tiles 0..8 and 8..16) x 4 (2x2 px).
    // Each thread holds 2 floats per 8x8 simdgroup_float8x8.
    float o00[2][2] = {{0, 0}, {0, 0}};
    float o01[2][2] = {{0, 0}, {0, 0}};
    float o10[2][2] = {{0, 0}, {0, 0}};
    float o11[2][2] = {{0, 0}, {0, 0}};
    float g00[2][2] = {{0, 0}, {0, 0}};
    float g01[2][2] = {{0, 0}, {0, 0}};
    float g10[2][2] = {{0, 0}, {0, 0}};
    float g11[2][2] = {{0, 0}, {0, 0}};

    // Transform helper mapping: 192 threads = 16 tiles x 12 (half4 channel groups).
    int t_idx = int(tid) / 12;
    int c4_idx = int(tid) % 12;
    int ty_l = (t_idx / W48_TX) * 2;
    int tx_l = (t_idx % W48_TX) * 2;
    int ch = c4_idx * 4;

    for (int u = 0; u < 4; ++u) {
        // Compute row u of B^T d B for all 4 columns v = 0..3 and store into V[v][t][ch..ch+4].
        float4 r0 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + 0][ch]));
        float4 r1 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + 1][ch]));
        float4 r2 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + 2][ch]));
        float4 r3 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + 3][ch]));
        float4 s0 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + 0][ch]));
        float4 s1 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + 1][ch]));
        float4 s2 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + 2][ch]));
        float4 s3 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + 3][ch]));
        float4 q0 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + 0][ch]));
        float4 q1 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + 1][ch]));
        float4 q2 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + 2][ch]));
        float4 q3 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + 3][ch]));
        float4 p0 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + 0][ch]));
        float4 p1 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + 1][ch]));
        float4 p2 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + 2][ch]));
        float4 p3 = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + 3][ch]));

        float4 b0 = wino_bt_col(r0, s0, q0, p0, u);
        float4 b1 = wino_bt_col(r1, s1, q1, p1, u);
        float4 b2 = wino_bt_col(r2, s2, q2, p2, u);
        float4 b3 = wino_bt_col(r3, s3, q3, p3, u);

        // Apply B^T row-wise (across the 4 x-positions) for each of the 4 channels.
        *reinterpret_cast<threadgroup half4*>(&V[0][t_idx][ch]) = half4(b0 - b2);
        *reinterpret_cast<threadgroup half4*>(&V[1][t_idx][ch]) = half4(b1 + b2);
        *reinterpret_cast<threadgroup half4*>(&V[2][t_idx][ch]) = half4(b2 - b1);
        *reinterpret_cast<threadgroup half4*>(&V[3][t_idx][ch]) = half4(b1 - b3);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load each U_slice[k] once and multiply against both M-blocks (mi=0, mi=1)
        // to cut L1/device weight loads in half. Separate val and gate passes avoid
        // register pressure in FuseTanh.
        float mv[2][4][2];
        float mg[2][4][2];
        for (int v = 0; v < 4; ++v) {
            simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const half* U_slice = U_base + (u * 4 + v) * SLICE_ELEMS + sg_n * W48_C;
            #pragma clang loop unroll(full)
            for (int k = 0; k < W48_C; k += 8) {
                simdgroup_half8x8 a0, a1, b;
                simdgroup_load(a0, &V[v][0][k], W48_C, ulong2(0, 0), false);
                simdgroup_load(a1, &V[v][8][k], W48_C, ulong2(0, 0), false);
                simdgroup_load(b, U_slice + k, W48_C, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a0, b, acc0);
                simdgroup_multiply_accumulate(acc1, a1, b, acc1);
            }
            auto te0 = acc0.thread_elements();
            auto te1 = acc1.thread_elements();
            mv[0][v][0] = te0[0]; mv[0][v][1] = te0[1];
            mv[1][v][0] = te1[0]; mv[1][v][1] = te1[1];
            if constexpr (FuseTanh) {
                simdgroup_float8x8 gacc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 gacc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                device const half* Ug_slice = U_slice + 48 * W48_C;
                #pragma clang loop unroll(full)
                for (int k = 0; k < W48_C; k += 8) {
                    simdgroup_half8x8 a0, a1, b;
                    simdgroup_load(a0, &V[v][0][k], W48_C, ulong2(0, 0), false);
                    simdgroup_load(a1, &V[v][8][k], W48_C, ulong2(0, 0), false);
                    simdgroup_load(b, Ug_slice + k, W48_C, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(gacc0, a0, b, gacc0);
                    simdgroup_multiply_accumulate(gacc1, a1, b, gacc1);
                }
                auto gte0 = gacc0.thread_elements();
                auto gte1 = gacc1.thread_elements();
                mg[0][v][0] = gte0[0]; mg[0][v][1] = gte0[1];
                mg[1][v][0] = gte1[0]; mg[1][v][1] = gte1[1];
            }
        }
        for (int mi = 0; mi < 2; ++mi) {
            wino_accum_row(mv[mi][0][0], mv[mi][1][0], mv[mi][2][0], mv[mi][3][0], u, o00[mi][0], o01[mi][0], o10[mi][0], o11[mi][0]);
            wino_accum_row(mv[mi][0][1], mv[mi][1][1], mv[mi][2][1], mv[mi][3][1], u, o00[mi][1], o01[mi][1], o10[mi][1], o11[mi][1]);
            if constexpr (FuseTanh) {
                wino_accum_row(mg[mi][0][0], mg[mi][1][0], mg[mi][2][0], mg[mi][3][0], u, g00[mi][0], g01[mi][0], g10[mi][0], g11[mi][0]);
                wino_accum_row(mg[mi][0][1], mg[mi][1][1], mg[mi][2][1], mg[mi][3][1], u, g00[mi][1], g01[mi][1], g10[mi][1], g11[mi][1]);
            }
        }

        if (u < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reuse patch_raw (9,600 B, dead now) to stage 8x8 simdgroup outputs cleanly:
    // 6 SGs x 4 pixels x 64 floats = 6,144 B (for 48->48);
    // for 48->96 store val + gate one pixel-corner at a time: 6 SGs x 2 x 64 floats = 3,072 B.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sg_stage = reinterpret_cast<threadgroup float*>(patch_raw) + sg_id * 128;
    bool apply_silu = !FuseTanh && (op.scratch == 1);
    bool apply_span_gate = !FuseTanh && (op.scratch == 2);
    int lr = int(lane) / 4;
    int lc = int(lane % 4) * 2;
    int st_idx = lr * 8 + lc;
    int col = sg_n + lc;

    float bv0 = 0.0f, bv1 = 0.0f, bg0 = 0.0f, bg1 = 0.0f;
    if (op.weights.y >= 0) {
        bv0 = param<FloatBias>(packed, op.weights.y, col);
        bv1 = param<FloatBias>(packed, op.weights.y, col + 1);
        if constexpr (FuseTanh) {
            bg0 = param<FloatBias>(packed, op.weights.y, 48 + col);
            bg1 = param<FloatBias>(packed, op.weights.y, 48 + col + 1);
        }
    }
    int skip_base = op.offsets.y + image * op.h * op.w * W48_C;
    int mid_base = op.offsets.z >= 0 ? (op.offsets.z + image * op.h * op.w * W48_C) : -1;
    int out_base = op.output_offset + image * op.h * op.w * W48_C;

    for (int mi = 0; mi < 2; ++mi) {
        int tile = mi * 8 + lr;
        int py_t = origin_y + (tile / W48_TX) * 2;
        int px_t = origin_x + (tile % W48_TX) * 2;

        for (int corner = 0; corner < 4; ++corner) {
            int dy = corner >> 1;
            int dx = corner & 1;
            simdgroup_float8x8 mv;
            mv.thread_elements()[0] = (corner == 0 ? o00 : corner == 1 ? o01 : corner == 2 ? o10 : o11)[mi][0];
            mv.thread_elements()[1] = (corner == 0 ? o00 : corner == 1 ? o01 : corner == 2 ? o10 : o11)[mi][1];
            simdgroup_store(mv, sg_stage, 8, ulong2(0, 0), false);
            if constexpr (FuseTanh) {
                simdgroup_float8x8 mg;
                mg.thread_elements()[0] = (corner == 0 ? g00 : corner == 1 ? g01 : corner == 2 ? g10 : g11)[mi][0];
                mg.thread_elements()[1] = (corner == 0 ? g00 : corner == 1 ? g01 : corner == 2 ? g10 : g11)[mi][1];
                simdgroup_store(mg, sg_stage + 64, 8, ulong2(0, 0), false);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            int py = py_t + dy;
            int px = px_t + dx;
            if (py < op.h && px < op.w) {
                float v0 = sg_stage[st_idx] + bv0;
                float v1 = sg_stage[st_idx + 1] + bv1;
                int rel = (py * op.w + px) * W48_C + col;
                if constexpr (FuseTanh) {
                    float gg0 = sg_stage[64 + st_idx] + bg0;
                    float gg1 = sg_stage[64 + st_idx + 1] + bg1;
                    float s0 = float(data[skip_base + rel]);
                    float s1 = float(data[skip_base + rel + 1]);
                    v0 = (v0 + s0) * tanh(gg0);
                    v1 = (v1 + s1) * tanh(gg1);
                    if (mid_base >= 0) {
                        v0 += float(data[mid_base + rel]);
                        v1 += float(data[mid_base + rel + 1]);
                    }
                } else if (apply_silu) {
                    v0 = round_binary16(v0);
                    v0 *= sigmoid_f(v0);
                    v1 = round_binary16(v1);
                    v1 *= sigmoid_f(v1);
                } else if (apply_span_gate) {
                    float s0 = float(data[skip_base + rel]);
                    float s1 = float(data[skip_base + rel + 1]);
                    v0 = (v0 + s0) * 0.5f * tanh(0.5f * v0);
                    v1 = (v1 + s1) * 0.5f * tanh(0.5f * v1);
                }
                *reinterpret_cast<device half2*>(data + out_base + rel) = half2(half(v0), half(v1));
            }
            if (!(mi == 1 && corner == 3)) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

template <bool FuseTanh>
static void winograd48_f32_impl(
    device float* data,
    device const uint* packed,
    constant Push& op,
    uint3 tg,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup float* patch_raw,
    threadgroup float* V_raw
) {
    // 192 threads (6 simdgroups): hardware simdgroup_float8x8 (much faster than manual dot() on M4).
    // K-tiled in W48_F32_KT=24 channel chunks: patch (9,600 B) + V[4][16][24] (6,144 B)
    // = 15,744 B (< 16 KB, double occupancy vs the 31,488 B full-Cin layout).
    constexpr int THREADS = 192;
    constexpr int KT = W48_F32_KT;
    int tiles_x = (op.w + 1) / 2;
    int tiles_y = (op.h + 1) / 2;
    int bx = (tiles_x + W48_TX - 1) / W48_TX;
    int by = (tiles_y + W48_TY - 1) / W48_TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int origin_x = tile_bx * (2 * W48_TX);
    int origin_y = tile_by * (2 * W48_TY);
    int in_base = op.offsets.x + image * op.h * op.w * W48_C;
    int row_stride = op.w * W48_C;

    threadgroup float (*patch)[W48_IN_W][KT] =
        reinterpret_cast<threadgroup float (*)[W48_IN_W][KT]>(patch_raw);
    threadgroup float (*V)[W48_T][KT] =
        reinterpret_cast<threadgroup float (*)[W48_T][KT]>(V_raw);

    constexpr int COUT = FuseTanh ? 96 : 48;
    constexpr int SLICE_ELEMS = COUT * W48_C;
    device const float* U_base = reinterpret_cast<device const float*>(packed + (op.weights.x >> 2));
    int sg_n = int(sg_id) * 8;

    float o00[2][2] = {{0, 0}, {0, 0}};
    float o01[2][2] = {{0, 0}, {0, 0}};
    float o10[2][2] = {{0, 0}, {0, 0}};
    float o11[2][2] = {{0, 0}, {0, 0}};
    float g00[2][2] = {{0, 0}, {0, 0}};
    float g01[2][2] = {{0, 0}, {0, 0}};
    float g10[2][2] = {{0, 0}, {0, 0}};
    float g11[2][2] = {{0, 0}, {0, 0}};

    constexpr int TOTAL_F4 = W48_IN_H * W48_IN_W * (KT / 4);
    constexpr int TX_ITEMS = W48_T * (KT / 4);

    for (int k0 = 0; k0 < W48_C; k0 += KT) {
        for (int i = int(tid); i < TOTAL_F4; i += THREADS) {
            int c4 = i % (KT / 4);
            int px_idx = i / (KT / 4);
            int lx = px_idx % W48_IN_W;
            int ly = px_idx / W48_IN_W;
            int y = origin_y + ly - 1;
            int x = origin_x + lx - 1;
            float4 val = float4(0.0f);
            if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
                int addr = in_base + y * row_stride + x * W48_C + k0 + c4 * 4;
                val = *reinterpret_cast<device const float4*>(data + addr);
            }
            *reinterpret_cast<threadgroup float4*>(&patch[ly][lx][c4 * 4]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int u = 0; u < 4; ++u) {
            // Transform mapping: 96 items = 16 tiles x 6 float4 groups (threads 0..95).
            if (int(tid) < TX_ITEMS) {
                int t_idx = int(tid) & (W48_T - 1);
                int c4_idx = int(tid) >> 4;
                int ty_l = (t_idx / W48_TX) * 2;
                int tx_l = (t_idx % W48_TX) * 2;
                int tch = c4_idx * 4;
                float4 b0 = wino_bt_col(
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 0][tx_l + 0][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 1][tx_l + 0][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 2][tx_l + 0][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 3][tx_l + 0][tch]), u);
                float4 b1 = wino_bt_col(
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 0][tx_l + 1][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 1][tx_l + 1][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 2][tx_l + 1][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 3][tx_l + 1][tch]), u);
                float4 b2 = wino_bt_col(
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 0][tx_l + 2][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 1][tx_l + 2][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 2][tx_l + 2][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 3][tx_l + 2][tch]), u);
                float4 b3 = wino_bt_col(
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 0][tx_l + 3][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 1][tx_l + 3][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 2][tx_l + 3][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 3][tx_l + 3][tch]), u);
                *reinterpret_cast<threadgroup float4*>(&V[0][t_idx][tch]) = b0 - b2;
                *reinterpret_cast<threadgroup float4*>(&V[1][t_idx][tch]) = b1 + b2;
                *reinterpret_cast<threadgroup float4*>(&V[2][t_idx][tch]) = b2 - b1;
                *reinterpret_cast<threadgroup float4*>(&V[3][t_idx][tch]) = b1 - b3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float mv[2][4][2];
            float mg[2][4][2];
            for (int v = 0; v < 4; ++v) {
                simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                device const float* U_slice = U_base + (u * 4 + v) * SLICE_ELEMS + sg_n * W48_C + k0;
                #pragma clang loop unroll(full)
                for (int k = 0; k < KT; k += 8) {
                    simdgroup_float8x8 a0, a1, b;
                    simdgroup_load(a0, &V[v][0][k], KT, ulong2(0, 0), false);
                    simdgroup_load(a1, &V[v][8][k], KT, ulong2(0, 0), false);
                    simdgroup_load(b, U_slice + k, W48_C, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, a0, b, acc0);
                    simdgroup_multiply_accumulate(acc1, a1, b, acc1);
                }
                auto te0 = acc0.thread_elements();
                auto te1 = acc1.thread_elements();
                mv[0][v][0] = te0[0]; mv[0][v][1] = te0[1];
                mv[1][v][0] = te1[0]; mv[1][v][1] = te1[1];
                if constexpr (FuseTanh) {
                    simdgroup_float8x8 gacc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 gacc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    device const float* Ug_slice = U_slice + 48 * W48_C;
                    #pragma clang loop unroll(full)
                    for (int k = 0; k < KT; k += 8) {
                        simdgroup_float8x8 a0, a1, b;
                        simdgroup_load(a0, &V[v][0][k], KT, ulong2(0, 0), false);
                        simdgroup_load(a1, &V[v][8][k], KT, ulong2(0, 0), false);
                        simdgroup_load(b, Ug_slice + k, W48_C, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(gacc0, a0, b, gacc0);
                        simdgroup_multiply_accumulate(gacc1, a1, b, gacc1);
                    }
                    auto gte0 = gacc0.thread_elements();
                    auto gte1 = gacc1.thread_elements();
                    mg[0][v][0] = gte0[0]; mg[0][v][1] = gte0[1];
                    mg[1][v][0] = gte1[0]; mg[1][v][1] = gte1[1];
                }
            }
            for (int mi = 0; mi < 2; ++mi) {
                wino_accum_row(mv[mi][0][0], mv[mi][1][0], mv[mi][2][0], mv[mi][3][0], u, o00[mi][0], o01[mi][0], o10[mi][0], o11[mi][0]);
                wino_accum_row(mv[mi][0][1], mv[mi][1][1], mv[mi][2][1], mv[mi][3][1], u, o00[mi][1], o01[mi][1], o10[mi][1], o11[mi][1]);
                if constexpr (FuseTanh) {
                    wino_accum_row(mg[mi][0][0], mg[mi][1][0], mg[mi][2][0], mg[mi][3][0], u, g00[mi][0], g01[mi][0], g10[mi][0], g11[mi][0]);
                    wino_accum_row(mg[mi][0][1], mg[mi][1][1], mg[mi][2][1], mg[mi][3][1], u, g00[mi][1], g01[mi][1], g10[mi][1], g11[mi][1]);
                }
            }
            if (!(k0 + KT >= W48_C && u == 3)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Reuse patch_raw (9,600 B, dead now) for staging: 6 SGs * 128 floats = 3,072 B.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sg_stage = patch_raw + sg_id * 128;
    bool apply_silu = !FuseTanh && (op.scratch == 1);
    bool apply_span_gate = !FuseTanh && (op.scratch == 2);
    int lr = int(lane) / 4;
    int lc = int(lane % 4) * 2;
    int st_idx = lr * 8 + lc;
    int col = sg_n + lc;

    float bv0 = 0.0f, bv1 = 0.0f, bg0 = 0.0f, bg1 = 0.0f;
    if (op.weights.y >= 0) {
        bv0 = param_f32(packed, op.weights.y, col);
        bv1 = param_f32(packed, op.weights.y, col + 1);
        if constexpr (FuseTanh) {
            bg0 = param_f32(packed, op.weights.y, 48 + col);
            bg1 = param_f32(packed, op.weights.y, 48 + col + 1);
        }
    }
    int skip_base = op.offsets.y + image * op.h * op.w * W48_C;
    int mid_base = op.offsets.z >= 0 ? (op.offsets.z + image * op.h * op.w * W48_C) : -1;
    int out_base = op.output_offset + image * op.h * op.w * W48_C;

    for (int mi = 0; mi < 2; ++mi) {
        int tile = mi * 8 + lr;
        int py_t = origin_y + (tile / W48_TX) * 2;
        int px_t = origin_x + (tile % W48_TX) * 2;

        for (int corner = 0; corner < 4; ++corner) {
            int dy = corner >> 1;
            int dx = corner & 1;
            simdgroup_float8x8 mv;
            mv.thread_elements()[0] = (corner == 0 ? o00 : corner == 1 ? o01 : corner == 2 ? o10 : o11)[mi][0];
            mv.thread_elements()[1] = (corner == 0 ? o00 : corner == 1 ? o01 : corner == 2 ? o10 : o11)[mi][1];
            simdgroup_store(mv, sg_stage, 8, ulong2(0, 0), false);
            if constexpr (FuseTanh) {
                simdgroup_float8x8 mg;
                mg.thread_elements()[0] = (corner == 0 ? g00 : corner == 1 ? g01 : corner == 2 ? g10 : g11)[mi][0];
                mg.thread_elements()[1] = (corner == 0 ? g00 : corner == 1 ? g01 : corner == 2 ? g10 : g11)[mi][1];
                simdgroup_store(mg, sg_stage + 64, 8, ulong2(0, 0), false);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            int py = py_t + dy;
            int px = px_t + dx;
            if (py < op.h && px < op.w) {
                float v0 = sg_stage[st_idx] + bv0;
                float v1 = sg_stage[st_idx + 1] + bv1;
                int rel = (py * op.w + px) * W48_C + col;
                if constexpr (FuseTanh) {
                    float gg0 = sg_stage[64 + st_idx] + bg0;
                    float gg1 = sg_stage[64 + st_idx + 1] + bg1;
                    float s0 = data[skip_base + rel];
                    float s1 = data[skip_base + rel + 1];
                    v0 = (v0 + s0) * tanh(gg0);
                    v1 = (v1 + s1) * tanh(gg1);
                    if (mid_base >= 0) {
                        v0 += data[mid_base + rel];
                        v1 += data[mid_base + rel + 1];
                    }
                } else if (apply_silu) {
                    v0 *= sigmoid_f(v0);
                    v1 *= sigmoid_f(v1);
                } else if (apply_span_gate) {
                    float s0 = data[skip_base + rel];
                    float s1 = data[skip_base + rel + 1];
                    v0 = (v0 + s0) * 0.5f * tanh(0.5f * v0);
                    v1 = (v1 + s1) * 0.5f * tanh(0.5f * v1);
                }
                *reinterpret_cast<device float2*>(data + out_base + rel) = float2(v0, v1);
            }
            if (!(mi == 1 && corner == 3)) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void smosr_winograd48_f16(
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
    threadgroup half patch[W48_IN_H * W48_IN_W * W48_C];
    threadgroup half V[4 * W48_T * W48_C];
    winograd48_sg_impl<false, false>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void smosr_winograd48_mixed(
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
    threadgroup half patch[W48_IN_H * W48_IN_W * W48_C];
    threadgroup half V[4 * W48_T * W48_C];
    winograd48_sg_impl<true, false>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void smosr_winograd48_96_tanh_f16(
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
    threadgroup half patch[W48_IN_H * W48_IN_W * W48_C];
    threadgroup half V[4 * W48_T * W48_C];
    winograd48_sg_impl<false, true>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void smosr_winograd48_96_tanh_mixed(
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
    threadgroup half patch[W48_IN_H * W48_IN_W * W48_C];
    threadgroup half V[4 * W48_T * W48_C];
    winograd48_sg_impl<true, true>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void smosr_winograd48_f32(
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
    threadgroup float patch[W48_IN_H * W48_IN_W * W48_F32_KT];
    threadgroup float V[4 * W48_T * W48_F32_KT];
    winograd48_f32_impl<false>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void smosr_winograd48_96_tanh_f32(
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
    threadgroup float patch[W48_IN_H * W48_IN_W * W48_F32_KT];
    threadgroup float V[4 * W48_T * W48_F32_KT];
    winograd48_f32_impl<true>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}
