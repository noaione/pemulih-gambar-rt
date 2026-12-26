#include "../common/math.h"

// Winograd F(2x2, 3x3) convolutions for FiGSR:
// - expand:  Cin=32, Cout=160 (zero padding vs 256 in direct conv3_sg_n128)
// - project: Cin=80, Cout=32  (zero padding vs 96 in direct conv3_sg_n32),
//            with optional fused residual add (offsets.y + conv -> out)
//
// Transformed filter layout (computed on host via append_ohwi_winograd_*):
//   U[uv=16, Cout, Cin] row-major, so each (u, v) slice is [Cout, Cin] (OHWI transpose=true).
//
// Block geometry: TX=4, TY=4 output 2x2 tiles per threadgroup (T=16 tiles, 8x8 output px).
// Halo input patch: 10x10 pixels.
//   expand (Cin=32, Cout=160):
//     FP16/Mixed: patch (6,400 B) + V[4][16][32] (4,096 B) = 10,496 B (< 16 KB, high occupancy).
//                 10 simdgroups (320 threads), each handles N=16 (2 x 8-col blocks) x M=16 (2 x 8-row).
//     FP32:       patch (12,800 B) + V[4][16][32] (8,192 B) = 20,992 B (< 32 KB).
//                 320 threads (10 simdgroups), 40 ch-quads x 8 tile-pairs, uniform U broadcast.
//   project (Cin=80, Cout=32, K_TILE=40 x 2 passes):
//     FP16/Mixed: patch (8,000 B) + V[4][16][40] (5,120 B) = 13,120 B (< 16 KB).
//                 4 simdgroups (128 threads), each handles N=8 x M=16 (2 x 8-row).
//     FP32:       K-tiled in KT=16 channel chunks (5 passes):
//                 patch (6,400 B) + V[4][16][16] (4,096 B) = 10,496 B (< 16 KB).
//                 128 threads (4 simdgroups), each handles N=8 x M=16.

constexpr constant int FW_TX = 4;
constexpr constant int FW_TY = 4;
constexpr constant int FW_T = FW_TX * FW_TY; // 16
constexpr constant int FW_IN_W = 2 * FW_TX + 2; // 10
constexpr constant int FW_IN_H = 2 * FW_TY + 2; // 10

constexpr constant int EXP_CIN = 32;
constexpr constant int EXP_COUT = 160;

constexpr constant int PROJ_CIN = 80;
constexpr constant int PROJ_KT = 40;
constexpr constant int PROJ_F32_KT = 16; // divides PROJ_CIN and is a multiple of 8
constexpr constant int PROJ_COUT = 32;

static inline float4 fw_bt_col(float4 d0, float4 d1, float4 d2, float4 d3, int u) {
    if (u == 0) return d0 - d2;
    if (u == 1) return d1 + d2;
    if (u == 2) return d2 - d1;
    return d1 - d3;
}

static inline void fw_accum_row(
    float m0, float m1, float m2, float m3, int u,
    thread float& o00, thread float& o01, thread float& o10, thread float& o11
) {
    float t0 = m0 + m1 + m2;
    float t1 = m1 - m2 - m3;
    if (u == 0) {
        o00 += t0; o01 += t1;
    } else if (u == 1) {
        o00 += t0; o01 += t1; o10 += t0; o11 += t1;
    } else if (u == 2) {
        o00 += t0; o01 += t1; o10 -= t0; o11 -= t1;
    } else {
        o10 -= t0; o11 -= t1;
    }
}

// ============================================================================
// expand: Cin=32 -> Cout=160 (FP16 / Mixed via simdgroup_half8x8 -> float)
// ============================================================================
template <bool FloatBias>
static void figsr_winograd_expand_sg_impl(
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
    constexpr int THREADS = 320; // 10 simdgroups
    int tiles_x = (op.w + 1) / 2;
    int tiles_y = (op.h + 1) / 2;
    int bx = (tiles_x + FW_TX - 1) / FW_TX;
    int by = (tiles_y + FW_TY - 1) / FW_TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int origin_x = tile_bx * (2 * FW_TX);
    int origin_y = tile_by * (2 * FW_TY);
    int in_base = op.offsets.x + image * op.h * op.w * EXP_CIN;
    int row_stride = op.w * EXP_CIN;

    threadgroup half (*patch)[FW_IN_W][EXP_CIN] =
        reinterpret_cast<threadgroup half (*)[FW_IN_W][EXP_CIN]>(patch_raw);
    threadgroup half (*V)[FW_T][EXP_CIN] =
        reinterpret_cast<threadgroup half (*)[FW_T][EXP_CIN]>(V_raw);

    // Load 10x10x32 input patch using half4 (100 * 8 = 800 half4s).
    constexpr int TOTAL_H4 = FW_IN_H * FW_IN_W * (EXP_CIN / 4);
    for (int i = int(tid); i < TOTAL_H4; i += THREADS) {
        int c4 = i & 7;
        int px_idx = i >> 3;
        int lx = px_idx % FW_IN_W;
        int ly = px_idx / FW_IN_W;
        int y = origin_y + ly - 1;
        int x = origin_x + lx - 1;
        half4 val = half4(0.0h);
        if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
            int addr = in_base + y * row_stride + x * EXP_CIN + c4 * 4;
            device const half2* p = reinterpret_cast<device const half2*>(data + addr);
            val = half4(p[0], p[1]);
        }
        *reinterpret_cast<threadgroup half4*>(&patch[ly][lx][c4 * 4]) = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int SLICE_ELEMS = EXP_COUT * EXP_CIN;
    device const half* U_base = reinterpret_cast<device const half*>(packed + (op.weights.x >> 2));
    int sg_n = int(sg_id) * 16; // 0, 16, ..., 144

    // Accumulators: [n_blk=0..1][m_blk=0..1][lane_elem=0..1]
    float o00[2][2][2] = {{{0, 0}, {0, 0}}, {{0, 0}, {0, 0}}};
    float o01[2][2][2] = {{{0, 0}, {0, 0}}, {{0, 0}, {0, 0}}};
    float o10[2][2][2] = {{{0, 0}, {0, 0}}, {{0, 0}, {0, 0}}};
    float o11[2][2][2] = {{{0, 0}, {0, 0}}, {{0, 0}, {0, 0}}};

    // Transform mapping: 16 tiles * 8 half4 groups = 128 threads active.
    bool do_tx = (int(tid) < 128);
    int t_idx = int(tid) >> 3;
    int c4_idx = int(tid) & 7;
    int ty_l = (t_idx / FW_TX) * 2;
    int tx_l = (t_idx % FW_TX) * 2;
    int tch = c4_idx * 4;

    for (int u = 0; u < 4; ++u) {
        if (do_tx) {
            float4 b0 = fw_bt_col(
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + 0][tch])),
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + 0][tch])),
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + 0][tch])),
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + 0][tch])), u);
            float4 b1 = fw_bt_col(
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + 1][tch])),
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + 1][tch])),
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + 1][tch])),
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + 1][tch])), u);
            float4 b2 = fw_bt_col(
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + 2][tch])),
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + 2][tch])),
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + 2][tch])),
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + 2][tch])), u);
            float4 b3 = fw_bt_col(
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + 3][tch])),
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + 3][tch])),
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + 3][tch])),
                float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + 3][tch])), u);
            *reinterpret_cast<threadgroup half4*>(&V[0][t_idx][tch]) = half4(b0 - b2);
            *reinterpret_cast<threadgroup half4*>(&V[1][t_idx][tch]) = half4(b1 + b2);
            *reinterpret_cast<threadgroup half4*>(&V[2][t_idx][tch]) = half4(b2 - b1);
            *reinterpret_cast<threadgroup half4*>(&V[3][t_idx][tch]) = half4(b1 - b3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mv[2][2][4][2];
        for (int v = 0; v < 4; ++v) {
            simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const half* U0 = U_base + (u * 4 + v) * SLICE_ELEMS + sg_n * EXP_CIN;
            device const half* U1 = U0 + 8 * EXP_CIN;
            #pragma clang loop unroll(full)
            for (int k = 0; k < EXP_CIN; k += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, &V[v][0][k], EXP_CIN, ulong2(0, 0), false);
                simdgroup_load(a1, &V[v][8][k], EXP_CIN, ulong2(0, 0), false);
                simdgroup_load(b0, U0 + k, EXP_CIN, ulong2(0, 0), true);
                simdgroup_load(b1, U1 + k, EXP_CIN, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            auto t00 = acc00.thread_elements();
            auto t10 = acc10.thread_elements();
            auto t01 = acc01.thread_elements();
            auto t11 = acc11.thread_elements();
            mv[0][0][v][0] = t00[0]; mv[0][0][v][1] = t00[1];
            mv[0][1][v][0] = t10[0]; mv[0][1][v][1] = t10[1];
            mv[1][0][v][0] = t01[0]; mv[1][0][v][1] = t01[1];
            mv[1][1][v][0] = t11[0]; mv[1][1][v][1] = t11[1];
        }
        for (int nb = 0; nb < 2; ++nb) {
            for (int mi = 0; mi < 2; ++mi) {
                fw_accum_row(mv[nb][mi][0][0], mv[nb][mi][1][0], mv[nb][mi][2][0], mv[nb][mi][3][0], u,
                             o00[nb][mi][0], o01[nb][mi][0], o10[nb][mi][0], o11[nb][mi][0]);
                fw_accum_row(mv[nb][mi][0][1], mv[nb][mi][1][1], mv[nb][mi][2][1], mv[nb][mi][3][1], u,
                             o00[nb][mi][1], o01[nb][mi][1], o10[nb][mi][1], o11[nb][mi][1]);
            }
        }
        if (u < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reuse patch_raw (6,400 B, dead now) for staging: 10 SGs * 64 floats = 2,560 B.
    // Split outputs when offsets.y >= 0:
    //   col   0..79  -> output_offset (80ch, with optional fused SiLU if scratch != 0)
    //   col  80..127 -> offsets.y     (48ch)
    //   col 128..159 -> offsets.z + branch*plane*8 (4x 8ch contiguous!)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sg_stage = reinterpret_cast<threadgroup float*>(patch_raw) + sg_id * 64;
    int lr = int(lane) / 4;
    int lc = int(lane % 4) * 2;
    int st_idx = lr * 8 + lc;
    int hw = op.h * op.w;
    bool split_out = (op.offsets.y >= 0);
    bool fuse_silu = split_out && (op.scratch != 0);
    int out_base = op.output_offset + image * hw * (split_out ? 80 : EXP_COUT);
    int v_base = op.offsets.y + image * hw * 48;
    int br_stride = op.batch * hw * 8;

    for (int nb = 0; nb < 2; ++nb) {
        int col = sg_n + nb * 8 + lc;
        float b0 = op.weights.y >= 0 ? param<FloatBias>(packed, op.weights.y, col) : 0.0f;
        float b1 = op.weights.y >= 0 ? param<FloatBias>(packed, op.weights.y, col + 1) : 0.0f;
        int dst_base, dst_stride, dst_col;
        if (!split_out) {
            dst_base = out_base; dst_stride = EXP_COUT; dst_col = col;
        } else if (col < 80) {
            dst_base = out_base; dst_stride = 80; dst_col = col;
        } else if (col < 128) {
            dst_base = v_base; dst_stride = 48; dst_col = col - 80;
        } else {
            int br = (col - 128) >> 3;
            dst_base = op.offsets.z + br * br_stride + image * hw * 8;
            dst_stride = 8;
            dst_col = col & 7;
        }
        bool is_gate = fuse_silu && (col < 80);
        for (int mi = 0; mi < 2; ++mi) {
            int tile = mi * 8 + lr;
            int py_t = origin_y + (tile / FW_TX) * 2;
            int px_t = origin_x + (tile % FW_TX) * 2;
            for (int corner = 0; corner < 4; ++corner) {
                simdgroup_float8x8 m;
                m.thread_elements()[0] = (corner == 0 ? o00 : corner == 1 ? o01 : corner == 2 ? o10 : o11)[nb][mi][0];
                m.thread_elements()[1] = (corner == 0 ? o00 : corner == 1 ? o01 : corner == 2 ? o10 : o11)[nb][mi][1];
                simdgroup_store(m, sg_stage, 8, ulong2(0, 0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                int py = py_t + (corner >> 1);
                int px = px_t + (corner & 1);
                if (py < op.h && px < op.w) {
                    float v0 = sg_stage[st_idx] + b0;
                    float v1 = sg_stage[st_idx + 1] + b1;
                    if (is_gate) {
                        v0 = round_binary16(v0); v0 *= sigmoid_f(v0);
                        v1 = round_binary16(v1); v1 *= sigmoid_f(v1);
                    }
                    int rel = (py * op.w + px) * dst_stride + dst_col;
                    *reinterpret_cast<device half2*>(data + dst_base + rel) = half2(half(v0), half(v1));
                }
                if (!(nb == 1 && mi == 1 && corner == 3)) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }
}

// ============================================================================
// expand: Cin=32 -> Cout=160 (FP32 simdgroup_float8x8 on U[16, Cin, Cout])
// ============================================================================
static void figsr_winograd_expand_f32_impl(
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
    constexpr int THREADS = 320; // 10 simdgroups, each handles N=16 x M=16
    int tiles_x = (op.w + 1) / 2;
    int tiles_y = (op.h + 1) / 2;
    int bx = (tiles_x + FW_TX - 1) / FW_TX;
    int by = (tiles_y + FW_TY - 1) / FW_TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int origin_x = tile_bx * (2 * FW_TX);
    int origin_y = tile_by * (2 * FW_TY);
    int in_base = op.offsets.x + image * op.h * op.w * EXP_CIN;
    int row_stride = op.w * EXP_CIN;

    threadgroup float (*patch)[FW_IN_W][EXP_CIN] =
        reinterpret_cast<threadgroup float (*)[FW_IN_W][EXP_CIN]>(patch_raw);
    threadgroup float (*V)[FW_T][EXP_CIN] =
        reinterpret_cast<threadgroup float (*)[FW_T][EXP_CIN]>(V_raw);

    constexpr int TOTAL_F4 = FW_IN_H * FW_IN_W * (EXP_CIN / 4);
    for (int i = int(tid); i < TOTAL_F4; i += THREADS) {
        int c4 = i & 7;
        int px_idx = i >> 3;
        int lx = px_idx % FW_IN_W;
        int ly = px_idx / FW_IN_W;
        int y = origin_y + ly - 1;
        int x = origin_x + lx - 1;
        float4 val = float4(0.0f);
        if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
            int addr = in_base + y * row_stride + x * EXP_CIN + c4 * 4;
            val = *reinterpret_cast<device const float4*>(data + addr);
        }
        *reinterpret_cast<threadgroup float4*>(&patch[ly][lx][c4 * 4]) = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int SLICE_ELEMS = EXP_CIN * EXP_COUT;
    device const float* U_base = reinterpret_cast<device const float*>(packed + (op.weights.x >> 2));
    int sg_n = int(sg_id) * 16;

    float o00[2][2][2] = {{{0, 0}, {0, 0}}, {{0, 0}, {0, 0}}};
    float o01[2][2][2] = {{{0, 0}, {0, 0}}, {{0, 0}, {0, 0}}};
    float o10[2][2][2] = {{{0, 0}, {0, 0}}, {{0, 0}, {0, 0}}};
    float o11[2][2][2] = {{{0, 0}, {0, 0}}, {{0, 0}, {0, 0}}};

    bool do_tx = (int(tid) < 128);
    int t_idx = int(tid) >> 3;
    int c4_idx = int(tid) & 7;
    int ty_l = (t_idx / FW_TX) * 2;
    int tx_l = (t_idx % FW_TX) * 2;
    int tch = c4_idx * 4;

    for (int u = 0; u < 4; ++u) {
        if (do_tx) {
            float4 b0 = fw_bt_col(
                *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 0][tx_l + 0][tch]),
                *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 1][tx_l + 0][tch]),
                *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 2][tx_l + 0][tch]),
                *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 3][tx_l + 0][tch]), u);
            float4 b1 = fw_bt_col(
                *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 0][tx_l + 1][tch]),
                *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 1][tx_l + 1][tch]),
                *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 2][tx_l + 1][tch]),
                *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 3][tx_l + 1][tch]), u);
            float4 b2 = fw_bt_col(
                *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 0][tx_l + 2][tch]),
                *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 1][tx_l + 2][tch]),
                *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 2][tx_l + 2][tch]),
                *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 3][tx_l + 2][tch]), u);
            float4 b3 = fw_bt_col(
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

        float mv[2][2][4][2];
        for (int v = 0; v < 4; ++v) {
            simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const float* U_slice = U_base + (u * 4 + v) * SLICE_ELEMS + sg_n;
            #pragma clang loop unroll(full)
            for (int k = 0; k < EXP_CIN; k += 8) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, &V[v][0][k], EXP_CIN, ulong2(0, 0), false);
                simdgroup_load(a1, &V[v][8][k], EXP_CIN, ulong2(0, 0), false);
                simdgroup_load(b0, U_slice + k * EXP_COUT, EXP_COUT, ulong2(0, 0), false);
                simdgroup_load(b1, U_slice + k * EXP_COUT + 8, EXP_COUT, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            auto t00 = acc00.thread_elements();
            auto t10 = acc10.thread_elements();
            auto t01 = acc01.thread_elements();
            auto t11 = acc11.thread_elements();
            mv[0][0][v][0] = t00[0]; mv[0][0][v][1] = t00[1];
            mv[0][1][v][0] = t10[0]; mv[0][1][v][1] = t10[1];
            mv[1][0][v][0] = t01[0]; mv[1][0][v][1] = t01[1];
            mv[1][1][v][0] = t11[0]; mv[1][1][v][1] = t11[1];
        }
        for (int nb = 0; nb < 2; ++nb) {
            for (int mi = 0; mi < 2; ++mi) {
                fw_accum_row(mv[nb][mi][0][0], mv[nb][mi][1][0], mv[nb][mi][2][0], mv[nb][mi][3][0], u,
                             o00[nb][mi][0], o01[nb][mi][0], o10[nb][mi][0], o11[nb][mi][0]);
                fw_accum_row(mv[nb][mi][0][1], mv[nb][mi][1][1], mv[nb][mi][2][1], mv[nb][mi][3][1], u,
                             o00[nb][mi][1], o01[nb][mi][1], o10[nb][mi][1], o11[nb][mi][1]);
            }
        }
        if (u < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sg_stage = patch_raw + sg_id * 64;
    int lr = int(lane) / 4;
    int lc = int(lane % 4) * 2;
    int st_idx = lr * 8 + lc;
    int hw = op.h * op.w;
    bool split_out = (op.offsets.y >= 0);
    bool fuse_silu = split_out && (op.scratch != 0);
    int out_base = op.output_offset + image * hw * (split_out ? 80 : EXP_COUT);
    int v_base = op.offsets.y + image * hw * 48;
    int br_stride = op.batch * hw * 8;

    for (int nb = 0; nb < 2; ++nb) {
        int col = sg_n + nb * 8 + lc;
        float b0 = op.weights.y >= 0 ? param_f32(packed, op.weights.y, col) : 0.0f;
        float b1 = op.weights.y >= 0 ? param_f32(packed, op.weights.y, col + 1) : 0.0f;
        int dst_base, dst_stride, dst_col;
        if (!split_out) {
            dst_base = out_base; dst_stride = EXP_COUT; dst_col = col;
        } else if (col < 80) {
            dst_base = out_base; dst_stride = 80; dst_col = col;
        } else if (col < 128) {
            dst_base = v_base; dst_stride = 48; dst_col = col - 80;
        } else {
            int br = (col - 128) >> 3;
            dst_base = op.offsets.z + br * br_stride + image * hw * 8;
            dst_stride = 8;
            dst_col = col & 7;
        }
        bool is_gate = fuse_silu && (col < 80);
        for (int mi = 0; mi < 2; ++mi) {
            int tile = mi * 8 + lr;
            int py_t = origin_y + (tile / FW_TX) * 2;
            int px_t = origin_x + (tile % FW_TX) * 2;
            for (int corner = 0; corner < 4; ++corner) {
                simdgroup_float8x8 m;
                m.thread_elements()[0] = (corner == 0 ? o00 : corner == 1 ? o01 : corner == 2 ? o10 : o11)[nb][mi][0];
                m.thread_elements()[1] = (corner == 0 ? o00 : corner == 1 ? o01 : corner == 2 ? o10 : o11)[nb][mi][1];
                simdgroup_store(m, sg_stage, 8, ulong2(0, 0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                int py = py_t + (corner >> 1);
                int px = px_t + (corner & 1);
                if (py < op.h && px < op.w) {
                    float v0 = sg_stage[st_idx] + b0;
                    float v1 = sg_stage[st_idx + 1] + b1;
                    if (is_gate) {
                        v0 *= sigmoid_f(v0);
                        v1 *= sigmoid_f(v1);
                    }
                    int rel = (py * op.w + px) * dst_stride + dst_col;
                    *reinterpret_cast<device float2*>(data + dst_base + rel) = float2(v0, v1);
                }
                if (!(nb == 1 && mi == 1 && corner == 3)) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }
}

// ============================================================================
// project: Cin=80 -> Cout=32 (K_TILE=40 x 2 passes, optional residual add)
// 4 simdgroups (128 threads), each handles N=8 x M=16 (reuses U across 2 M-blocks)
// ============================================================================
template <bool FloatBias>
static void figsr_winograd_project_sg_impl(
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
    constexpr int THREADS = 128; // 4 simdgroups, each handles N=8 (total 32)
    int tiles_x = (op.w + 1) / 2;
    int tiles_y = (op.h + 1) / 2;
    int bx = (tiles_x + FW_TX - 1) / FW_TX;
    int by = (tiles_y + FW_TY - 1) / FW_TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int origin_x = tile_bx * (2 * FW_TX);
    int origin_y = tile_by * (2 * FW_TY);
    int in_base = op.offsets.x + image * op.h * op.w * PROJ_CIN;
    int row_stride = op.w * PROJ_CIN;

    threadgroup half (*patch)[FW_IN_W][PROJ_KT] =
        reinterpret_cast<threadgroup half (*)[FW_IN_W][PROJ_KT]>(patch_raw);
    threadgroup half (*V)[FW_T][PROJ_KT] =
        reinterpret_cast<threadgroup half (*)[FW_T][PROJ_KT]>(V_raw);

    constexpr int SLICE_ELEMS = PROJ_COUT * PROJ_CIN;
    device const half* U_base = reinterpret_cast<device const half*>(packed + (op.weights.x >> 2));
    int sg_n = int(sg_id) * 8;

    float o00[2][2] = {{0, 0}, {0, 0}};
    float o01[2][2] = {{0, 0}, {0, 0}};
    float o10[2][2] = {{0, 0}, {0, 0}};
    float o11[2][2] = {{0, 0}, {0, 0}};

    constexpr int TOTAL_H4 = FW_IN_H * FW_IN_W * (PROJ_KT / 4); // 1000 half4s
    constexpr int TX_ITEMS = FW_T * (PROJ_KT / 4); // 160 items

    for (int k0 = 0; k0 < PROJ_CIN; k0 += PROJ_KT) {
        for (int i = int(tid); i < TOTAL_H4; i += THREADS) {
            int c4 = i % (PROJ_KT / 4);
            int px_idx = i / (PROJ_KT / 4);
            int lx = px_idx % FW_IN_W;
            int ly = px_idx / FW_IN_W;
            int y = origin_y + ly - 1;
            int x = origin_x + lx - 1;
            half4 val = half4(0.0h);
            if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
                int addr = in_base + y * row_stride + x * PROJ_CIN + k0 + c4 * 4;
                device const half2* p = reinterpret_cast<device const half2*>(data + addr);
                val = half4(p[0], p[1]);
            }
            *reinterpret_cast<threadgroup half4*>(&patch[ly][lx][c4 * 4]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int u = 0; u < 4; ++u) {
            for (int item = int(tid); item < TX_ITEMS; item += THREADS) {
                int t_idx = item / (PROJ_KT / 4);
                int c4_idx = item % (PROJ_KT / 4);
                int ty_l = (t_idx / FW_TX) * 2;
                int tx_l = (t_idx % FW_TX) * 2;
                int tch = c4_idx * 4;
                float4 b0 = fw_bt_col(
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + 0][tch])),
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + 0][tch])),
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + 0][tch])),
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + 0][tch])), u);
                float4 b1 = fw_bt_col(
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + 1][tch])),
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + 1][tch])),
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + 1][tch])),
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + 1][tch])), u);
                float4 b2 = fw_bt_col(
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + 2][tch])),
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + 2][tch])),
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + 2][tch])),
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + 2][tch])), u);
                float4 b3 = fw_bt_col(
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + 3][tch])),
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + 3][tch])),
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + 3][tch])),
                    float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + 3][tch])), u);
                *reinterpret_cast<threadgroup half4*>(&V[0][t_idx][tch]) = half4(b0 - b2);
                *reinterpret_cast<threadgroup half4*>(&V[1][t_idx][tch]) = half4(b1 + b2);
                *reinterpret_cast<threadgroup half4*>(&V[2][t_idx][tch]) = half4(b2 - b1);
                *reinterpret_cast<threadgroup half4*>(&V[3][t_idx][tch]) = half4(b1 - b3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float mv[2][4][2];
            for (int v = 0; v < 4; ++v) {
                simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                device const half* U_slice = U_base + (u * 4 + v) * SLICE_ELEMS + sg_n * PROJ_CIN + k0;
                #pragma clang loop unroll(full)
                for (int k = 0; k < PROJ_KT; k += 8) {
                    simdgroup_half8x8 a0, a1, b;
                    simdgroup_load(a0, &V[v][0][k], PROJ_KT, ulong2(0, 0), false);
                    simdgroup_load(a1, &V[v][8][k], PROJ_KT, ulong2(0, 0), false);
                    simdgroup_load(b, U_slice + k, PROJ_CIN, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, a0, b, acc0);
                    simdgroup_multiply_accumulate(acc1, a1, b, acc1);
                }
                auto t0 = acc0.thread_elements();
                auto t1 = acc1.thread_elements();
                mv[0][v][0] = t0[0]; mv[0][v][1] = t0[1];
                mv[1][v][0] = t1[0]; mv[1][v][1] = t1[1];
            }
            for (int mi = 0; mi < 2; ++mi) {
                fw_accum_row(mv[mi][0][0], mv[mi][1][0], mv[mi][2][0], mv[mi][3][0], u,
                             o00[mi][0], o01[mi][0], o10[mi][0], o11[mi][0]);
                fw_accum_row(mv[mi][0][1], mv[mi][1][1], mv[mi][2][1], mv[mi][3][1], u,
                             o00[mi][1], o01[mi][1], o10[mi][1], o11[mi][1]);
            }
            if (!(k0 + PROJ_KT >= PROJ_CIN && u == 3)) {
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
    int res_base = op.offsets.y >= 0 ? (op.offsets.y + image * op.h * op.w * PROJ_COUT) : -1;
    int out_base = op.output_offset + image * op.h * op.w * PROJ_COUT;

    for (int mi = 0; mi < 2; ++mi) {
        int tile = mi * 8 + lr;
        int py_t = origin_y + (tile / FW_TX) * 2;
        int px_t = origin_x + (tile % FW_TX) * 2;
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
                int rel = (py * op.w + px) * PROJ_COUT + col;
                if (res_base >= 0) {
                    v0 = round_binary16(v0) + float(data[res_base + rel]);
                    v1 = round_binary16(v1) + float(data[res_base + rel + 1]);
                }
                *reinterpret_cast<device half2*>(data + out_base + rel) = half2(half(v0), half(v1));
            }
            if (!(mi == 1 && corner == 3)) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ============================================================================
// project: Cin=80 -> Cout=32 (FP32 simdgroup_float8x8 on U[16, Cin, Cout])
// 4 simdgroups (128 threads), each handles N=8 x M=16
// ============================================================================
static void figsr_winograd_project_f32_impl(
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
    constexpr int THREADS = 128;
    // FP32 K-tile: patch (6,400 B) + V[4][16][16] (4,096 B) = 10,496 B (< 16 KB).
    constexpr int KT = PROJ_F32_KT;
    int tiles_x = (op.w + 1) / 2;
    int tiles_y = (op.h + 1) / 2;
    int bx = (tiles_x + FW_TX - 1) / FW_TX;
    int by = (tiles_y + FW_TY - 1) / FW_TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int origin_x = tile_bx * (2 * FW_TX);
    int origin_y = tile_by * (2 * FW_TY);
    int in_base = op.offsets.x + image * op.h * op.w * PROJ_CIN;
    int row_stride = op.w * PROJ_CIN;

    threadgroup float (*patch)[FW_IN_W][KT] =
        reinterpret_cast<threadgroup float (*)[FW_IN_W][KT]>(patch_raw);
    threadgroup float (*V)[FW_T][KT] =
        reinterpret_cast<threadgroup float (*)[FW_T][KT]>(V_raw);

    constexpr int SLICE_ELEMS = PROJ_CIN * PROJ_COUT;
    device const float* U_base = reinterpret_cast<device const float*>(packed + (op.weights.x >> 2));
    int sg_n = int(sg_id) * 8;

    float o00[2][2] = {{0, 0}, {0, 0}};
    float o01[2][2] = {{0, 0}, {0, 0}};
    float o10[2][2] = {{0, 0}, {0, 0}};
    float o11[2][2] = {{0, 0}, {0, 0}};

    constexpr int TOTAL_F4 = FW_IN_H * FW_IN_W * (KT / 4);
    constexpr int TX_ITEMS = FW_T * (KT / 4);

    for (int k0 = 0; k0 < PROJ_CIN; k0 += KT) {
        for (int i = int(tid); i < TOTAL_F4; i += THREADS) {
            int c4 = i & 3;
            int px_idx = i >> 2;
            int lx = px_idx % FW_IN_W;
            int ly = px_idx / FW_IN_W;
            int y = origin_y + ly - 1;
            int x = origin_x + lx - 1;
            float4 val = float4(0.0f);
            if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
                int addr = in_base + y * row_stride + x * PROJ_CIN + k0 + c4 * 4;
                val = *reinterpret_cast<device const float4*>(data + addr);
            }
            *reinterpret_cast<threadgroup float4*>(&patch[ly][lx][c4 * 4]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int u = 0; u < 4; ++u) {
            if (int(tid) < TX_ITEMS) {
                int t_idx = int(tid) >> 2;
                int c4_t = int(tid) & 3;
                int ty_l = (t_idx / FW_TX) * 2;
                int tx_l = (t_idx % FW_TX) * 2;
                int tch = c4_t * 4;
                float4 b0 = fw_bt_col(
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 0][tx_l + 0][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 1][tx_l + 0][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 2][tx_l + 0][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 3][tx_l + 0][tch]), u);
                float4 b1 = fw_bt_col(
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 0][tx_l + 1][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 1][tx_l + 1][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 2][tx_l + 1][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 3][tx_l + 1][tch]), u);
                float4 b2 = fw_bt_col(
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 0][tx_l + 2][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 1][tx_l + 2][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 2][tx_l + 2][tch]),
                    *reinterpret_cast<threadgroup float4*>(&patch[ty_l + 3][tx_l + 2][tch]), u);
                float4 b3 = fw_bt_col(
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
            for (int v = 0; v < 4; ++v) {
                simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                device const float* U_slice = U_base + (u * 4 + v) * SLICE_ELEMS + k0 * PROJ_COUT + sg_n;
                #pragma clang loop unroll(full)
                for (int k = 0; k < KT; k += 8) {
                    simdgroup_float8x8 a0, a1, b;
                    simdgroup_load(a0, &V[v][0][k], KT, ulong2(0, 0), false);
                    simdgroup_load(a1, &V[v][8][k], KT, ulong2(0, 0), false);
                    simdgroup_load(b, U_slice + k * PROJ_COUT, PROJ_COUT, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(acc0, a0, b, acc0);
                    simdgroup_multiply_accumulate(acc1, a1, b, acc1);
                }
                auto t0 = acc0.thread_elements();
                auto t1 = acc1.thread_elements();
                mv[0][v][0] = t0[0]; mv[0][v][1] = t0[1];
                mv[1][v][0] = t1[0]; mv[1][v][1] = t1[1];
            }
            for (int mi = 0; mi < 2; ++mi) {
                fw_accum_row(mv[mi][0][0], mv[mi][1][0], mv[mi][2][0], mv[mi][3][0], u,
                             o00[mi][0], o01[mi][0], o10[mi][0], o11[mi][0]);
                fw_accum_row(mv[mi][0][1], mv[mi][1][1], mv[mi][2][1], mv[mi][3][1], u,
                             o00[mi][1], o01[mi][1], o10[mi][1], o11[mi][1]);
            }
            if (!(k0 + KT >= PROJ_CIN && u == 3)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sg_stage = patch_raw + sg_id * 64;
    int lr = int(lane) / 4;
    int lc = int(lane % 4) * 2;
    int st_idx = lr * 8 + lc;
    int col = sg_n + lc;
    float b0 = op.weights.y >= 0 ? param_f32(packed, op.weights.y, col) : 0.0f;
    float b1 = op.weights.y >= 0 ? param_f32(packed, op.weights.y, col + 1) : 0.0f;
    int res_base = op.offsets.y >= 0 ? (op.offsets.y + image * op.h * op.w * PROJ_COUT) : -1;
    int out_base = op.output_offset + image * op.h * op.w * PROJ_COUT;

    for (int mi = 0; mi < 2; ++mi) {
        int tile = mi * 8 + lr;
        int py_t = origin_y + (tile / FW_TX) * 2;
        int px_t = origin_x + (tile % FW_TX) * 2;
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
                int rel = (py * op.w + px) * PROJ_COUT + col;
                if (res_base >= 0) {
                    v0 += data[res_base + rel];
                    v1 += data[res_base + rel + 1];
                }
                *reinterpret_cast<device float2*>(data + out_base + rel) = float2(v0, v1);
            }
            if (!(mi == 1 && corner == 3)) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void figsr_winograd_expand_f16(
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
    threadgroup half patch[FW_IN_H * FW_IN_W * EXP_CIN];
    threadgroup half V[4 * FW_T * EXP_CIN];
    figsr_winograd_expand_sg_impl<false>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void figsr_winograd_expand_mixed(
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
    threadgroup half patch[FW_IN_H * FW_IN_W * EXP_CIN];
    threadgroup half V[4 * FW_T * EXP_CIN];
    figsr_winograd_expand_sg_impl<true>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void figsr_winograd_expand_f32(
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
    threadgroup float patch[FW_IN_H * FW_IN_W * EXP_CIN];
    threadgroup float V[4 * FW_T * EXP_CIN];
    figsr_winograd_expand_f32_impl(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void figsr_winograd_project_f16(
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
    threadgroup half patch[FW_IN_H * FW_IN_W * PROJ_KT];
    threadgroup half V[4 * FW_T * PROJ_KT];
    figsr_winograd_project_sg_impl<false>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void figsr_winograd_project_mixed(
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
    threadgroup half patch[FW_IN_H * FW_IN_W * PROJ_KT];
    threadgroup half V[4 * FW_T * PROJ_KT];
    figsr_winograd_project_sg_impl<true>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void figsr_winograd_project_f32(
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
    threadgroup float patch[FW_IN_H * FW_IN_W * PROJ_F32_KT];
    threadgroup float V[4 * FW_T * PROJ_F32_KT];
    figsr_winograd_project_f32_impl(data, packed, op, tg, tid, sg_id, lane, patch, V);
}
