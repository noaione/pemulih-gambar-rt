#include "../common/math.h"

// General Winograd F(2x2, 3x3) for MoESR (and reusable for arbitrary Cin/Cout multiples of 16/32):
// - 4x4 2x2 output tiles (16 tiles, 8x8 px), 4 SGs (128 threads).
// - tg.x = spatial tile block, tg.y = output channel block (N_TILE = 32 channels).
// - KT = 32 (FP16/Mixed, 10,496 B < 16 KB) or KT = 16 (FP32 or Cin % 32 != 0, 10,496 B FP32 / 5,248 B FP16).
// - Guards col < op.output_channels so Cout = 16, 48, 64, 192, 256, 352 all work with zero output padding!
// - Weight layout: U[16, Cout, Cin] from append_ohwi_winograd_*.

constexpr constant int MW_TX = 4;
constexpr constant int MW_TY = 4;
constexpr constant int MW_T = 16;
constexpr constant int MW_IN = 10;

static inline float4 mw_bt_col(float4 d0, float4 d1, float4 d2, float4 d3, int u) {
    if (u == 0) return d0 - d2;
    if (u == 1) return d1 + d2;
    if (u == 2) return d2 - d1;
    return d1 - d3;
}

static inline void mw_accum_row(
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

template <typename T>
static inline void mw_emit(
    device T* data,
    threadgroup float* sg_stage,
    int py, int px, int h, int w, int s,
    bool is_plain, int lc,
    float b0, float b1, float bv0, float bv1,
    int out_base, int out_stride, int out_col
) {
    if (py >= h || px >= w) return;
    if (is_plain) {
        if (lc >= 4) return;
        float4 g_v = float4(sg_stage[s] + b0, sg_stage[s + 1] + b1, 0.0f, 0.0f);
        float4 v_v = float4(sg_stage[s + 4] + bv0, sg_stage[s + 5] + bv1, 0.0f, 0.0f);
        if constexpr (is_same_v<T, half>) {
            g_v = float4(half4(g_v));
            v_v = float4(half4(v_v));
        }
        float4 r = mish4(g_v) * v_v;
        int rel = (py * w + px) * out_stride + out_col;
        if constexpr (is_same_v<T, half>) {
            *reinterpret_cast<device half2*>(data + out_base + rel) = half2(half(r.x), half(r.y));
        } else {
            *reinterpret_cast<device float2*>(data + out_base + rel) = float2(r.x, r.y);
        }
    } else {
        float v0 = sg_stage[s] + b0;
        float v1 = sg_stage[s + 1] + b1;
        int rel = (py * w + px) * out_stride + out_col;
        if constexpr (is_same_v<T, half>) {
            *reinterpret_cast<device half2*>(data + out_base + rel) = half2(half(v0), half(v1));
        } else {
            *reinterpret_cast<device float2*>(data + out_base + rel) = float2(v0, v1);
        }
    }
}

template <typename T, typename SGMat, bool FloatBias, int KT>
static void moesr_winograd_impl(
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
    constexpr int THREADS = 128; // 4 SGs -> N_TILE = 32
    int tiles_x = (op.w + 1) / 2;
    int tiles_y = (op.h + 1) / 2;
    int bx = (tiles_x + MW_TX - 1) / MW_TX;
    int by = (tiles_y + MW_TY - 1) / MW_TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int cout = op.output_channels;
    int n_base = int(tg.y) * 32;
    int sg_n = n_base + int(sg_id) * 8;
    bool sg_valid = (sg_n < cout);

    int origin_x = tile_bx * (2 * MW_TX);
    int origin_y = tile_by * (2 * MW_TY);
    int hw = op.h * op.w;
    int cin = op.channels.x;
    int slice_elems = cout * cin;
    int in_base = op.offsets.x + image * hw * cin;

    threadgroup T (*patch)[MW_IN][KT] = reinterpret_cast<threadgroup T (*)[MW_IN][KT]>(patch_raw);
    threadgroup T (*V)[MW_T][KT] = reinterpret_cast<threadgroup T (*)[MW_T][KT]>(V_raw);
    device const T* U_base = reinterpret_cast<device const T*>(packed + (op.weights.x >> 2));

    float o00[2][2] = {{0, 0}, {0, 0}};
    float o01[2][2] = {{0, 0}, {0, 0}};
    float o10[2][2] = {{0, 0}, {0, 0}};
    float o11[2][2] = {{0, 0}, {0, 0}};

    constexpr int V4_PER_PX = KT / 4;
    constexpr int TOTAL_V4 = MW_IN * MW_IN * V4_PER_PX;
    constexpr int TX_STRIDE = KT / 4;
    constexpr int TX_TOTAL = MW_T * TX_STRIDE; // 128 for KT=32, 64 for KT=16

    for (int k0 = 0; k0 < cin; k0 += KT) {
        for (int i = int(tid); i < TOTAL_V4; i += THREADS) {
            int c4 = i % V4_PER_PX;
            int px_idx = i / V4_PER_PX;
            int lx = px_idx % MW_IN;
            int ly = px_idx / MW_IN;
            int y = origin_y + ly - 1;
            int x = origin_x + lx - 1;
            vec<T, 4> val = vec<T, 4>(0);
            int ch = k0 + c4 * 4;
            if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
                int addr = in_base + (y * op.w + x) * cin + ch;
                if constexpr (is_same_v<T, half>) {
                    device const half2* p = reinterpret_cast<device const half2*>(data + addr);
                    val = vec<T, 4>(p[0], p[1]);
                } else {
                    val = *reinterpret_cast<device const float4*>(data + addr);
                }
            }
            *reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ly][lx][c4 * 4]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int u = 0; u < 4; ++u) {
            if (int(tid) < TX_TOTAL) {
                int tile_i = int(tid) / TX_STRIDE;
                int tch = (int(tid) % TX_STRIDE) * 4;
                int ty_l = (tile_i / MW_TX) * 2;
                int tx_l = (tile_i % MW_TX) * 2;
                float4 b[4];
                for (int ix = 0; ix < 4; ++ix) {
                    float4 r = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 0][tx_l + ix][tch]));
                    float4 s = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 1][tx_l + ix][tch]));
                    float4 q = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 2][tx_l + ix][tch]));
                    float4 p = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 3][tx_l + ix][tch]));
                    b[ix] = mw_bt_col(r, s, q, p, u);
                }
                *reinterpret_cast<threadgroup vec<T, 4>*>(&V[0][tile_i][tch]) = vec<T, 4>(b[0] - b[2]);
                *reinterpret_cast<threadgroup vec<T, 4>*>(&V[1][tile_i][tch]) = vec<T, 4>(b[1] + b[2]);
                *reinterpret_cast<threadgroup vec<T, 4>*>(&V[2][tile_i][tch]) = vec<T, 4>(b[2] - b[1]);
                *reinterpret_cast<threadgroup vec<T, 4>*>(&V[3][tile_i][tch]) = vec<T, 4>(b[1] - b[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float mv[2][4][2] = {};
            if (sg_valid) {
                for (int v = 0; v < 4; ++v) {
                    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    device const T* U_slice = U_base + (u * 4 + v) * slice_elems + sg_n * cin + k0;
                    #pragma clang loop unroll(full)
                    for (int k = 0; k < KT; k += 8) {
                        SGMat a0, a1, b;
                        simdgroup_load(a0, &V[v][0][k], KT, ulong2(0, 0), false);
                        simdgroup_load(a1, &V[v][8][k], KT, ulong2(0, 0), false);
                        simdgroup_load(b, U_slice + k, cin, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc0, a0, b, acc0);
                        simdgroup_multiply_accumulate(acc1, a1, b, acc1);
                    }
                    auto t0 = acc0.thread_elements();
                    auto t1 = acc1.thread_elements();
                    mv[0][v][0] = t0[0]; mv[0][v][1] = t0[1];
                    mv[1][v][0] = t1[0]; mv[1][v][1] = t1[1];
                }
                for (int mi = 0; mi < 2; ++mi) {
                    mw_accum_row(mv[mi][0][0], mv[mi][1][0], mv[mi][2][0], mv[mi][3][0], u,
                                 o00[mi][0], o01[mi][0], o10[mi][0], o11[mi][0]);
                    mw_accum_row(mv[mi][0][1], mv[mi][1][1], mv[mi][2][1], mv[mi][3][1], u,
                                 o00[mi][1], o01[mi][1], o10[mi][1], o11[mi][1]);
                }
            }
            if (!(k0 + KT >= cin && u == 3)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg_valid) return;
    constexpr int STAGE_CORNERS = (MW_IN * MW_IN * KT * int(sizeof(T)) >= 4 * 256 * 4) ? 4 : 2;
    threadgroup float* sg_stage = reinterpret_cast<threadgroup float*>(patch_raw) + sg_id * (STAGE_CORNERS * 64);
    int lr = int(lane) / 4;
    int lc = int(lane % 4) * 2;
    int st_idx = lr * 8 + lc;
    int col = sg_n + lc;
    float b0 = op.weights.y >= 0 ? param<FloatBias>(packed, op.weights.y, col) : 0.0f;
    float b1 = op.weights.y >= 0 ? param<FloatBias>(packed, op.weights.y, col + 1) : 0.0f;

    // Fused plain MishGate mode (op.scratch == 1):
    //   - plain_exp = cout - 48 = 2 * plain_pad (304 for full, 144 for reduced).
    //   - For sg_n < plain_exp: each 8-ch SG holds (g0..g3, v0..v3); lanes 0,1 compute
    //     mish(g) * v from sg_stage and write to gate_buf (op.offsets.y, stride gate_c).
    //   - For sg_n >= plain_exp: write branch channels [g_br(24), v_br(24)] to exp_buf
    //     (op.output_offset, stride 48).
    bool fuse_gate = (op.scratch == 1);
    int plain_exp = cout - 48;
    bool is_plain = fuse_gate && (sg_n < plain_exp);
    int gate_c = op.channels.y > 0 ? op.channels.y : (cout >> 1);
    int out_stride = fuse_gate ? (is_plain ? gate_c : 48) : cout;
    int out_base = (is_plain ? op.offsets.y : op.output_offset) + image * hw * out_stride;
    int out_col = fuse_gate ? (is_plain ? ((sg_n >> 1) + lc) : (col - plain_exp)) : col;
    float bv0 = 0.0f, bv1 = 0.0f;
    if (is_plain && lc < 4 && op.weights.y >= 0) {
        bv0 = param<FloatBias>(packed, op.weights.y, col + 4);
        bv1 = param<FloatBias>(packed, op.weights.y, col + 5);
    }

    for (int mi = 0; mi < 2; ++mi) {
        int tile = mi * 8 + lr;
        int py_t = origin_y + (tile / MW_TX) * 2;
        int px_t = origin_x + (tile % MW_TX) * 2;
        if constexpr (STAGE_CORNERS == 4) {
            simdgroup_float8x8 m0, m1, m2, m3;
            m0.thread_elements()[0] = o00[mi][0]; m0.thread_elements()[1] = o00[mi][1];
            m1.thread_elements()[0] = o01[mi][0]; m1.thread_elements()[1] = o01[mi][1];
            m2.thread_elements()[0] = o10[mi][0]; m2.thread_elements()[1] = o10[mi][1];
            m3.thread_elements()[0] = o11[mi][0]; m3.thread_elements()[1] = o11[mi][1];
            simdgroup_store(m0, sg_stage +   0, 8, ulong2(0, 0), false);
            simdgroup_store(m1, sg_stage +  64, 8, ulong2(0, 0), false);
            simdgroup_store(m2, sg_stage + 128, 8, ulong2(0, 0), false);
            simdgroup_store(m3, sg_stage + 192, 8, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int corner = 0; corner < 4; ++corner) {
                mw_emit(data, sg_stage, py_t + (corner >> 1), px_t + (corner & 1), op.h, op.w,
                        corner * 64 + st_idx, is_plain, lc, b0, b1, bv0, bv1, out_base, out_stride, out_col);
            }
            if (mi == 0) simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                simdgroup_float8x8 m0, m1;
                if (half_idx == 0) {
                    m0.thread_elements()[0] = o00[mi][0]; m0.thread_elements()[1] = o00[mi][1];
                    m1.thread_elements()[0] = o01[mi][0]; m1.thread_elements()[1] = o01[mi][1];
                } else {
                    m0.thread_elements()[0] = o10[mi][0]; m0.thread_elements()[1] = o10[mi][1];
                    m1.thread_elements()[0] = o11[mi][0]; m1.thread_elements()[1] = o11[mi][1];
                }
                simdgroup_store(m0, sg_stage +  0, 8, ulong2(0, 0), false);
                simdgroup_store(m1, sg_stage + 64, 8, ulong2(0, 0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int ci = 0; ci < 2; ++ci) {
                    int corner = half_idx * 2 + ci;
                    mw_emit(data, sg_stage, py_t + (corner >> 1), px_t + (corner & 1), op.h, op.w,
                            ci * 64 + st_idx, is_plain, lc, b0, b1, bv0, bv1, out_base, out_stride, out_col);
                }
                if (!(mi == 1 && half_idx == 1)) simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void moesr_winograd_k32_f16(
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
    threadgroup half patch[MW_IN * MW_IN * 32];
    threadgroup half V[4 * MW_T * 32];
    moesr_winograd_impl<half, simdgroup_half8x8, false, 32>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void moesr_winograd_k32_mixed(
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
    threadgroup half patch[MW_IN * MW_IN * 32];
    threadgroup half V[4 * MW_T * 32];
    moesr_winograd_impl<half, simdgroup_half8x8, true, 32>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void moesr_winograd_k16_f16(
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
    threadgroup half patch[MW_IN * MW_IN * 16];
    threadgroup half V[4 * MW_T * 16];
    moesr_winograd_impl<half, simdgroup_half8x8, false, 16>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void moesr_winograd_k16_mixed(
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
    threadgroup half patch[MW_IN * MW_IN * 16];
    threadgroup half V[4 * MW_T * 16];
    moesr_winograd_impl<half, simdgroup_half8x8, true, 16>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void moesr_winograd_k16_f32(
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
    threadgroup float patch[MW_IN * MW_IN * 16];
    threadgroup float V[4 * MW_T * 16];
    moesr_winograd_impl<float, simdgroup_float8x8, true, 16>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}
