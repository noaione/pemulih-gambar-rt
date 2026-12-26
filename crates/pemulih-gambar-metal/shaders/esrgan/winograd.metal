#include "../common/math.h"

// Winograd F(2x2, 3x3) for ESRGAN (RRDBNet, nf=64, gc=32):
// - Cin = any multiple of 32 (64, 96, 128, 160, 192), reading x[64] from offsets.x
//   and growth planes (32ch each) directly from offsets.y (zero concat copy!).
// - COUT = 32 (4 SGs, 128 threads) or 64 (8 SGs, 256 threads).
// - K_TILE = 32: patch (6,400 B FP16 / 12,800 B FP32) + V[4][16][32] (4,096 B FP16 / 8,192 B FP32)
//   = 10,496 B FP16 (< 16 KB) / 20,992 B FP32 (< 32 KB).
// - Epilogue mode in op.scratch:
//     0: plain linear
//     1: LeakyReLU(0.2)
//     2: v * 0.2 + data[offsets.z]                        (RDB residual)
//     3: (v * 0.2 + data[offsets.z]) * 0.2 + data[offsets.w] (RRDB residual)
//     4: v + data[offsets.z]                              (conv_body shortcut)
// - Weight layout: U[16, COUT, Cin] from append_ohwi_winograd_*.
// - Output growth plane index (for COUT=32): op.channel_offset (0..3).

constexpr constant int EW_TX = 4;
constexpr constant int EW_TY = 4;
constexpr constant int EW_T = 16;
constexpr constant int EW_IN = 10;
constexpr constant int EW_KT = 32;

static inline float4 ew_bt_col(float4 d0, float4 d1, float4 d2, float4 d3, int u) {
    if (u == 0) return d0 - d2;
    if (u == 1) return d1 + d2;
    if (u == 2) return d2 - d1;
    return d1 - d3;
}

static inline void ew_accum_row(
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

template <typename T, typename SGMat, bool FloatBias, int COUT>
static void esrgan_winograd_impl(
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
    constexpr int THREADS = (COUT / 8) * 32; // 128 for COUT=32, 256 for COUT=64
    int tiles_x = (op.w + 1) / 2;
    int tiles_y = (op.h + 1) / 2;
    int bx = (tiles_x + EW_TX - 1) / EW_TX;
    int by = (tiles_y + EW_TY - 1) / EW_TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int origin_x = tile_bx * (2 * EW_TX);
    int origin_y = tile_by * (2 * EW_TY);
    int hw = op.h * op.w;
    int cin = op.channels.x;
    int slice_elems = COUT * cin;
    int x_base = op.offsets.x + image * hw * 64;
    int growth_plane_stride = op.batch * hw * 32;

    threadgroup T (*patch)[EW_IN][EW_KT] =
        reinterpret_cast<threadgroup T (*)[EW_IN][EW_KT]>(patch_raw);
    threadgroup T (*V)[EW_T][EW_KT] =
        reinterpret_cast<threadgroup T (*)[EW_T][EW_KT]>(V_raw);

    device const T* U_base = reinterpret_cast<device const T*>(packed + (op.weights.x >> 2));
    int sg_n = int(sg_id) * 8;

    float o00[2][2] = {{0, 0}, {0, 0}};
    float o01[2][2] = {{0, 0}, {0, 0}};
    float o10[2][2] = {{0, 0}, {0, 0}};
    float o11[2][2] = {{0, 0}, {0, 0}};

    constexpr int TOTAL_V4 = EW_IN * EW_IN * (EW_KT / 4); // 800
    bool do_tx = (int(tid) < 128);
    int t_idx = int(tid) >> 3;
    int tch = (int(tid) & 7) * 4;
    int ty_l = (t_idx / EW_TX) * 2;
    int tx_l = (t_idx % EW_TX) * 2;

    for (int k0 = 0; k0 < cin; k0 += EW_KT) {
        int src_base, src_stride, src_ch;
        if (k0 < 64) {
            src_base = x_base;
            src_stride = 64;
            src_ch = k0;
        } else {
            int plane = (k0 - 64) >> 5;
            src_base = op.offsets.y + plane * growth_plane_stride + image * hw * 32;
            src_stride = 32;
            src_ch = 0;
        }
        for (int i = int(tid); i < TOTAL_V4; i += THREADS) {
            int c4 = i & 7;
            int px_idx = i >> 3;
            int lx = px_idx % EW_IN;
            int ly = px_idx / EW_IN;
            int y = origin_y + ly - 1;
            int x = origin_x + lx - 1;
            vec<T, 4> val = vec<T, 4>(0);
            if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
                int addr = src_base + (y * op.w + x) * src_stride + src_ch + c4 * 4;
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
            if (do_tx) {
                float4 b[4];
                for (int ix = 0; ix < 4; ++ix) {
                    float4 r = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 0][tx_l + ix][tch]));
                    float4 s = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 1][tx_l + ix][tch]));
                    float4 q = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 2][tx_l + ix][tch]));
                    float4 p = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 3][tx_l + ix][tch]));
                    b[ix] = ew_bt_col(r, s, q, p, u);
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
                device const T* U_slice = U_base + (u * 4 + v) * slice_elems + sg_n * cin + k0;
                #pragma clang loop unroll(full)
                for (int k = 0; k < EW_KT; k += 8) {
                    SGMat a0, a1, b;
                    simdgroup_load(a0, &V[v][0][k], EW_KT, ulong2(0, 0), false);
                    simdgroup_load(a1, &V[v][8][k], EW_KT, ulong2(0, 0), false);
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
                ew_accum_row(mv[mi][0][0], mv[mi][1][0], mv[mi][2][0], mv[mi][3][0], u,
                             o00[mi][0], o01[mi][0], o10[mi][0], o11[mi][0]);
                ew_accum_row(mv[mi][0][1], mv[mi][1][1], mv[mi][2][1], mv[mi][3][1], u,
                             o00[mi][1], o01[mi][1], o10[mi][1], o11[mi][1]);
            }
            if (!(k0 + EW_KT >= cin && u == 3)) {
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
    int out_base = op.output_offset + op.channel_offset * growth_plane_stride + image * hw * COUT;
    int sc_base = op.offsets.z >= 0 ? (op.offsets.z + image * hw * COUT) : -1;
    int outer_base = op.offsets.w >= 0 ? (op.offsets.w + image * hw * COUT) : -1;
    int mode = op.scratch;

    for (int mi = 0; mi < 2; ++mi) {
        int tile = mi * 8 + lr;
        int py_t = origin_y + (tile / EW_TX) * 2;
        int px_t = origin_x + (tile % EW_TX) * 2;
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
                if (mode == 1) { // LeakyReLU(0.2)
                    v0 = v0 < 0.0f ? 0.2f * v0 : v0;
                    v1 = v1 < 0.0f ? 0.2f * v1 : v1;
                } else if (mode == 2 || mode == 3) { // RDB / RRDB residual
                    v0 = fma(v0, 0.2f, float(data[sc_base + rel]));
                    v1 = fma(v1, 0.2f, float(data[sc_base + rel + 1]));
                    if (mode == 3) {
                        v0 = fma(v0, 0.2f, float(data[outer_base + rel]));
                        v1 = fma(v1, 0.2f, float(data[outer_base + rel + 1]));
                    }
                } else if (mode == 4) { // conv_body shortcut
                    v0 += float(data[sc_base + rel]);
                    v1 += float(data[sc_base + rel + 1]);
                }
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

kernel void esrgan_winograd_32_f16(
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
    threadgroup half patch[EW_IN * EW_IN * EW_KT];
    threadgroup half V[4 * EW_T * EW_KT];
    esrgan_winograd_impl<half, simdgroup_half8x8, false, 32>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void esrgan_winograd_32_mixed(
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
    threadgroup half patch[EW_IN * EW_IN * EW_KT];
    threadgroup half V[4 * EW_T * EW_KT];
    esrgan_winograd_impl<half, simdgroup_half8x8, true, 32>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void esrgan_winograd_32_f32(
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
    threadgroup float patch[EW_IN * EW_IN * EW_KT];
    threadgroup float V[4 * EW_T * EW_KT];
    esrgan_winograd_impl<float, simdgroup_float8x8, true, 32>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void esrgan_winograd_64_f16(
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
    threadgroup half patch[EW_IN * EW_IN * EW_KT];
    threadgroup half V[4 * EW_T * EW_KT];
    esrgan_winograd_impl<half, simdgroup_half8x8, false, 64>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void esrgan_winograd_64_mixed(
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
    threadgroup half patch[EW_IN * EW_IN * EW_KT];
    threadgroup half V[4 * EW_T * EW_KT];
    esrgan_winograd_impl<half, simdgroup_half8x8, true, 64>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void esrgan_winograd_64_f32(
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
    threadgroup float patch[EW_IN * EW_IN * EW_KT];
    threadgroup float V[4 * EW_T * EW_KT];
    esrgan_winograd_impl<float, simdgroup_float8x8, true, 64>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}
