#include "../mpp/common.h"

// MoESR Metal 4 MPP TensorOps Winograd F(2x2, 3x3) kernels (reused by MoSR regular 3x3 convs).
// Opt-in via `metal:tensor_ops=1`, targeting Apple10 / M5 Neural Accelerators.
// Reuses the exact same U[16, Cout, Cin] FP16 weight layout as shaders/moesr/winograd.metal.
// Block geometry: 4x4 2x2 output tiles (M=16 tiles, 8x8 px), N_TILE=32, 4 simdgroups (128 thr).
// TG mem:
//   - KT=32: patch[10x10x32] (6,400 B) + V[4x16x32] (4,096 B) = 10,496 B (< 16 KB)
//   - KT=16: patch[10x10x16] (3,200 B) + V[4x16x16] (2,048 B) =  5,248 B (<  8 KB)
// Epilogue mode (op.scratch):
//   - 0: linear output (guarded by col < cout)
//   - 1: fused plain MishGate (same contract as shaders/moesr/winograd.metal)

constexpr constant int MPP_MW_TX = 4;
constexpr constant int MPP_MW_TY = 4;
constexpr constant int MPP_MW_T = 16;
constexpr constant int MPP_MW_IN = 10;

inline float4 mpp_mw_bt_col(float4 d0, float4 d1, float4 d2, float4 d3, int u) {
    if (u == 0) return d0 - d2;
    if (u == 1) return d1 + d2;
    if (u == 2) return d2 - d1;
    return d1 - d3;
}

template <bool FloatBias, int KT>
static void moesr_mpp_winograd_impl(
    device half* data,
    device const uint* packed,
    constant Push& op,
    uint3 tg,
    uint tid,
    threadgroup half* patch_raw,
    threadgroup half* V_raw
) {
    constexpr int THREADS = 128; // 4 simdgroups
    int tiles_x = (op.w + 1) / 2;
    int tiles_y = (op.h + 1) / 2;
    int bx = (tiles_x + MPP_MW_TX - 1) / MPP_MW_TX;
    int by = (tiles_y + MPP_MW_TY - 1) / MPP_MW_TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int cout = op.output_channels;
    int n_base = int(tg.y) * 32;
    int n_valid = min(32, cout - n_base);
    if (n_valid <= 0) return;

    int origin_x = tile_bx * (2 * MPP_MW_TX);
    int origin_y = tile_by * (2 * MPP_MW_TY);
    int hw = op.h * op.w;
    int cin = op.channels.x;
    int slice_elems = cout * cin;
    int in_base = op.offsets.x + image * hw * cin;

    threadgroup half (*patch)[MPP_MW_IN][KT] =
        reinterpret_cast<threadgroup half (*)[MPP_MW_IN][KT]>(patch_raw);
    threadgroup half (*V)[MPP_MW_T][KT] =
        reinterpret_cast<threadgroup half (*)[MPP_MW_T][KT]>(V_raw);

    device half* U_base =
        reinterpret_cast<device half*>(const_cast<device uint*>(packed + (op.weights.x >> 2)));

    constexpr auto desc = matmul2d_descriptor(
        MPP_MW_T, 32, KT,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> mm_op;

    auto tV0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        &V[0][0][0], dextents<int32_t, 2>(KT, MPP_MW_T));
    auto tU0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        U_base + n_base * cin, dextents<int32_t, 2>(KT, n_valid));
    auto o00 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto o01 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto o10 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto o11 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o00.get_capacity(); ++i) {
        o00[i] = 0.0f; o01[i] = 0.0f; o10[i] = 0.0f; o11[i] = 0.0f;
    }

    constexpr int V4_PER_PX = KT / 4; // 8 for KT=32, 4 for KT=16
    constexpr int TOTAL_H4 = MPP_MW_IN * MPP_MW_IN * V4_PER_PX;
    constexpr int TX_TOTAL = MPP_MW_T * V4_PER_PX; // 128 for KT=32, 64 for KT=16

    for (int k0 = 0; k0 < cin; k0 += KT) {
        for (int i = int(tid); i < TOTAL_H4; i += THREADS) {
            int c4 = i % V4_PER_PX;
            int px_idx = i / V4_PER_PX;
            int lx = px_idx % MPP_MW_IN;
            int ly = px_idx / MPP_MW_IN;
            int y = origin_y + ly - 1;
            int x = origin_x + lx - 1;
            half4 val = half4(0.0h);
            if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
                int addr = in_base + (y * op.w + x) * cin + k0 + c4 * 4;
                device const half2* p = reinterpret_cast<device const half2*>(data + addr);
                val = half4(p[0], p[1]);
            }
            *reinterpret_cast<threadgroup half4*>(&patch[ly][lx][c4 * 4]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int u = 0; u < 4; ++u) {
            if (int(tid) < TX_TOTAL) {
                int t_idx = int(tid) / V4_PER_PX;
                int tch = (int(tid) % V4_PER_PX) * 4;
                int ty_l = (t_idx / MPP_MW_TX) * 2;
                int tx_l = (t_idx % MPP_MW_TX) * 2;
                float4 b[4];
                for (int ix = 0; ix < 4; ++ix) {
                    float4 r = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + ix][tch]));
                    float4 s = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + ix][tch]));
                    float4 q = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + ix][tch]));
                    float4 p = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + ix][tch]));
                    b[ix] = mpp_mw_bt_col(r, s, q, p, u);
                }
                *reinterpret_cast<threadgroup half4*>(&V[0][t_idx][tch]) = half4(b[0] - b[2]);
                *reinterpret_cast<threadgroup half4*>(&V[1][t_idx][tch]) = half4(b[1] + b[2]);
                *reinterpret_cast<threadgroup half4*>(&V[2][t_idx][tch]) = half4(b[2] - b[1]);
                *reinterpret_cast<threadgroup half4*>(&V[3][t_idx][tch]) = half4(b[1] - b[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float su0 = (u <= 2) ? 1.0f : 0.0f;
            float su1 = (u == 1) ? 1.0f : ((u == 2 || u == 3) ? -1.0f : 0.0f);
            #pragma clang loop unroll(full)
            for (int v = 0; v < 4; ++v) {
                float sv0 = (v <= 2) ? 1.0f : 0.0f;
                float sv1 = (v == 1) ? 1.0f : ((v == 2 || v == 3) ? -1.0f : 0.0f);
                float c00 = su0 * sv0, c01 = su0 * sv1, c10 = su1 * sv0, c11 = su1 * sv1;

                auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                    &V[v][0][0], dextents<int32_t, 2>(KT, MPP_MW_T));
                device half* u_ptr = U_base + (u * 4 + v) * slice_elems + n_base * cin + k0;
                auto tUv = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    u_ptr, dextents<int32_t, 2>(cin, n_valid));
                auto mT = mm_op.template get_destination_cooperative_tensor<decltype(tV), decltype(tUv), float>();
                mm_op.run(tV, tUv, mT);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < mT.get_capacity(); ++i) {
                    if (mT.is_valid_element(i)) {
                        float m = mT[i];
                        o00[i] += c00 * m; o01[i] += c01 * m; o10[i] += c10 * m; o11[i] += c11 * m;
                    }
                }
            }
            if (!(k0 + KT >= cin && u == 3)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr int OUT_ELEMS = MPP_MW_T * 32; // 512 floats = 2,048 B/corner
    bool fuse_gate = (op.scratch == 1);
    int plain_exp = cout - 48;
    int gate_c = op.channels.y > 0 ? op.channels.y : (cout >> 1);
    int gate_base = op.offsets.y + image * hw * gate_c;
    int exp_base = op.output_offset + image * hw * 48;
    int out_base = op.output_offset + image * hw * cout;

    auto write_corner = [&](threadgroup float* st, int corner) {
        int dy = corner >> 1;
        int dx = corner & 1;
        for (int idx = int(tid); idx < OUT_ELEMS; idx += THREADS) {
            int t = idx >> 5;
            int local_c = idx & 31;
            int col = n_base + local_c;
            if (col >= cout) continue;
            int py = origin_y + (t / MPP_MW_TX) * 2 + dy;
            int px = origin_x + (t % MPP_MW_TX) * 2 + dx;
            if (py >= op.h || px >= op.w) continue;
            float v = st[idx];
            if (op.weights.y >= 0) {
                v += FloatBias ? load_bias_f32(packed, op.weights.y, col)
                               : load_bias_f16(packed, op.weights.y, col);
            }
            if (!fuse_gate) {
                data[out_base + (py * op.w + px) * cout + col] = half(v);
            } else if (col < plain_exp) {
                // Each 8-ch group holds (g0..g3, v0..v3); only lower 4 lanes emit.
                if ((local_c & 7) >= 4) continue;
                float vv = st[idx + 4];
                if (op.weights.y >= 0) {
                    vv += FloatBias ? load_bias_f32(packed, op.weights.y, col + 4)
                                    : load_bias_f16(packed, op.weights.y, col + 4);
                }
                float gv = float(half(v));
                float r = mish_f(gv) * float(half(vv));
                int dst_col = ((col & ~7) >> 1) + (local_c & 3);
                data[gate_base + (py * op.w + px) * gate_c + dst_col] = half(r);
            } else {
                data[exp_base + (py * op.w + px) * 48 + (col - plain_exp)] = half(v);
            }
        }
    };

    if constexpr (KT == 32) {
        threadgroup float* s0 = reinterpret_cast<threadgroup float*>(V_raw);
        threadgroup float* s1 = s0 + OUT_ELEMS;
        threadgroup float* s2 = reinterpret_cast<threadgroup float*>(patch_raw);
        threadgroup float* s3 = s2 + OUT_ELEMS;
        o00.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s0, dextents<int32_t, 2>(32, MPP_MW_T)));
        o01.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s1, dextents<int32_t, 2>(32, MPP_MW_T)));
        o10.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s2, dextents<int32_t, 2>(32, MPP_MW_T)));
        o11.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s3, dextents<int32_t, 2>(32, MPP_MW_T)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        write_corner(s0, 0);
        write_corner(s1, 1);
        write_corner(s2, 2);
        write_corner(s3, 3);
    } else {
        threadgroup float* s0 = reinterpret_cast<threadgroup float*>(V_raw);
        threadgroup float* s1 = reinterpret_cast<threadgroup float*>(patch_raw);
        o00.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s0, dextents<int32_t, 2>(32, MPP_MW_T)));
        o01.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s1, dextents<int32_t, 2>(32, MPP_MW_T)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        write_corner(s0, 0);
        write_corner(s1, 1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o10.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s0, dextents<int32_t, 2>(32, MPP_MW_T)));
        o11.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s1, dextents<int32_t, 2>(32, MPP_MW_T)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        write_corner(s0, 2);
        write_corner(s1, 3);
    }
}

kernel void moesr_mpp_winograd_k32_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_MW_IN * MPP_MW_IN * 32];
    threadgroup half V[4 * MPP_MW_T * 32];
    moesr_mpp_winograd_impl<false, 32>(data, packed, op, tg, tid, patch, V);
}

kernel void moesr_mpp_winograd_k32_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_MW_IN * MPP_MW_IN * 32];
    threadgroup half V[4 * MPP_MW_T * 32];
    moesr_mpp_winograd_impl<true, 32>(data, packed, op, tg, tid, patch, V);
}

kernel void moesr_mpp_winograd_k16_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_MW_IN * MPP_MW_IN * 16];
    threadgroup half V[4 * MPP_MW_T * 16];
    moesr_mpp_winograd_impl<false, 16>(data, packed, op, tg, tid, patch, V);
}

kernel void moesr_mpp_winograd_k16_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_MW_IN * MPP_MW_IN * 16];
    threadgroup half V[4 * MPP_MW_T * 16];
    moesr_mpp_winograd_impl<true, 16>(data, packed, op, tg, tid, patch, V);
}
