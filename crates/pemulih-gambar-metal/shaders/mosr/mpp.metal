#include "../mpp/common.h"

// MoSR Metal 4 MPP TensorOps fused fc1 Winograd F(2x2, 3x3) + GateSplit k0 kernels.
// Opt-in via `metal:tensor_ops=1`, targeting Apple10 / M5 Neural Accelerators.
// Regular 3x3 MoSR convs reuse `moesr_mpp_winograd_{k32,k16}_{f16,mixed}`.
// Each 8-ch group holds an interleaved (g0..g3, v0..v3) pair:
//   - col < plain_exp:  writes mish(g)*v -> gate_buf[px * gate_c + (col & ~7)/2 + (col & 3)]
//   - col >= plain_exp: writes mish(g) -> br_buf (4-ch planar), v -> dw_in_buf (4-ch planar)

constexpr constant int MPP_MS_TX = 4;
constexpr constant int MPP_MS_TY = 4;
constexpr constant int MPP_MS_T = 16;
constexpr constant int MPP_MS_IN = 10;

inline float4 mpp_ms_bt_col(float4 d0, float4 d1, float4 d2, float4 d3, int u) {
    if (u == 0) return d0 - d2;
    if (u == 1) return d1 + d2;
    if (u == 2) return d2 - d1;
    return d1 - d3;
}

template <bool FloatBias, int KT>
static void mosr_mpp_winograd_fc1_impl(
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
    int bx = (tiles_x + MPP_MS_TX - 1) / MPP_MS_TX;
    int by = (tiles_y + MPP_MS_TY - 1) / MPP_MS_TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int cout = op.output_channels;
    int n_base = int(tg.y) * 32;
    int n_valid = min(32, cout - n_base);
    if (n_valid <= 0) return;

    int origin_x = tile_bx * (2 * MPP_MS_TX);
    int origin_y = tile_by * (2 * MPP_MS_TY);
    int hw = op.h * op.w;
    int pixels = op.batch * hw;
    int cin = op.channels.x;
    int slice_elems = cout * cin;
    int in_base = op.offsets.x + image * hw * cin;

    threadgroup half (*patch)[MPP_MS_IN][KT] =
        reinterpret_cast<threadgroup half (*)[MPP_MS_IN][KT]>(patch_raw);
    threadgroup half (*V)[MPP_MS_T][KT] =
        reinterpret_cast<threadgroup half (*)[MPP_MS_T][KT]>(V_raw);

    device half* U_base =
        reinterpret_cast<device half*>(const_cast<device uint*>(packed + (op.weights.x >> 2)));

    constexpr auto desc = matmul2d_descriptor(
        MPP_MS_T, 32, KT,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> mm_op;

    auto tV0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        &V[0][0][0], dextents<int32_t, 2>(KT, MPP_MS_T));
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

    constexpr int V4_PER_PX = KT / 4;
    constexpr int TOTAL_H4 = MPP_MS_IN * MPP_MS_IN * V4_PER_PX;
    constexpr int TX_TOTAL = MPP_MS_T * V4_PER_PX;

    for (int k0 = 0; k0 < cin; k0 += KT) {
        for (int i = int(tid); i < TOTAL_H4; i += THREADS) {
            int c4 = i % V4_PER_PX;
            int px_idx = i / V4_PER_PX;
            int lx = px_idx % MPP_MS_IN;
            int ly = px_idx / MPP_MS_IN;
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
                int ty_l = (t_idx / MPP_MS_TX) * 2;
                int tx_l = (t_idx % MPP_MS_TX) * 2;
                float4 b[4];
                for (int ix = 0; ix < 4; ++ix) {
                    float4 r = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + ix][tch]));
                    float4 s = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + ix][tch]));
                    float4 q = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + ix][tch]));
                    float4 p = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + ix][tch]));
                    b[ix] = mpp_ms_bt_col(r, s, q, p, u);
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
                    &V[v][0][0], dextents<int32_t, 2>(KT, MPP_MS_T));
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
    constexpr int OUT_ELEMS = MPP_MS_T * 32; // 512 floats = 2,048 B/corner
    int plain_exp = op.channels.z;
    int gate_buf = op.offsets.y;
    int gate_c = op.channels.y;
    int dw_in_buf = op.offsets.z;
    int dim = (cout - plain_exp) >> 1;
    int br_buf = dw_in_buf + dim * pixels;

    auto write_corner = [&](threadgroup float* st, int corner) {
        int dy = corner >> 1;
        int dx = corner & 1;
        // 16 tiles * 16 g-lanes = 256 pairs per corner (128 threads * 2 iterations).
        for (int pair_i = int(tid); pair_i < MPP_MS_T * 16; pair_i += THREADS) {
            int t = pair_i >> 4;
            int g_idx = pair_i & 15;
            int group = g_idx >> 2;
            int lane4 = g_idx & 3;
            int local_c = (group << 3) + lane4;
            int col = n_base + local_c;
            if (col >= cout) continue;
            int py = origin_y + (t / MPP_MS_TX) * 2 + dy;
            int px = origin_x + (t % MPP_MS_TX) * 2 + dx;
            if (py >= op.h || px >= op.w) continue;
            int s_idx = (t << 5) + local_c;
            float gv = st[s_idx] + (FloatBias ? load_bias_f32(packed, op.weights.y, col)
                                              : load_bias_f16(packed, op.weights.y, col));
            float vv = st[s_idx + 4] + (FloatBias ? load_bias_f32(packed, op.weights.y, col + 4)
                                                  : load_bias_f16(packed, op.weights.y, col + 4));
            float gm = mish_f(float(half(gv)));
            int px_idx = (image * op.h + py) * op.w + px;
            if (col < plain_exp) {
                int dst_col = ((col & ~7) >> 1) + lane4;
                data[gate_buf + px_idx * gate_c + dst_col] = half(gm * float(half(vv)));
            } else {
                int slice = (col - plain_exp) >> 3;
                int po = (slice * pixels + px_idx) * 4 + lane4;
                data[br_buf + po] = half(gm);
                data[dw_in_buf + po] = half(vv);
            }
        }
    };

    if constexpr (KT == 32) {
        threadgroup float* s0 = reinterpret_cast<threadgroup float*>(V_raw);
        threadgroup float* s1 = s0 + OUT_ELEMS;
        threadgroup float* s2 = reinterpret_cast<threadgroup float*>(patch_raw);
        threadgroup float* s3 = s2 + OUT_ELEMS;
        o00.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s0, dextents<int32_t, 2>(32, MPP_MS_T)));
        o01.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s1, dextents<int32_t, 2>(32, MPP_MS_T)));
        o10.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s2, dextents<int32_t, 2>(32, MPP_MS_T)));
        o11.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s3, dextents<int32_t, 2>(32, MPP_MS_T)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        write_corner(s0, 0);
        write_corner(s1, 1);
        write_corner(s2, 2);
        write_corner(s3, 3);
    } else {
        threadgroup float* s0 = reinterpret_cast<threadgroup float*>(V_raw);
        threadgroup float* s1 = reinterpret_cast<threadgroup float*>(patch_raw);
        o00.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s0, dextents<int32_t, 2>(32, MPP_MS_T)));
        o01.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s1, dextents<int32_t, 2>(32, MPP_MS_T)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        write_corner(s0, 0);
        write_corner(s1, 1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o10.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s0, dextents<int32_t, 2>(32, MPP_MS_T)));
        o11.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s1, dextents<int32_t, 2>(32, MPP_MS_T)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        write_corner(s0, 2);
        write_corner(s1, 3);
    }
}

kernel void mosr_mpp_winograd_fc1_k32_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_MS_IN * MPP_MS_IN * 32];
    threadgroup half V[4 * MPP_MS_T * 32];
    mosr_mpp_winograd_fc1_impl<false, 32>(data, packed, op, tg, tid, patch, V);
}

kernel void mosr_mpp_winograd_fc1_k32_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_MS_IN * MPP_MS_IN * 32];
    threadgroup half V[4 * MPP_MS_T * 32];
    mosr_mpp_winograd_fc1_impl<true, 32>(data, packed, op, tg, tid, patch, V);
}

kernel void mosr_mpp_winograd_fc1_k16_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_MS_IN * MPP_MS_IN * 16];
    threadgroup half V[4 * MPP_MS_T * 16];
    mosr_mpp_winograd_fc1_impl<false, 16>(data, packed, op, tg, tid, patch, V);
}

kernel void mosr_mpp_winograd_fc1_k16_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_MS_IN * MPP_MS_IN * 16];
    threadgroup half V[4 * MPP_MS_T * 16];
    mosr_mpp_winograd_fc1_impl<true, 16>(data, packed, op, tg, tid, patch, V);
}
