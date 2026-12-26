#include "../mpp/common.h"

// FiGSR Metal 4 MPP TensorOps Winograd F(2x2, 3x3) kernels for:
// - expand:  Cin=32 -> Cout=160 (4x4 tiles, M=16, 5 passes of N=32, optional split output + SiLU)
// - project: Cin=80 -> Cout=32  (4x2 tiles, M=8, single K=80 pass, optional residual add)
//
// Opt-in via `metal:tensor_ops=1`, targeting Apple10 / M5 Neural Accelerators.
// Reuses the exact same U[16, Cout, Cin] FP16 weight layout as shaders/figsr/winograd.metal.

constexpr constant int MPP_FW_TX = 4;
constexpr constant int MPP_FW_TY_EXP = 4;
constexpr constant int MPP_FW_T_EXP = MPP_FW_TX * MPP_FW_TY_EXP; // 16
constexpr constant int MPP_FW_IN_W = 2 * MPP_FW_TX + 2; // 10
constexpr constant int MPP_FW_IN_H_EXP = 2 * MPP_FW_TY_EXP + 2; // 10

constexpr constant int MPP_FW_TY_PROJ = 2;
constexpr constant int MPP_FW_T_PROJ = MPP_FW_TX * MPP_FW_TY_PROJ; // 8
constexpr constant int MPP_FW_IN_H_PROJ = 2 * MPP_FW_TY_PROJ + 2; // 6

constexpr constant int MPP_EXP_CIN = 32;
constexpr constant int MPP_EXP_COUT = 160;
constexpr constant int MPP_EXP_NT = 32;

constexpr constant int MPP_PROJ_CIN = 80;
constexpr constant int MPP_PROJ_COUT = 32;

inline float4 mpp_fw_bt_col(float4 d0, float4 d1, float4 d2, float4 d3, int u) {
    if (u == 0) return d0 - d2;
    if (u == 1) return d1 + d2;
    if (u == 2) return d2 - d1;
    return d1 - d3;
}

// ============================================================================
// expand: Cin=32 -> Cout=160 (5 passes of N=32 to keep register pressure low)
// ============================================================================
template <bool FloatBias>
static void figsr_mpp_winograd_expand_impl(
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
    int bx = (tiles_x + MPP_FW_TX - 1) / MPP_FW_TX;
    int by = (tiles_y + MPP_FW_TY_EXP - 1) / MPP_FW_TY_EXP;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int origin_x = tile_bx * (2 * MPP_FW_TX);
    int origin_y = tile_by * (2 * MPP_FW_TY_EXP);
    int hw = op.h * op.w;
    int in_base = op.offsets.x + image * hw * MPP_EXP_CIN;
    int row_stride = op.w * MPP_EXP_CIN;

    threadgroup half (*patch)[MPP_FW_IN_W][MPP_EXP_CIN] =
        reinterpret_cast<threadgroup half (*)[MPP_FW_IN_W][MPP_EXP_CIN]>(patch_raw);
    threadgroup half (*V)[MPP_FW_T_EXP][MPP_EXP_CIN] =
        reinterpret_cast<threadgroup half (*)[MPP_FW_T_EXP][MPP_EXP_CIN]>(V_raw);
    threadgroup float* stage_raw = reinterpret_cast<threadgroup float*>(V_raw);

    constexpr int TOTAL_H4 = MPP_FW_IN_H_EXP * MPP_FW_IN_W * (MPP_EXP_CIN / 4); // 800 half4s
    for (int i = int(tid); i < TOTAL_H4; i += THREADS) {
        int c4 = i & 7;
        int px_idx = i >> 3;
        int lx = px_idx % MPP_FW_IN_W;
        int ly = px_idx / MPP_FW_IN_W;
        int y = origin_y + ly - 1;
        int x = origin_x + lx - 1;
        half4 val = half4(0.0h);
        if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
            int addr = in_base + y * row_stride + x * MPP_EXP_CIN + c4 * 4;
            device const half2* p = reinterpret_cast<device const half2*>(data + addr);
            val = half4(p[0], p[1]);
        }
        *reinterpret_cast<threadgroup half4*>(&patch[ly][lx][c4 * 4]) = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int SLICE_ELEMS = MPP_EXP_COUT * MPP_EXP_CIN;
    device half* U_base =
        reinterpret_cast<device half*>(const_cast<device uint*>(packed + (op.weights.x >> 2)));

    constexpr auto desc = matmul2d_descriptor(
        MPP_FW_T_EXP, MPP_EXP_NT, MPP_EXP_CIN,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> mm_op;

    auto tV0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        &V[0][0][0], dextents<int32_t, 2>(MPP_EXP_CIN, MPP_FW_T_EXP));
    auto tU0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        U_base, dextents<int32_t, 2>(MPP_EXP_CIN, MPP_EXP_NT));
    auto tStage = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        stage_raw, dextents<int32_t, 2>(MPP_EXP_NT, MPP_FW_T_EXP));

    bool split_out = (op.offsets.y >= 0);
    bool fuse_silu = split_out && (op.scratch != 0);
    int out_base = op.output_offset + image * hw * (split_out ? 80 : MPP_EXP_COUT);
    int v_base = op.offsets.y + image * hw * 48;
    int br_stride = op.batch * hw * 8;

    // 16 tiles * 8 half4 groups = 128 transform items (1 per thread).
    int t_idx = int(tid) >> 3;
    int ch_t = (int(tid) & 7) * 4;
    int ty_l = (t_idx / MPP_FW_TX) * 2;
    int tx_l = (t_idx % MPP_FW_TX) * 2;

    for (int n_base = 0; n_base < MPP_EXP_COUT; n_base += MPP_EXP_NT) {
        auto o00 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
        auto o01 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
        auto o10 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
        auto o11 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o00.get_capacity(); ++i) {
            o00[i] = 0.0f; o01[i] = 0.0f; o10[i] = 0.0f; o11[i] = 0.0f;
        }

        for (int u = 0; u < 4; ++u) {
            float4 b[4];
            for (int ix = 0; ix < 4; ++ix) {
                float4 r = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + ix][ch_t]));
                float4 s = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + ix][ch_t]));
                float4 q = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + ix][ch_t]));
                float4 p = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + ix][ch_t]));
                b[ix] = mpp_fw_bt_col(r, s, q, p, u);
            }
            *reinterpret_cast<threadgroup half4*>(&V[0][t_idx][ch_t]) = half4(b[0] - b[2]);
            *reinterpret_cast<threadgroup half4*>(&V[1][t_idx][ch_t]) = half4(b[1] + b[2]);
            *reinterpret_cast<threadgroup half4*>(&V[2][t_idx][ch_t]) = half4(b[2] - b[1]);
            *reinterpret_cast<threadgroup half4*>(&V[3][t_idx][ch_t]) = half4(b[1] - b[3]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float su0 = (u <= 2) ? 1.0f : 0.0f;
            float su1 = (u == 1) ? 1.0f : ((u == 2 || u == 3) ? -1.0f : 0.0f);
            for (int v = 0; v < 4; ++v) {
                float sv0 = (v <= 2) ? 1.0f : 0.0f;
                float sv1 = (v == 1) ? 1.0f : ((v == 2 || v == 3) ? -1.0f : 0.0f);
                float c00 = su0 * sv0, c01 = su0 * sv1, c10 = su1 * sv0, c11 = su1 * sv1;

                auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                    &V[v][0][0], dextents<int32_t, 2>(MPP_EXP_CIN, MPP_FW_T_EXP));
                device half* u_ptr = U_base + (u * 4 + v) * SLICE_ELEMS + n_base * MPP_EXP_CIN;
                auto tUv = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    u_ptr, dextents<int32_t, 2>(MPP_EXP_CIN, MPP_EXP_NT));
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
            if (u < 3) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Reuse V_raw (4,096 B) for staging 16 * 32 floats (2,048 B).
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr int OUT_ELEMS = MPP_FW_T_EXP * MPP_EXP_NT; // 512
        for (int corner = 0; corner < 4; ++corner) {
            int dy = corner >> 1;
            int dx = corner & 1;
            if (corner == 0) o00.store(tStage);
            else if (corner == 1) o01.store(tStage);
            else if (corner == 2) o10.store(tStage);
            else o11.store(tStage);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int idx = int(tid); idx < OUT_ELEMS; idx += THREADS) {
                int t = idx / MPP_EXP_NT;
                int local_c = idx - t * MPP_EXP_NT;
                int col = n_base + local_c;
                int py = origin_y + (t / MPP_FW_TX) * 2 + dy;
                int px = origin_x + (t % MPP_FW_TX) * 2 + dx;
                if (py < op.h && px < op.w) {
                    float val = stage_raw[idx];
                    if (op.weights.y >= 0) {
                        val += FloatBias ? load_bias_f32(packed, op.weights.y, col)
                                       : load_bias_f16(packed, op.weights.y, col);
                    }
                    int dst_base, dst_stride, dst_col;
                    if (!split_out) {
                        dst_base = out_base; dst_stride = MPP_EXP_COUT; dst_col = col;
                    } else if (col < 80) {
                        if (fuse_silu) {
                            val = round_binary16(val);
                            val *= sigmoid_f(val);
                        }
                        dst_base = out_base; dst_stride = 80; dst_col = col;
                    } else if (col < 128) {
                        dst_base = v_base; dst_stride = 48; dst_col = col - 80;
                    } else {
                        int br = (col - 128) >> 3;
                        dst_base = op.offsets.z + br * br_stride + image * hw * 8;
                        dst_stride = 8;
                        dst_col = col & 7;
                    }
                    data[dst_base + (py * op.w + px) * dst_stride + dst_col] = half(val);
                }
            }
            if (!(n_base + MPP_EXP_NT >= MPP_EXP_COUT && corner == 3)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ============================================================================
// project: Cin=80 -> Cout=32 (4x2 tiles, M=8, single contiguous K=80 pass)
// ============================================================================
template <bool FloatBias>
static void figsr_mpp_winograd_project_impl(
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
    int bx = (tiles_x + MPP_FW_TX - 1) / MPP_FW_TX;
    int by = (tiles_y + MPP_FW_TY_PROJ - 1) / MPP_FW_TY_PROJ;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int origin_x = tile_bx * (2 * MPP_FW_TX);
    int origin_y = tile_by * (2 * MPP_FW_TY_PROJ);
    int hw = op.h * op.w;
    int in_base = op.offsets.x + image * hw * MPP_PROJ_CIN;
    int row_stride = op.w * MPP_PROJ_CIN;

    threadgroup half (*patch)[MPP_FW_IN_W][MPP_PROJ_CIN] =
        reinterpret_cast<threadgroup half (*)[MPP_FW_IN_W][MPP_PROJ_CIN]>(patch_raw);
    threadgroup half (*V)[MPP_FW_T_PROJ][MPP_PROJ_CIN] =
        reinterpret_cast<threadgroup half (*)[MPP_FW_T_PROJ][MPP_PROJ_CIN]>(V_raw);
    threadgroup float* stage_raw = reinterpret_cast<threadgroup float*>(V_raw);

    constexpr int TOTAL_H4 = MPP_FW_IN_H_PROJ * MPP_FW_IN_W * (MPP_PROJ_CIN / 4); // 1200 half4s
    for (int i = int(tid); i < TOTAL_H4; i += THREADS) {
        int c4 = i % (MPP_PROJ_CIN / 4);
        int px_idx = i / (MPP_PROJ_CIN / 4);
        int lx = px_idx % MPP_FW_IN_W;
        int ly = px_idx / MPP_FW_IN_W;
        int y = origin_y + ly - 1;
        int x = origin_x + lx - 1;
        half4 val = half4(0.0h);
        if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
            int addr = in_base + y * row_stride + x * MPP_PROJ_CIN + c4 * 4;
            device const half2* p = reinterpret_cast<device const half2*>(data + addr);
            val = half4(p[0], p[1]);
        }
        *reinterpret_cast<threadgroup half4*>(&patch[ly][lx][c4 * 4]) = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int SLICE_ELEMS = MPP_PROJ_COUT * MPP_PROJ_CIN;
    device half* U_base =
        reinterpret_cast<device half*>(const_cast<device uint*>(packed + (op.weights.x >> 2)));

    constexpr auto desc = matmul2d_descriptor(
        MPP_FW_T_PROJ, MPP_PROJ_COUT, MPP_PROJ_CIN,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> mm_op;

    auto tV0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        &V[0][0][0], dextents<int32_t, 2>(MPP_PROJ_CIN, MPP_FW_T_PROJ));
    auto tU0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        U_base, dextents<int32_t, 2>(MPP_PROJ_CIN, MPP_PROJ_COUT));
    auto o00 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto o01 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto o10 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto o11 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o00.get_capacity(); ++i) {
        o00[i] = 0.0f; o01[i] = 0.0f; o10[i] = 0.0f; o11[i] = 0.0f;
    }

    // 8 tiles * 20 half4 groups = 160 transform items across 128 threads.
    constexpr int T_ITEMS = MPP_FW_T_PROJ * (MPP_PROJ_CIN / 4);
    for (int u = 0; u < 4; ++u) {
        for (int item = int(tid); item < T_ITEMS; item += THREADS) {
            int t_idx = item / (MPP_PROJ_CIN / 4);
            int ch = (item % (MPP_PROJ_CIN / 4)) * 4;
            int ty_l = (t_idx / MPP_FW_TX) * 2;
            int tx_l = (t_idx % MPP_FW_TX) * 2;
            float4 b[4];
            for (int ix = 0; ix < 4; ++ix) {
                float4 r = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + ix][ch]));
                float4 s = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + ix][ch]));
                float4 q = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + ix][ch]));
                float4 p = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + ix][ch]));
                b[ix] = mpp_fw_bt_col(r, s, q, p, u);
            }
            *reinterpret_cast<threadgroup half4*>(&V[0][t_idx][ch]) = half4(b[0] - b[2]);
            *reinterpret_cast<threadgroup half4*>(&V[1][t_idx][ch]) = half4(b[1] + b[2]);
            *reinterpret_cast<threadgroup half4*>(&V[2][t_idx][ch]) = half4(b[2] - b[1]);
            *reinterpret_cast<threadgroup half4*>(&V[3][t_idx][ch]) = half4(b[1] - b[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float su0 = (u <= 2) ? 1.0f : 0.0f;
        float su1 = (u == 1) ? 1.0f : ((u == 2 || u == 3) ? -1.0f : 0.0f);
        for (int v = 0; v < 4; ++v) {
            float sv0 = (v <= 2) ? 1.0f : 0.0f;
            float sv1 = (v == 1) ? 1.0f : ((v == 2 || v == 3) ? -1.0f : 0.0f);
            float c00 = su0 * sv0, c01 = su0 * sv1, c10 = su1 * sv0, c11 = su1 * sv1;

            auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                &V[v][0][0], dextents<int32_t, 2>(MPP_PROJ_CIN, MPP_FW_T_PROJ));
            device half* u_ptr = U_base + (u * 4 + v) * SLICE_ELEMS;
            auto tUv = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                u_ptr, dextents<int32_t, 2>(MPP_PROJ_CIN, MPP_PROJ_COUT));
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
        if (u < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reuse V_raw (5,120 B) for staging 8 * 32 floats (1,024 B).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tStage = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        stage_raw, dextents<int32_t, 2>(MPP_PROJ_COUT, MPP_FW_T_PROJ));
    int res_base = op.offsets.y >= 0 ? (op.offsets.y + image * hw * MPP_PROJ_COUT) : -1;
    int out_base = op.output_offset + image * hw * MPP_PROJ_COUT;
    constexpr int OUT_ELEMS = MPP_FW_T_PROJ * MPP_PROJ_COUT; // 256

    for (int corner = 0; corner < 4; ++corner) {
        int dy = corner >> 1;
        int dx = corner & 1;
        if (corner == 0) o00.store(tStage);
        else if (corner == 1) o01.store(tStage);
        else if (corner == 2) o10.store(tStage);
        else o11.store(tStage);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < OUT_ELEMS; idx += THREADS) {
            int t = idx / MPP_PROJ_COUT;
            int col = idx - t * MPP_PROJ_COUT;
            int py = origin_y + (t / MPP_FW_TX) * 2 + dy;
            int px = origin_x + (t % MPP_FW_TX) * 2 + dx;
            if (py < op.h && px < op.w) {
                float v = stage_raw[idx];
                if (op.weights.y >= 0) {
                    v += FloatBias ? load_bias_f32(packed, op.weights.y, col)
                                   : load_bias_f16(packed, op.weights.y, col);
                }
                int rel = (py * op.w + px) * MPP_PROJ_COUT + col;
                if (res_base >= 0) {
                    v = round_binary16(v) + float(data[res_base + rel]);
                }
                data[out_base + rel] = half(v);
            }
        }
        if (corner < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void figsr_mpp_winograd_expand_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_FW_IN_H_EXP * MPP_FW_IN_W * MPP_EXP_CIN];
    threadgroup half V[4 * MPP_FW_T_EXP * MPP_EXP_CIN];
    figsr_mpp_winograd_expand_impl<false>(data, packed, op, tg, tid, patch, V);
}

kernel void figsr_mpp_winograd_expand_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_FW_IN_H_EXP * MPP_FW_IN_W * MPP_EXP_CIN];
    threadgroup half V[4 * MPP_FW_T_EXP * MPP_EXP_CIN];
    figsr_mpp_winograd_expand_impl<true>(data, packed, op, tg, tid, patch, V);
}

kernel void figsr_mpp_winograd_project_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_FW_IN_H_PROJ * MPP_FW_IN_W * MPP_PROJ_CIN];
    threadgroup half V[4 * MPP_FW_T_PROJ * MPP_PROJ_CIN];
    figsr_mpp_winograd_project_impl<false>(data, packed, op, tg, tid, patch, V);
}

kernel void figsr_mpp_winograd_project_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_FW_IN_H_PROJ * MPP_FW_IN_W * MPP_PROJ_CIN];
    threadgroup half V[4 * MPP_FW_T_PROJ * MPP_PROJ_CIN];
    figsr_mpp_winograd_project_impl<true>(data, packed, op, tg, tid, patch, V);
}
