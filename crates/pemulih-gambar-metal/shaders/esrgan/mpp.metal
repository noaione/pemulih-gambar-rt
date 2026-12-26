#include "../mpp/common.h"

// ESRGAN Metal 4 MPP TensorOps Winograd F(2x2, 3x3) kernels for RRDBNet (nf=64, gc=32).
// Opt-in via `metal:tensor_ops=1`, targeting Apple10 / M5 Neural Accelerators.
// Reuses the exact same U[16, Cout, Cin] FP16 weight layout as shaders/esrgan/winograd.metal.
// Block geometry: 4x4 2x2 output tiles (M=16 tiles, 8x8 px), 4 simdgroups (128 threads).
// KT = 32: patch[10x10x32] (6,400 B) + V[4x16x32] (4,096 B) = 10,496 B (< 16 KB).
// Zero-copy dense growth planes: k0 < 64 reads x[64] from offsets.x; k0 >= 64 reads 32-ch
// planes directly from offsets.y.
// Epilogue mode (op.scratch):
//   0: plain linear
//   1: LeakyReLU(0.2)
//   2: v * 0.2 + data[offsets.z]                         (RDB residual)
//   3: (v * 0.2 + data[offsets.z]) * 0.2 + data[offsets.w] (RRDB residual)
//   4: v + data[offsets.z]                               (conv_body shortcut)

constexpr constant int MPP_EW_TX = 4;
constexpr constant int MPP_EW_TY = 4;
constexpr constant int MPP_EW_T = 16;
constexpr constant int MPP_EW_IN = 10;
constexpr constant int MPP_EW_KT = 32;

inline float4 mpp_ew_bt_col(float4 d0, float4 d1, float4 d2, float4 d3, int u) {
    if (u == 0) return d0 - d2;
    if (u == 1) return d1 + d2;
    if (u == 2) return d2 - d1;
    return d1 - d3;
}

template <bool FloatBias, int COUT>
static void esrgan_mpp_winograd_impl(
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
    int bx = (tiles_x + MPP_EW_TX - 1) / MPP_EW_TX;
    int by = (tiles_y + MPP_EW_TY - 1) / MPP_EW_TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int origin_x = tile_bx * (2 * MPP_EW_TX);
    int origin_y = tile_by * (2 * MPP_EW_TY);
    int hw = op.h * op.w;
    int cin = op.channels.x;
    int slice_elems = COUT * cin;
    int x_base = op.offsets.x + image * hw * 64;
    int growth_plane_stride = op.batch * hw * 32;

    threadgroup half (*patch)[MPP_EW_IN][MPP_EW_KT] =
        reinterpret_cast<threadgroup half (*)[MPP_EW_IN][MPP_EW_KT]>(patch_raw);
    threadgroup half (*V)[MPP_EW_T][MPP_EW_KT] =
        reinterpret_cast<threadgroup half (*)[MPP_EW_T][MPP_EW_KT]>(V_raw);

    device half* U_base =
        reinterpret_cast<device half*>(const_cast<device uint*>(packed + (op.weights.x >> 2)));

    constexpr auto desc = matmul2d_descriptor(
        MPP_EW_T, COUT, MPP_EW_KT,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> mm_op;

    auto tV0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        &V[0][0][0], dextents<int32_t, 2>(MPP_EW_KT, MPP_EW_T));
    auto tU0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        U_base, dextents<int32_t, 2>(MPP_EW_KT, COUT));
    auto o00 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto o01 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto o10 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto o11 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o00.get_capacity(); ++i) {
        o00[i] = 0.0f; o01[i] = 0.0f; o10[i] = 0.0f; o11[i] = 0.0f;
    }

    // 16 tiles * 8 half4 groups = 128 transform items (1 per thread).
    constexpr int TOTAL_H4 = MPP_EW_IN * MPP_EW_IN * (MPP_EW_KT / 4); // 800 half4s
    int t_idx = int(tid) >> 3;
    int tch = (int(tid) & 7) * 4;
    int ty_l = (t_idx / MPP_EW_TX) * 2;
    int tx_l = (t_idx % MPP_EW_TX) * 2;

    for (int k0 = 0; k0 < cin; k0 += MPP_EW_KT) {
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
        for (int i = int(tid); i < TOTAL_H4; i += THREADS) {
            int c4 = i & 7;
            int px_idx = i >> 3;
            int lx = px_idx % MPP_EW_IN;
            int ly = px_idx / MPP_EW_IN;
            int y = origin_y + ly - 1;
            int x = origin_x + lx - 1;
            half4 val = half4(0.0h);
            if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
                int addr = src_base + (y * op.w + x) * src_stride + src_ch + c4 * 4;
                device const half2* p = reinterpret_cast<device const half2*>(data + addr);
                val = half4(p[0], p[1]);
            }
            *reinterpret_cast<threadgroup half4*>(&patch[ly][lx][c4 * 4]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int u = 0; u < 4; ++u) {
            float4 b[4];
            for (int ix = 0; ix < 4; ++ix) {
                float4 r = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + ix][tch]));
                float4 s = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + ix][tch]));
                float4 q = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + ix][tch]));
                float4 p = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + ix][tch]));
                b[ix] = mpp_ew_bt_col(r, s, q, p, u);
            }
            *reinterpret_cast<threadgroup half4*>(&V[0][t_idx][tch]) = half4(b[0] - b[2]);
            *reinterpret_cast<threadgroup half4*>(&V[1][t_idx][tch]) = half4(b[1] + b[2]);
            *reinterpret_cast<threadgroup half4*>(&V[2][t_idx][tch]) = half4(b[2] - b[1]);
            *reinterpret_cast<threadgroup half4*>(&V[3][t_idx][tch]) = half4(b[1] - b[3]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float su0 = (u <= 2) ? 1.0f : 0.0f;
            float su1 = (u == 1) ? 1.0f : ((u == 2 || u == 3) ? -1.0f : 0.0f);
            #pragma clang loop unroll(full)
            for (int v = 0; v < 4; ++v) {
                float sv0 = (v <= 2) ? 1.0f : 0.0f;
                float sv1 = (v == 1) ? 1.0f : ((v == 2 || v == 3) ? -1.0f : 0.0f);
                float c00 = su0 * sv0, c01 = su0 * sv1, c10 = su1 * sv0, c11 = su1 * sv1;

                auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                    &V[v][0][0], dextents<int32_t, 2>(MPP_EW_KT, MPP_EW_T));
                device half* u_ptr = U_base + (u * 4 + v) * slice_elems + k0;
                auto tUv = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    u_ptr, dextents<int32_t, 2>(cin, COUT));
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
            if (!(k0 + MPP_EW_KT >= cin && u == 3)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Stage outputs reusing V_raw (4,096 B) and patch_raw (6,400 B):
    // - COUT=32: OUT_ELEMS=512 (2,048 B/corner) -> all 4 corners in 1 barrier!
    // - COUT=64: OUT_ELEMS=1024 (4,096 B/corner) -> 2 corners at a time (2 barriers)!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr int OUT_ELEMS = MPP_EW_T * COUT;
    int out_base = op.output_offset + op.channel_offset * growth_plane_stride + image * hw * COUT;
    int sc_base = op.offsets.z >= 0 ? (op.offsets.z + image * hw * COUT) : -1;
    int outer_base = op.offsets.w >= 0 ? (op.offsets.w + image * hw * COUT) : -1;
    int mode = op.scratch;

    auto write_corner = [&](threadgroup float* st, int corner) {
        int dy = corner >> 1;
        int dx = corner & 1;
        for (int idx = int(tid); idx < OUT_ELEMS; idx += THREADS) {
            int t = idx / COUT;
            int col = idx - t * COUT;
            int py = origin_y + (t / MPP_EW_TX) * 2 + dy;
            int px = origin_x + (t % MPP_EW_TX) * 2 + dx;
            if (py < op.h && px < op.w) {
                float v = st[idx];
                if (op.weights.y >= 0) {
                    v += FloatBias ? load_bias_f32(packed, op.weights.y, col)
                                   : load_bias_f16(packed, op.weights.y, col);
                }
                int rel = (py * op.w + px) * COUT + col;
                if (mode == 1) { // LeakyReLU(0.2)
                    v = v < 0.0f ? 0.2f * v : v;
                } else if (mode == 2 || mode == 3) { // RDB / RRDB residual
                    v = fma(v, 0.2f, float(data[sc_base + rel]));
                    if (mode == 3) {
                        v = fma(v, 0.2f, float(data[outer_base + rel]));
                    }
                } else if (mode == 4) { // conv_body shortcut
                    v += float(data[sc_base + rel]);
                }
                data[out_base + rel] = half(v);
            }
        }
    };

    if constexpr (COUT == 32) {
        threadgroup float* s0 = reinterpret_cast<threadgroup float*>(V_raw);
        threadgroup float* s1 = s0 + OUT_ELEMS;
        threadgroup float* s2 = reinterpret_cast<threadgroup float*>(patch_raw);
        threadgroup float* s3 = s2 + OUT_ELEMS;
        o00.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s0, dextents<int32_t, 2>(COUT, MPP_EW_T)));
        o01.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s1, dextents<int32_t, 2>(COUT, MPP_EW_T)));
        o10.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s2, dextents<int32_t, 2>(COUT, MPP_EW_T)));
        o11.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s3, dextents<int32_t, 2>(COUT, MPP_EW_T)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        write_corner(s0, 0);
        write_corner(s1, 1);
        write_corner(s2, 2);
        write_corner(s3, 3);
    } else {
        threadgroup float* s0 = reinterpret_cast<threadgroup float*>(V_raw);
        threadgroup float* s1 = reinterpret_cast<threadgroup float*>(patch_raw);
        o00.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s0, dextents<int32_t, 2>(COUT, MPP_EW_T)));
        o01.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s1, dextents<int32_t, 2>(COUT, MPP_EW_T)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        write_corner(s0, 0);
        write_corner(s1, 1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o10.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s0, dextents<int32_t, 2>(COUT, MPP_EW_T)));
        o11.store(tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(s1, dextents<int32_t, 2>(COUT, MPP_EW_T)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        write_corner(s0, 2);
        write_corner(s1, 3);
    }
}

kernel void esrgan_mpp_winograd_32_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_EW_IN * MPP_EW_IN * MPP_EW_KT];
    threadgroup half V[4 * MPP_EW_T * MPP_EW_KT];
    esrgan_mpp_winograd_impl<false, 32>(data, packed, op, tg, tid, patch, V);
}

kernel void esrgan_mpp_winograd_32_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_EW_IN * MPP_EW_IN * MPP_EW_KT];
    threadgroup half V[4 * MPP_EW_T * MPP_EW_KT];
    esrgan_mpp_winograd_impl<true, 32>(data, packed, op, tg, tid, patch, V);
}

kernel void esrgan_mpp_winograd_64_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_EW_IN * MPP_EW_IN * MPP_EW_KT];
    threadgroup half V[4 * MPP_EW_T * MPP_EW_KT];
    esrgan_mpp_winograd_impl<false, 64>(data, packed, op, tg, tid, patch, V);
}

kernel void esrgan_mpp_winograd_64_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_EW_IN * MPP_EW_IN * MPP_EW_KT];
    threadgroup half V[4 * MPP_EW_T * MPP_EW_KT];
    esrgan_mpp_winograd_impl<true, 64>(data, packed, op, tg, tid, patch, V);
}
