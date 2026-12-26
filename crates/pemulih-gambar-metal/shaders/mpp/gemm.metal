#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Exact same layout as Push in ../common/math.h (128 bytes).
struct Push {
    int4 offsets;
    int4 channels;
    int4 weights;
    int output_offset;
    int output_channels;
    int h;
    int w;
    int batch;
    int kind;
    int input_h;
    int input_w;
    int kernel_size;
    int channel_offset;
    int mixed;
    int scratch;
    int4 more[2];
};

inline float round_binary16(float value) {
    uint bits = as_type<uint>(value);
    uint sign_bit = bits & 0x80000000u;
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) return value;
    if (magnitude < 0x38800000u) {
        float subnormal = rint(as_type<float>(magnitude) * 16777216.0f) * (1.0f / 16777216.0f);
        return as_type<float>(sign_bit | as_type<uint>(subnormal));
    }
    magnitude = (magnitude + 0xfffu + ((magnitude >> 13) & 1u)) & 0xffffe000u;
    return as_type<float>(sign_bit | (magnitude >= 0x47800000u ? 0x7f800000u : magnitude));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + fast::exp(-x));
}

inline float load_bias_f32(device const uint* packed, int byte_offset, int col) {
    return as_type<float>(packed[(byte_offset >> 2) + col]);
}

inline float load_bias_f16(device const uint* packed, int byte_offset, int col) {
    uint word = packed[(byte_offset >> 2) + (col >> 1)];
    half2 h = as_type<half2>(word);
    return float((col & 1) == 0 ? h.x : h.y);
}

// Optimized Metal 4 MPP TensorOps 1x1 GEMM (A[M, K] * B[N, K]^T + bias [+ silu]).
// Designed for Apple10 / M5 Neural Accelerators (macOS 26.0+):
// - Uses mode::multiply so no zero-init loop is needed on cT.
// - Dispatches only aligned tiles (M % BM == 0, N % BN == 0), removing bounds checks in epilogue.
// - Fuses bias and optional SiLU in cooperative_tensor registers before storing half output.
template <bool FloatBias, int BM, int BN, int NSG>
static void mpp_gemm_impl(
    device half* data,
    device const uint* packed,
    constant Push& op,
    uint group
) {
    int M = op.batch * op.h * op.w;
    int N = op.output_channels;
    int K = op.channels.x;
    int out_blocks = N / BN;
    int base_m = (int(group) / out_blocks) * BM;
    int base_n = (int(group) % out_blocks) * BN;

    device half* A_ptr = data + op.offsets.x;
    device half* B_ptr = reinterpret_cast<device half*>(const_cast<device uint*>(packed + (op.weights.x >> 2)));
    device half* C_ptr = data + op.output_offset;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(K, N));
    auto tC = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));

    auto mA = tA.slice(0, base_m);
    auto mB = tB.slice(0, base_n);
    auto mC = tC.slice(base_n, base_m);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<NSG>> mm_op;

    auto cT = mm_op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    mm_op.run(mA, mB, cT);

    bool apply_silu = op.scratch != 0;
    bool has_bias = op.weights.y >= 0;

    auto oT = mm_op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            float v = cT[i];
            if (has_bias) {
                auto idx = cT.get_multidimensional_index(i);
                int col = base_n + int(idx[0]);
                v += FloatBias ? load_bias_f32(packed, op.weights.y, col)
                               : load_bias_f16(packed, op.weights.y, col);
            }
            if (apply_silu) {
                v = round_binary16(v);
                v *= sigmoid_f(v);
            }
            oT[i] = half(v);
        }
    }

    oT.store(mC);
}

// Fused Concat + 1x1 GEMM using Metal 4 MPP TensorOps.
// First input slice uses mode::multiply; subsequent slices accumulate in registers via
// mode::multiply_accumulate, eliminating the intermediate Concat copy on M5 NAX.
template <bool FloatBias, int BM, int BN, int NSG>
static void mpp_gemm_concat_impl(
    device half* data,
    device const uint* packed,
    constant Push& op,
    uint group
) {
    int M = op.batch * op.h * op.w;
    int N = op.output_channels;
    int total_K = op.channels.x + op.channels.y + op.channels.z + op.channels.w;
    int out_blocks = N / BN;
    int base_m = (int(group) / out_blocks) * BM;
    int base_n = (int(group) % out_blocks) * BN;

    device half* B_base = reinterpret_cast<device half*>(const_cast<device uint*>(packed + (op.weights.x >> 2)));
    device half* C_ptr = data + op.output_offset;

    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B_base, dextents<int32_t, 2>(total_K, N));
    auto tC = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));
    auto mC = tC.slice(base_n, base_m);

    constexpr auto desc_acc = matmul2d_descriptor(
        BM, BN, 32,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_acc, execution_simdgroups<NSG>> mm_acc;

    auto dummy_a = tensor<device half, dextents<int32_t, 2>, tensor_inline>(data, dextents<int32_t, 2>(op.channels.x, M));
    auto cT = mm_acc.template get_destination_cooperative_tensor<decltype(dummy_a), decltype(tB), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    int k_base = 0;
    for (int s = 0; s < 4; ++s) {
        int off = op.offsets[s];
        int cin_s = op.channels[s];
        if (off < 0 || cin_s <= 0) break;
        auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(data + off, dextents<int32_t, 2>(cin_s, M));
        for (int k = 0; k < cin_s; k += 32) {
            auto mA = tA.slice(k, base_m);
            auto mB = tB.slice(k_base + k, base_n);
            mm_acc.run(mA, mB, cT);
        }
        k_base += cin_s;
    }

    bool apply_silu = op.scratch != 0;
    bool has_bias = op.weights.y >= 0;

    auto oT = mm_acc.template get_destination_cooperative_tensor<decltype(dummy_a), decltype(tB), half>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            float v = cT[i];
            if (has_bias) {
                auto idx = cT.get_multidimensional_index(i);
                int col = base_n + int(idx[0]);
                v += FloatBias ? load_bias_f32(packed, op.weights.y, col)
                               : load_bias_f16(packed, op.weights.y, col);
            }
            if (apply_silu) {
                v = round_binary16(v);
                v *= sigmoid_f(v);
            }
            oT[i] = half(v);
        }
    }

    oT.store(mC);
}

kernel void gaterv3_mpp_gemm_128x128_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_impl<false, 128, 128, 8>(data, packed, op, tg.x);
}

kernel void gaterv3_mpp_gemm_128x128_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_impl<true, 128, 128, 8>(data, packed, op, tg.x);
}

kernel void gaterv3_mpp_gemm_64x128_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_impl<false, 64, 128, 4>(data, packed, op, tg.x);
}

kernel void gaterv3_mpp_gemm_64x128_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_impl<true, 64, 128, 4>(data, packed, op, tg.x);
}

kernel void gaterv3_mpp_gemm_64x64_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_impl<false, 64, 64, 4>(data, packed, op, tg.x);
}

kernel void gaterv3_mpp_gemm_64x64_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_impl<true, 64, 64, 4>(data, packed, op, tg.x);
}

kernel void gaterv3_mpp_gemm_64x32_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_impl<false, 64, 32, 4>(data, packed, op, tg.x);
}

kernel void gaterv3_mpp_gemm_64x32_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_impl<true, 64, 32, 4>(data, packed, op, tg.x);
}

kernel void gaterv3_mpp_gemm_concat_64x128_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_concat_impl<false, 64, 128, 4>(data, packed, op, tg.x);
}

kernel void gaterv3_mpp_gemm_concat_64x128_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_concat_impl<true, 64, 128, 4>(data, packed, op, tg.x);
}

kernel void gaterv3_mpp_gemm_concat_64x64_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_concat_impl<false, 64, 64, 4>(data, packed, op, tg.x);
}

kernel void gaterv3_mpp_gemm_concat_64x64_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_concat_impl<true, 64, 64, 4>(data, packed, op, tg.x);
}

kernel void gaterv3_mpp_gemm_concat_64x32_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_concat_impl<false, 64, 32, 4>(data, packed, op, tg.x);
}

kernel void gaterv3_mpp_gemm_concat_64x32_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    mpp_gemm_concat_impl<true, 64, 32, 4>(data, packed, op, tg.x);
}

// ---------------------------------------------------------------------------
// SMoSR Metal 4 MPP TensorOps Winograd F(2x2, 3x3) for 48->48 and 48->96+TanhGate.
// Opt-in via `metal:tensor_ops=1`, targeting Apple10 / M5 Neural Accelerators.
// Uses the exact same U[16, Cout, 48] weight layout as shaders/common/winograd_48.metal.
// Block geometry: 4x4 2x2 output tiles (M=16 tiles, 8x8 px), 4 simdgroups (128 threads).
// ---------------------------------------------------------------------------

constexpr constant int MPP_W48_TX = 4;
constexpr constant int MPP_W48_TY = 4;
constexpr constant int MPP_W48_T = 16;
constexpr constant int MPP_W48_IN = 10;
constexpr constant int MPP_W48_C = 48;

inline float4 mpp_wino_bt_col(float4 d0, float4 d1, float4 d2, float4 d3, int u) {
    if (u == 0) return d0 - d2;
    if (u == 1) return d1 + d2;
    if (u == 2) return d2 - d1;
    return d1 - d3;
}

template <bool FloatBias, bool FuseTanh>
static void smosr_mpp_winograd48_impl(
    device half* data,
    device const uint* packed,
    constant Push& op,
    uint3 tg,
    uint tid,
    threadgroup half* patch_raw,
    threadgroup half* V_raw,
    threadgroup float* stage_raw
) {
    constexpr int THREADS = 128; // 4 simdgroups
    int tiles_x = (op.w + 1) / 2;
    int tiles_y = (op.h + 1) / 2;
    int bx = (tiles_x + MPP_W48_TX - 1) / MPP_W48_TX;
    int by = (tiles_y + MPP_W48_TY - 1) / MPP_W48_TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int origin_x = tile_bx * (2 * MPP_W48_TX);
    int origin_y = tile_by * (2 * MPP_W48_TY);
    int in_base = op.offsets.x + image * op.h * op.w * MPP_W48_C;
    int row_stride = op.w * MPP_W48_C;

    threadgroup half (*patch)[MPP_W48_IN][MPP_W48_C] =
        reinterpret_cast<threadgroup half (*)[MPP_W48_IN][MPP_W48_C]>(patch_raw);
    threadgroup half (*V)[MPP_W48_T][MPP_W48_C] =
        reinterpret_cast<threadgroup half (*)[MPP_W48_T][MPP_W48_C]>(V_raw);
    // stage_raw holds [4 corners, 16 tiles, 48 channels] floats = 12,288 B?
    // Too large with patch+V; instead stage one corner at a time: [16, 48] = 3,072 B.
    threadgroup float (*stage)[MPP_W48_C] =
        reinterpret_cast<threadgroup float (*)[MPP_W48_C]>(stage_raw);

    constexpr int TOTAL_H4 = MPP_W48_IN * MPP_W48_IN * (MPP_W48_C / 4);
    for (int i = int(tid); i < TOTAL_H4; i += THREADS) {
        int c4 = i % (MPP_W48_C / 4);
        int px_idx = i / (MPP_W48_C / 4);
        int lx = px_idx % MPP_W48_IN;
        int ly = px_idx / MPP_W48_IN;
        int y = origin_y + ly - 1;
        int x = origin_x + lx - 1;
        half4 val = half4(0.0h);
        if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
            int addr = in_base + y * row_stride + x * MPP_W48_C + c4 * 4;
            device const half2* p = reinterpret_cast<device const half2*>(data + addr);
            val = half4(p[0], p[1]);
        }
        *reinterpret_cast<threadgroup half4*>(&patch[ly][lx][c4 * 4]) = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int COUT = FuseTanh ? 96 : 48;
    constexpr int SLICE_ELEMS = COUT * MPP_W48_C;
    device half* U_base = reinterpret_cast<device half*>(const_cast<device uint*>(packed + (op.weights.x >> 2)));

    constexpr auto desc = matmul2d_descriptor(
        MPP_W48_T, MPP_W48_C, MPP_W48_C,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> mm_op;

    auto tV0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&V[0][0][0], dextents<int32_t, 2>(MPP_W48_C, MPP_W48_T));
    auto tU0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(U_base, dextents<int32_t, 2>(MPP_W48_C, MPP_W48_C));
    auto o00 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto o01 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto o10 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto o11 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto g00 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto g01 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto g10 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();
    auto g11 = mm_op.template get_destination_cooperative_tensor<decltype(tV0), decltype(tU0), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o00.get_capacity(); ++i) {
        o00[i] = 0.0f; o01[i] = 0.0f; o10[i] = 0.0f; o11[i] = 0.0f;
        if constexpr (FuseTanh) {
            g00[i] = 0.0f; g01[i] = 0.0f; g10[i] = 0.0f; g11[i] = 0.0f;
        }
    }

    // 192 transform slots (16 tiles * 12 half4 groups) covered by 128 threads.
    constexpr int T_ITEMS = MPP_W48_T * (MPP_W48_C / 4);
    for (int u = 0; u < 4; ++u) {
        for (int item = int(tid); item < T_ITEMS; item += THREADS) {
            int t_idx = item / 12;
            int ch = (item % 12) * 4;
            int ty_l = (t_idx / MPP_W48_TX) * 2;
            int tx_l = (t_idx % MPP_W48_TX) * 2;
            float4 b[4];
            for (int ix = 0; ix < 4; ++ix) {
                float4 r = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 0][tx_l + ix][ch]));
                float4 s = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 1][tx_l + ix][ch]));
                float4 q = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 2][tx_l + ix][ch]));
                float4 p = float4(*reinterpret_cast<threadgroup half4*>(&patch[ty_l + 3][tx_l + ix][ch]));
                b[ix] = mpp_wino_bt_col(r, s, q, p, u);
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

            auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&V[v][0][0], dextents<int32_t, 2>(MPP_W48_C, MPP_W48_T));
            device half* u_ptr = U_base + (u * 4 + v) * SLICE_ELEMS;
            auto tUv = tensor<device half, dextents<int32_t, 2>, tensor_inline>(u_ptr, dextents<int32_t, 2>(MPP_W48_C, MPP_W48_C));
            auto mT = mm_op.template get_destination_cooperative_tensor<decltype(tV), decltype(tUv), float>();
            mm_op.run(tV, tUv, mT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < mT.get_capacity(); ++i) {
                if (mT.is_valid_element(i)) {
                    float m = mT[i];
                    o00[i] += c00 * m; o01[i] += c01 * m; o10[i] += c10 * m; o11[i] += c11 * m;
                }
            }
            if constexpr (FuseTanh) {
                auto tUg = tensor<device half, dextents<int32_t, 2>, tensor_inline>(u_ptr + 48 * MPP_W48_C, dextents<int32_t, 2>(MPP_W48_C, MPP_W48_C));
                auto mgT = mm_op.template get_destination_cooperative_tensor<decltype(tV), decltype(tUg), float>();
                mm_op.run(tV, tUg, mgT);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < mgT.get_capacity(); ++i) {
                    if (mgT.is_valid_element(i)) {
                        float m = mgT[i];
                        g00[i] += c00 * m; g01[i] += c01 * m; g10[i] += c10 * m; g11[i] += c11 * m;
                    }
                }
            }
        }
        if (u < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Apply bias + SiLU/TanhGate and store via stage_raw (reuses V_raw after barrier).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tStage = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&stage[0][0], dextents<int32_t, 2>(MPP_W48_C, MPP_W48_T));
    threadgroup float* gate_stage = reinterpret_cast<threadgroup float*>(patch_raw);
    auto tGate = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(gate_stage, dextents<int32_t, 2>(MPP_W48_C, MPP_W48_T));

    bool apply_silu = !FuseTanh && (op.scratch != 0);
    int skip_base = op.offsets.y + image * op.h * op.w * MPP_W48_C;
    int mid_base = op.offsets.z >= 0 ? (op.offsets.z + image * op.h * op.w * MPP_W48_C) : -1;
    int out_base = op.output_offset + image * op.h * op.w * MPP_W48_C;
    constexpr int OUT_ELEMS = MPP_W48_T * MPP_W48_C;

    for (int corner = 0; corner < 4; ++corner) {
        int dy = corner >> 1;
        int dx = corner & 1;
        if (corner == 0) o00.store(tStage);
        else if (corner == 1) o01.store(tStage);
        else if (corner == 2) o10.store(tStage);
        else o11.store(tStage);
        if constexpr (FuseTanh) {
            if (corner == 0) g00.store(tGate);
            else if (corner == 1) g01.store(tGate);
            else if (corner == 2) g10.store(tGate);
            else g11.store(tGate);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < OUT_ELEMS; idx += THREADS) {
            int t = idx / MPP_W48_C;
            int col = idx - t * MPP_W48_C;
            int py = origin_y + (t / MPP_W48_TX) * 2 + dy;
            int px = origin_x + (t % MPP_W48_TX) * 2 + dx;
            if (py < op.h && px < op.w) {
                float v = stage_raw[idx];
                if (op.weights.y >= 0) {
                    v += FloatBias ? load_bias_f32(packed, op.weights.y, col)
                                   : load_bias_f16(packed, op.weights.y, col);
                }
                int rel = (py * op.w + px) * MPP_W48_C + col;
                if constexpr (FuseTanh) {
                    float gg = gate_stage[idx];
                    if (op.weights.y >= 0) {
                        gg += FloatBias ? load_bias_f32(packed, op.weights.y, 48 + col)
                                        : load_bias_f16(packed, op.weights.y, 48 + col);
                    }
                    v = (v + float(data[skip_base + rel])) * tanh(gg);
                    if (mid_base >= 0) v += float(data[mid_base + rel]);
                } else if (apply_silu) {
                    v = round_binary16(v);
                    v *= sigmoid_f(v);
                }
                data[out_base + rel] = half(v);
            }
        }
        if (corner < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void smosr_mpp_winograd48_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_W48_IN * MPP_W48_IN * MPP_W48_C];
    threadgroup half V[4 * MPP_W48_T * MPP_W48_C];
    smosr_mpp_winograd48_impl<false, false>(data, packed, op, tg, tid, patch, V, reinterpret_cast<threadgroup float*>(V));
}

kernel void smosr_mpp_winograd48_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_W48_IN * MPP_W48_IN * MPP_W48_C];
    threadgroup half V[4 * MPP_W48_T * MPP_W48_C];
    smosr_mpp_winograd48_impl<true, false>(data, packed, op, tg, tid, patch, V, reinterpret_cast<threadgroup float*>(V));
}

kernel void smosr_mpp_winograd48_96_tanh_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_W48_IN * MPP_W48_IN * MPP_W48_C];
    threadgroup half V[4 * MPP_W48_T * MPP_W48_C];
    smosr_mpp_winograd48_impl<false, true>(data, packed, op, tg, tid, patch, V, reinterpret_cast<threadgroup float*>(V));
}

kernel void smosr_mpp_winograd48_96_tanh_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[MPP_W48_IN * MPP_W48_IN * MPP_W48_C];
    threadgroup half V[4 * MPP_W48_T * MPP_W48_C];
    smosr_mpp_winograd48_impl<true, true>(data, packed, op, tg, tid, patch, V, reinterpret_cast<threadgroup float*>(V));
}
