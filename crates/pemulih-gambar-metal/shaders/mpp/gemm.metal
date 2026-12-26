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
