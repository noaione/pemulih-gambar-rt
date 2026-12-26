#include "math.h"

// SIMD-group matrix convolution kernels for Apple Silicon (M1-M4+).
// Uses hardware 8x8x8 simdgroup_multiply_accumulate with half inputs/weights
// and FP32 accumulation (simdgroup_float8x8).
//
// Tile shape: BM = 64 pixels, BN = 64 output channels, BK = 32 input channels.
// Threadgroup: 128 threads (4 simdgroups arranged 2x2), each simdgroup computes
// a 32x32 output tile (4x4 fragments of 8x8).
// Weight layout is OHWI ([Cout, ky, kx, Cin]), so loading B with transpose=true
// computes A * B^T with zero repacking.

constexpr constant int SG_BM = 64;
constexpr constant int SG_BN = 64;
constexpr constant int SG_BK = 32;
constexpr constant int SG_STRIDE = 40; // SG_BK + 8 halfs to avoid bank conflicts (16B aligned).

template <bool Is1x1, bool FloatBias, int BM, int BN, int NSG>
static void conv_sg_impl(
    device half* data,
    device const uint* packed,
    constant Push& op,
    uint group,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup half* As_raw,
    threadgroup half* Bs_raw,
    threadgroup float* sg_out_raw
) {
    constexpr int THREADS = NSG * 32;
    constexpr int ROW_STEP = THREADS / 8; // 16 for 4 SG, 32 for 8 SG
    constexpr int A_ITERS = BM / ROW_STEP;
    constexpr int B_ITERS = BN / ROW_STEP;
    constexpr int SG_COLS = BN / 32;
    threadgroup half (*As)[SG_STRIDE] = reinterpret_cast<threadgroup half (*)[SG_STRIDE]>(As_raw);
    threadgroup half (*Bs)[SG_STRIDE] = reinterpret_cast<threadgroup half (*)[SG_STRIDE]>(Bs_raw);
    threadgroup float (*sg_out)[64] = reinterpret_cast<threadgroup float (*)[64]>(sg_out_raw);

    int out_blocks = (op.output_channels + BN - 1) / BN;
    int base_m = (int(group) / out_blocks) * BM;
    int base_n = (int(group) % out_blocks) * BN;
    int total_m = op.batch * op.h * op.w;
    if (base_m >= total_m) return;

    int cin = op.channels.x - op.channel_offset;
    int cout = op.output_channels;
    int taps = Is1x1 ? 1 : 9;
    int hw = op.h * op.w;
    int w_stride_n = taps * cin;
    bool apply_silu = op.scratch != 0;

    int sg_m = int(sg_id / SG_COLS) * 32;
    int sg_n = int(sg_id % SG_COLS) * 32;

    simdgroup_float8x8 acc[4][4];
    for (int mi = 0; mi < 4; ++mi) {
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    int load_row = int(tid) / 8;
    int load_col4 = int(tid % 8) * 4;

    int my_p[A_ITERS];
    int my_y[A_ITERS];
    int my_x[A_ITERS];
    int my_img_base[A_ITERS];
    for (int i = 0; i < A_ITERS; ++i) {
        int r = load_row + i * ROW_STEP;
        int p = base_m + r;
        my_p[i] = p;
        if constexpr (!Is1x1) {
            int rem = p % hw;
            my_y[i] = rem / op.w;
            my_x[i] = rem % op.w;
            my_img_base[i] = (p / hw) * hw;
        }
    }

    device const half2* w_half2 = reinterpret_cast<device const half2*>(packed + (op.weights.x >> 2));
    int in_base_elem = op.offsets.x + op.channel_offset;
    int w_row_base = (base_n + load_row) * w_stride_n;

    for (int tap = 0; tap < taps; ++tap) {
        int dy = Is1x1 ? 0 : (tap / 3 - 1);
        int dx = Is1x1 ? 0 : (tap % 3 - 1);
        int tap_k_off = Is1x1 ? 0 : (tap * cin);

        for (int k = 0; k < cin; k += SG_BK) {
            bool k_ok = (k + load_col4) < cin;

            for (int i = 0; i < A_ITERS; ++i) {
                int r = load_row + i * ROW_STEP;
                int p = my_p[i];
                half4 v = half4(0.0h);
                if (k_ok && p < total_m) {
                    if constexpr (Is1x1) {
                        int idx = in_base_elem + p * op.channels.x + k + load_col4;
                        device const half2* ptr = reinterpret_cast<device const half2*>(data + idx);
                        v = half4(ptr[0], ptr[1]);
                    } else {
                        int y = my_y[i] + dy;
                        int x = my_x[i] + dx;
                        if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
                            int src_p = my_img_base[i] + y * op.w + x;
                            int idx = in_base_elem + src_p * op.channels.x + k + load_col4;
                            device const half2* ptr = reinterpret_cast<device const half2*>(data + idx);
                            v = half4(ptr[0], ptr[1]);
                        }
                    }
                }
                *reinterpret_cast<threadgroup half4*>(&As[r][load_col4]) = v;
            }

            for (int i = 0; i < B_ITERS; ++i) {
                int r = load_row + i * ROW_STEP;
                int n = base_n + r;
                half4 w = half4(0.0h);
                if (k_ok && n < cout) {
                    int widx = (w_row_base + i * ROW_STEP * w_stride_n + tap_k_off + k + load_col4) >> 1;
                    w = half4(w_half2[widx], w_half2[widx + 1]);
                }
                *reinterpret_cast<threadgroup half4*>(&Bs[r][load_col4]) = w;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            int k_end = min(SG_BK, cin - k);
            for (int kk = 0; kk < k_end; kk += 8) {
                simdgroup_half8x8 a[4];
                simdgroup_half8x8 b[4];
                for (int mi = 0; mi < 4; ++mi) {
                    simdgroup_load(a[mi], &As[sg_m + mi * 8][kk], SG_STRIDE, ulong2(0, 0), false);
                }
                for (int ni = 0; ni < 4; ++ni) {
                    simdgroup_load(b[ni], &Bs[sg_n + ni * 8][kk], SG_STRIDE, ulong2(0, 0), true);
                }
                for (int mi = 0; mi < 4; ++mi) {
                    for (int ni = 0; ni < 4; ++ni) {
                        simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b[ni], acc[mi][ni]);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Wait for all simdgroups to finish reading As/Bs before reusing Bs as sg_out.
    // This keeps n128 threadgroup memory at 15,360 bytes (< 16 KB) for 2x occupancy.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* my_stage = reinterpret_cast<threadgroup float*>(Bs_raw) + sg_id * 64;
    (void)sg_out;
    int lr = int(lane) / 4;
    int lc = int(lane % 4) * 2;
    int stage_idx = lr * 8 + lc;

    // Loop ni outer so bias is loaded once per output column pair instead of 4x.
    for (int ni = 0; ni < 4; ++ni) {
        int col = base_n + sg_n + ni * 8 + lc;
        bool col_ok = col < cout;
        float b0 = 0.0f;
        float b1 = 0.0f;
        if (col_ok && op.weights.y >= 0) {
            b0 = param<FloatBias>(packed, op.weights.y, col);
            b1 = param<FloatBias>(packed, op.weights.y, col + 1);
        }
        for (int mi = 0; mi < 4; ++mi) {
            simdgroup_store(acc[mi][ni], my_stage, 8, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            int row = base_m + sg_m + mi * 8 + lr;
            if (col_ok && row < total_m) {
                float v0 = my_stage[stage_idx] + b0;
                float v1 = my_stage[stage_idx + 1] + b1;
                if (apply_silu) {
                    v0 = round_binary16(v0);
                    v0 *= sigmoid_f(v0);
                    v1 = round_binary16(v1);
                    v1 *= sigmoid_f(v1);
                }
                int out_idx = op.output_offset + row * cout + col;
                *reinterpret_cast<device half2*>(data + out_idx) = half2(half(v0), half(v1));
            }
            if (!(ni == 3 && mi == 3)) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void gaterv3_gemm_sg_f16(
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
    threadgroup half As[SG_BM * SG_STRIDE];
    threadgroup half Bs[SG_BN * SG_STRIDE];
    threadgroup float sg_out[4 * 64];
    conv_sg_impl<true, false, 64, 64, 4>(data, packed, op, tg.x, tid, sg_id, lane, As, Bs, sg_out);
}

kernel void gaterv3_gemm_sg_mixed(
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
    threadgroup half As[SG_BM * SG_STRIDE];
    threadgroup half Bs[SG_BN * SG_STRIDE];
    threadgroup float sg_out[4 * 64];
    conv_sg_impl<true, true, 64, 64, 4>(data, packed, op, tg.x, tid, sg_id, lane, As, Bs, sg_out);
}

kernel void gaterv3_gemm_sg_n128_f16(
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
    threadgroup half As[64 * SG_STRIDE];
    threadgroup half Bs[128 * SG_STRIDE];
    conv_sg_impl<true, false, 64, 128, 8>(data, packed, op, tg.x, tid, sg_id, lane, As, Bs, nullptr);
}

kernel void gaterv3_gemm_sg_n128_mixed(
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
    threadgroup half As[64 * SG_STRIDE];
    threadgroup half Bs[128 * SG_STRIDE];
    conv_sg_impl<true, true, 64, 128, 8>(data, packed, op, tg.x, tid, sg_id, lane, As, Bs, nullptr);
}

kernel void gaterv3_conv3_sg_f16(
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
    threadgroup half As[SG_BM * SG_STRIDE];
    threadgroup half Bs[SG_BN * SG_STRIDE];
    threadgroup float sg_out[4 * 64];
    conv_sg_impl<false, false, 64, 64, 4>(data, packed, op, tg.x, tid, sg_id, lane, As, Bs, sg_out);
}

kernel void gaterv3_conv3_sg_mixed(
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
    threadgroup half As[SG_BM * SG_STRIDE];
    threadgroup half Bs[SG_BN * SG_STRIDE];
    threadgroup float sg_out[4 * 64];
    conv_sg_impl<false, true, 64, 64, 4>(data, packed, op, tg.x, tid, sg_id, lane, As, Bs, sg_out);
}

kernel void gaterv3_conv3_sg_n32_f16(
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
    threadgroup half As[128 * SG_STRIDE];
    threadgroup half Bs[32 * SG_STRIDE];
    threadgroup float sg_out[4 * 64];
    conv_sg_impl<false, false, 128, 32, 4>(data, packed, op, tg.x, tid, sg_id, lane, As, Bs, sg_out);
}

kernel void gaterv3_conv3_sg_n32_mixed(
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
    threadgroup half As[128 * SG_STRIDE];
    threadgroup half Bs[32 * SG_STRIDE];
    threadgroup float sg_out[4 * 64];
    conv_sg_impl<false, true, 128, 32, 4>(data, packed, op, tg.x, tid, sg_id, lane, As, Bs, sg_out);
}

kernel void gaterv3_conv3_sg_n128_f16(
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
    threadgroup half As[64 * SG_STRIDE];
    threadgroup half Bs[128 * SG_STRIDE];
    conv_sg_impl<false, false, 64, 128, 8>(data, packed, op, tg.x, tid, sg_id, lane, As, Bs, nullptr);
}

kernel void gaterv3_conv3_sg_n128_mixed(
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
    threadgroup half As[64 * SG_STRIDE];
    threadgroup half Bs[128 * SG_STRIDE];
    conv_sg_impl<false, true, 64, 128, 8>(data, packed, op, tg.x, tid, sg_id, lane, As, Bs, nullptr);
}

// Fast zero-barrier direct-from-device 1x1 GEMM when M % BM == 0, N % BN == 0, K % 8 == 0.
// Bypasses threadgroup staging and threadgroup_barrier completely for max occupancy on Apple Silicon.
template <bool FloatBias, int BM, int BN, int NSG>
static void gemm_sg_direct_impl(
    device half* data,
    device const uint* packed,
    constant Push& op,
    uint group,
    uint sg_id,
    uint lane,
    threadgroup float* sg_out_raw
) {
    constexpr int SG_COLS = BN / 32;
    threadgroup float (*sg_out)[64] = reinterpret_cast<threadgroup float (*)[64]>(sg_out_raw);

    int out_blocks = op.output_channels / BN;
    int base_m = (int(group) / out_blocks) * BM;
    int base_n = (int(group) % out_blocks) * BN;
    int cin = op.channels.x;
    int cout = op.output_channels;
    bool apply_silu = op.scratch == 1;
    bool apply_gelu = op.scratch == 2;
    bool add_res = op.scratch == 3;
    float res_scale = add_res ? as_type<float>(op.more[0].x) : 0.0f;

    int sg_m = int(sg_id / SG_COLS) * 32;
    int sg_n = int(sg_id % SG_COLS) * 32;

    simdgroup_float8x8 acc[4][4];
    for (int mi = 0; mi < 4; ++mi) {
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    device const half* A = data + op.offsets.x + (base_m + sg_m) * cin;
    device const half* B = reinterpret_cast<device const half*>(packed + (op.weights.x >> 2)) + (base_n + sg_n) * cin;
    ulong k_stride = ulong(cin);

    for (int k = 0; k < cin; k += 8, A += 8, B += 8) {
        simdgroup_half8x8 a[4];
        simdgroup_half8x8 b[4];
        for (int mi = 0; mi < 4; ++mi) {
            simdgroup_load(a[mi], A + mi * 8 * cin, k_stride, ulong2(0, 0), false);
        }
        for (int ni = 0; ni < 4; ++ni) {
            simdgroup_load(b[ni], B + ni * 8 * cin, k_stride, ulong2(0, 0), true);
        }
        for (int mi = 0; mi < 4; ++mi) {
            for (int ni = 0; ni < 4; ++ni) {
                simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b[ni], acc[mi][ni]);
            }
        }
    }

    threadgroup float* my_stage = sg_out[sg_id];
    int lr = int(lane) / 4;
    int lc = int(lane % 4) * 2;
    int stage_idx = lr * 8 + lc;

    for (int ni = 0; ni < 4; ++ni) {
        int col = base_n + sg_n + ni * 8 + lc;
        float b0 = 0.0f;
        float b1 = 0.0f;
        if (op.weights.y >= 0) {
            b0 = param<FloatBias>(packed, op.weights.y, col);
            b1 = param<FloatBias>(packed, op.weights.y, col + 1);
        }
        for (int mi = 0; mi < 4; ++mi) {
            simdgroup_store(acc[mi][ni], my_stage, 8, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            int row = base_m + sg_m + mi * 8 + lr;
            float v0 = my_stage[stage_idx] + b0;
            float v1 = my_stage[stage_idx + 1] + b1;
            int out_idx = op.output_offset + row * cout + col;
            if (apply_silu) {
                v0 = round_binary16(v0);
                v0 *= sigmoid_f(v0);
                v1 = round_binary16(v1);
                v1 *= sigmoid_f(v1);
            } else if (apply_gelu) {
                v0 = fast_gelu_f(v0);
                v1 = fast_gelu_f(v1);
            } else if (add_res) {
                half2 prev = *reinterpret_cast<device const half2*>(data + out_idx);
                v0 = fma(v0, res_scale, float(prev.x));
                v1 = fma(v1, res_scale, float(prev.y));
            }
            *reinterpret_cast<device half2*>(data + out_idx) = half2(half(v0), half(v1));
            if (!(ni == 3 && mi == 3)) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void gaterv3_gemm_direct_n128_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float sg_out[8 * 64];
    gemm_sg_direct_impl<false, 64, 128, 8>(data, packed, op, tg.x, sg_id, lane, sg_out);
}

kernel void gaterv3_gemm_direct_n128_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float sg_out[8 * 64];
    gemm_sg_direct_impl<true, 64, 128, 8>(data, packed, op, tg.x, sg_id, lane, sg_out);
}

kernel void gaterv3_gemm_direct_n64_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float sg_out[4 * 64];
    gemm_sg_direct_impl<false, 64, 64, 4>(data, packed, op, tg.x, sg_id, lane, sg_out);
}

kernel void gaterv3_gemm_direct_n64_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float sg_out[4 * 64];
    gemm_sg_direct_impl<true, 64, 64, 4>(data, packed, op, tg.x, sg_id, lane, sg_out);
}

kernel void gaterv3_gemm_direct_n32_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float sg_out[4 * 64];
    gemm_sg_direct_impl<false, 128, 32, 4>(data, packed, op, tg.x, sg_id, lane, sg_out);
}

kernel void gaterv3_gemm_direct_n32_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float sg_out[4 * 64];
    gemm_sg_direct_impl<true, 128, 32, 4>(data, packed, op, tg.x, sg_id, lane, sg_out);
}

// Fused Concat + 1x1 GEMM: reads up to 4 disjoint input tensors directly without a Concat copy.
template <bool FloatBias, int BM, int BN, int NSG>
static void gemm_sg_direct_concat_impl(
    device half* data,
    device const uint* packed,
    constant Push& op,
    uint group,
    uint sg_id,
    uint lane,
    threadgroup float* sg_out_raw
) {
    constexpr int SG_COLS = BN / 32;
    threadgroup float (*sg_out)[64] = reinterpret_cast<threadgroup float (*)[64]>(sg_out_raw);

    int out_blocks = op.output_channels / BN;
    int base_m = (int(group) / out_blocks) * BM;
    int base_n = (int(group) % out_blocks) * BN;
    int total_cin = op.channels.x + op.channels.y + op.channels.z + op.channels.w;
    int cout = op.output_channels;
    bool apply_silu = op.scratch != 0;

    int sg_m = int(sg_id / SG_COLS) * 32;
    int sg_n = int(sg_id % SG_COLS) * 32;

    simdgroup_float8x8 acc[4][4];
    for (int mi = 0; mi < 4; ++mi) {
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    device const half* B_base = reinterpret_cast<device const half*>(packed + (op.weights.x >> 2)) + (base_n + sg_n) * total_cin;
    int k_base = 0;
    for (int s = 0; s < 4; ++s) {
        int off = op.offsets[s];
        int cin_s = op.channels[s];
        if (off < 0 || cin_s <= 0) break;
        device const half* A = data + off + (base_m + sg_m) * cin_s;
        device const half* B = B_base + k_base;
        ulong ka = ulong(cin_s);
        ulong kb = ulong(total_cin);
        for (int k = 0; k < cin_s; k += 8, A += 8, B += 8) {
            simdgroup_half8x8 a[4];
            simdgroup_half8x8 b[4];
            for (int mi = 0; mi < 4; ++mi) {
                simdgroup_load(a[mi], A + mi * 8 * cin_s, ka, ulong2(0, 0), false);
            }
            for (int ni = 0; ni < 4; ++ni) {
                simdgroup_load(b[ni], B + ni * 8 * total_cin, kb, ulong2(0, 0), true);
            }
            for (int mi = 0; mi < 4; ++mi) {
                for (int ni = 0; ni < 4; ++ni) {
                    simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b[ni], acc[mi][ni]);
                }
            }
        }
        k_base += cin_s;
    }

    threadgroup float* my_stage = sg_out[sg_id];
    int lr = int(lane) / 4;
    int lc = int(lane % 4) * 2;
    int stage_idx = lr * 8 + lc;

    for (int ni = 0; ni < 4; ++ni) {
        int col = base_n + sg_n + ni * 8 + lc;
        float b0 = op.weights.y >= 0 ? param<FloatBias>(packed, op.weights.y, col) : 0.0f;
        float b1 = op.weights.y >= 0 ? param<FloatBias>(packed, op.weights.y, col + 1) : 0.0f;
        for (int mi = 0; mi < 4; ++mi) {
            simdgroup_store(acc[mi][ni], my_stage, 8, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            int row = base_m + sg_m + mi * 8 + lr;
            float v0 = my_stage[stage_idx] + b0;
            float v1 = my_stage[stage_idx + 1] + b1;
            if (apply_silu) {
                v0 = round_binary16(v0);
                v0 *= sigmoid_f(v0);
                v1 = round_binary16(v1);
                v1 *= sigmoid_f(v1);
            }
            *reinterpret_cast<device half2*>(data + op.output_offset + row * cout + col) = half2(half(v0), half(v1));
            if (!(ni == 3 && mi == 3)) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void gaterv3_gemm_concat_n32_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float sg_out[4 * 64];
    gemm_sg_direct_concat_impl<false, 128, 32, 4>(data, packed, op, tg.x, sg_id, lane, sg_out);
}

kernel void gaterv3_gemm_concat_n32_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float sg_out[4 * 64];
    gemm_sg_direct_concat_impl<true, 128, 32, 4>(data, packed, op, tg.x, sg_id, lane, sg_out);
}

kernel void gaterv3_gemm_concat_n64_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float sg_out[4 * 64];
    gemm_sg_direct_concat_impl<false, 64, 64, 4>(data, packed, op, tg.x, sg_id, lane, sg_out);
}

kernel void gaterv3_gemm_concat_n64_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float sg_out[4 * 64];
    gemm_sg_direct_concat_impl<true, 64, 64, 4>(data, packed, op, tg.x, sg_id, lane, sg_out);
}

kernel void gaterv3_gemm_concat_n128_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float sg_out[8 * 64];
    gemm_sg_direct_concat_impl<false, 64, 128, 8>(data, packed, op, tg.x, sg_id, lane, sg_out);
}

kernel void gaterv3_gemm_concat_n128_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float sg_out[8 * 64];
    gemm_sg_direct_concat_impl<true, 64, 128, 8>(data, packed, op, tg.x, sg_id, lane, sg_out);
}

kernel void gaterv3_gemm_sg_n32_f16(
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
    threadgroup half As[128 * SG_STRIDE];
    threadgroup half Bs[32 * SG_STRIDE];
    threadgroup float sg_out[4 * 64];
    conv_sg_impl<true, false, 128, 32, 4>(data, packed, op, tg.x, tid, sg_id, lane, As, Bs, sg_out);
}

kernel void gaterv3_gemm_sg_n32_mixed(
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
    threadgroup half As[128 * SG_STRIDE];
    threadgroup half Bs[32 * SG_STRIDE];
    threadgroup float sg_out[4 * 64];
    conv_sg_impl<true, true, 128, 32, 4>(data, packed, op, tg.x, tid, sg_id, lane, As, Bs, sg_out);
}
