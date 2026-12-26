#include "math.h"

// High-throughput FP32 GEMM / Conv3x3 kernels for Apple Silicon (M1-M4+).
// Apple M4's simdgroup_float8x8 MAC peaks at ~1.88 TFLOPS, whereas regular float4 FMA
// reaches ~3.85 TFLOPS (2x faster). These kernels use bank-conflict-free padded SMEM
// (BK = 8) with 4x8 per-thread float4 register blocking (32 accumulator regs, high occupancy).

constexpr constant int F32_BK = 8;
constexpr constant int F32_STRIDE_64 = 68;   // 64 + 4 floats padding
constexpr constant int F32_STRIDE_128 = 132; // 128 + 4 floats padding

template <int BN, int STRIDE_B, int THREADS>
static void gemm_f32_tiled_impl(
    device float* data,
    device const uint* packed,
    constant Push& op,
    uint group,
    uint tid,
    threadgroup float As[2][F32_BK][F32_STRIDE_64],
    threadgroup float Bs[2][F32_BK][STRIDE_B]
) {
    constexpr int N_THREADS = BN / 8; // 16 for BN=128 (256 thr), 8 for BN=64 (128 thr)
    int out_blocks = op.output_channels / BN;
    int base_m = (int(group) / out_blocks) * 64;
    int base_n = (int(group) % out_blocks) * BN;
    int cin = op.channels.x;
    int cout = op.output_channels;
    bool apply_silu = op.scratch == 1;
    bool apply_gelu = op.scratch == 2;
    bool add_res = op.scratch == 3;
    float res_scale = add_res ? as_type<float>(op.more[0].x) : 0.0f;

    int tm = int(tid / N_THREADS) * 4;
    int tn = int(tid % N_THREADS) * 8;

    float4 acc[4][2];
    for (int i = 0; i < 4; ++i) {
        acc[i][0] = float4(0.0f);
        acc[i][1] = float4(0.0f);
    }

    // Each row of BK=8 holds 2 float4s.
    int load_row_a = int(tid >> 1);
    int load_k4_a = int(tid & 1) * 4;
    device const float* A_base = data + op.offsets.x + (base_m + load_row_a) * cin + load_k4_a;
    device const float* B_base = reinterpret_cast<device const float*>(packed + (op.weights.x >> 2))
        + (base_n + load_row_a) * cin + load_k4_a;

    int steps = cin / F32_BK;

    // Prologue: load stage 0.
    if (load_row_a < 64) {
        float4 va = *reinterpret_cast<device const float4*>(A_base);
        As[0][load_k4_a + 0][load_row_a] = va.x;
        As[0][load_k4_a + 1][load_row_a] = va.y;
        As[0][load_k4_a + 2][load_row_a] = va.z;
        As[0][load_k4_a + 3][load_row_a] = va.w;
    }
    if (load_row_a < BN) {
        float4 vb = *reinterpret_cast<device const float4*>(B_base);
        Bs[0][load_k4_a + 0][load_row_a] = vb.x;
        Bs[0][load_k4_a + 1][load_row_a] = vb.y;
        Bs[0][load_k4_a + 2][load_row_a] = vb.z;
        Bs[0][load_k4_a + 3][load_row_a] = vb.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int s = 0; s < steps; ++s) {
        int cur = s & 1;
        int nxt = cur ^ 1;
        if (s + 1 < steps) {
            A_base += F32_BK;
            B_base += F32_BK;
            if (load_row_a < 64) {
                float4 va = *reinterpret_cast<device const float4*>(A_base);
                As[nxt][load_k4_a + 0][load_row_a] = va.x;
                As[nxt][load_k4_a + 1][load_row_a] = va.y;
                As[nxt][load_k4_a + 2][load_row_a] = va.z;
                As[nxt][load_k4_a + 3][load_row_a] = va.w;
            }
            if (load_row_a < BN) {
                float4 vb = *reinterpret_cast<device const float4*>(B_base);
                Bs[nxt][load_k4_a + 0][load_row_a] = vb.x;
                Bs[nxt][load_k4_a + 1][load_row_a] = vb.y;
                Bs[nxt][load_k4_a + 2][load_row_a] = vb.z;
                Bs[nxt][load_k4_a + 3][load_row_a] = vb.w;
            }
        }

        for (int kk = 0; kk < F32_BK; ++kk) {
            float4 b0 = *reinterpret_cast<threadgroup const float4*>(&Bs[cur][kk][tn]);
            float4 b1 = *reinterpret_cast<threadgroup const float4*>(&Bs[cur][kk][tn + 4]);
            float4 a0 = *reinterpret_cast<threadgroup const float4*>(&As[cur][kk][tm]);
            acc[0][0] = fma(float4(a0.x), b0, acc[0][0]); acc[0][1] = fma(float4(a0.x), b1, acc[0][1]);
            acc[1][0] = fma(float4(a0.y), b0, acc[1][0]); acc[1][1] = fma(float4(a0.y), b1, acc[1][1]);
            acc[2][0] = fma(float4(a0.z), b0, acc[2][0]); acc[2][1] = fma(float4(a0.z), b1, acc[2][1]);
            acc[3][0] = fma(float4(a0.w), b0, acc[3][0]); acc[3][1] = fma(float4(a0.w), b1, acc[3][1]);
        }
        if (s + 1 < steps) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    int col = base_n + tn;
    float4 bias0 = op.weights.y >= 0 ? param4<true>(packed, op.weights.y, col) : float4(0.0f);
    float4 bias1 = op.weights.y >= 0 ? param4<true>(packed, op.weights.y, col + 4) : float4(0.0f);
    for (int i = 0; i < 4; ++i) {
        float4 v0 = acc[i][0] + bias0;
        float4 v1 = acc[i][1] + bias1;
        int out_idx = op.output_offset + (base_m + tm + i) * cout + col;
        if (apply_silu) {
            v0 *= sigmoid4(v0);
            v1 *= sigmoid4(v1);
        } else if (apply_gelu) {
            v0 = fast_gelu4(v0);
            v1 = fast_gelu4(v1);
        } else if (add_res) {
            float4 prev0 = *reinterpret_cast<device const float4*>(data + out_idx);
            float4 prev1 = *reinterpret_cast<device const float4*>(data + out_idx + 4);
            v0 = fma(v0, float4(res_scale), prev0);
            v1 = fma(v1, float4(res_scale), prev1);
        }
        *reinterpret_cast<device float4*>(data + out_idx) = v0;
        *reinterpret_cast<device float4*>(data + out_idx + 4) = v1;
    }
}

kernel void gaterv3_gemm_direct_f32_n128(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float As[2][F32_BK][F32_STRIDE_64];
    threadgroup float Bs[2][F32_BK][F32_STRIDE_128]; // 12,800 B total
    gemm_f32_tiled_impl<128, F32_STRIDE_128, 256>(data, packed, op, tg.x, tid, As, Bs);
}

kernel void gaterv3_gemm_direct_f32_n64(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float As[2][F32_BK][F32_STRIDE_64];
    threadgroup float Bs[2][F32_BK][F32_STRIDE_64]; // 8,704 B total
    gemm_f32_tiled_impl<64, F32_STRIDE_64, 128>(data, packed, op, tg.x, tid, As, Bs);
}

// BM=64, BN=32, BK=8, 64 threads (16x4 -> 4x8/thread, 6.5 KB double-buffered SMEM).
kernel void gaterv3_gemm_direct_f32_n32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    constexpr int BM = 64;
    constexpr int BN = 32;
    threadgroup float As[2][F32_BK][F32_STRIDE_64];
    threadgroup float Bs[2][F32_BK][36];

    int out_blocks = op.output_channels / BN;
    int base_m = (int(tg.x) / out_blocks) * BM;
    int base_n = (int(tg.x) % out_blocks) * BN;
    int cin = op.channels.x;
    int cout = op.output_channels;
    bool apply_silu = op.scratch == 1;
    bool apply_gelu = op.scratch == 2;
    bool add_res = op.scratch == 3;
    float res_scale = add_res ? as_type<float>(op.more[0].x) : 0.0f;

    int tm = int(tid >> 2) * 4;
    int tn = int(tid & 3) * 8;

    float4 acc[4][2];
    for (int i = 0; i < 4; ++i) {
        acc[i][0] = float4(0.0f);
        acc[i][1] = float4(0.0f);
    }

    int load_row = int(tid >> 1); // 0..31
    int load_k4 = int(tid & 1) * 4;
    device const float* A_base = data + op.offsets.x + (base_m + load_row) * cin + load_k4;
    device const float* B_base = reinterpret_cast<device const float*>(packed + (op.weights.x >> 2))
        + (base_n + load_row) * cin + load_k4;

    int steps = cin / F32_BK;
    for (int s = 0; s < steps; ++s) {
        int cur = s & 1;
        float4 va0 = *reinterpret_cast<device const float4*>(A_base);
        float4 va1 = *reinterpret_cast<device const float4*>(A_base + 32 * cin);
        float4 vb = *reinterpret_cast<device const float4*>(B_base);
        As[cur][load_k4 + 0][load_row]      = va0.x; As[cur][load_k4 + 1][load_row]      = va0.y;
        As[cur][load_k4 + 2][load_row]      = va0.z; As[cur][load_k4 + 3][load_row]      = va0.w;
        As[cur][load_k4 + 0][load_row + 32] = va1.x; As[cur][load_k4 + 1][load_row + 32] = va1.y;
        As[cur][load_k4 + 2][load_row + 32] = va1.z; As[cur][load_k4 + 3][load_row + 32] = va1.w;
        Bs[cur][load_k4 + 0][load_row]      = vb.x;  Bs[cur][load_k4 + 1][load_row]      = vb.y;
        Bs[cur][load_k4 + 2][load_row]      = vb.z;  Bs[cur][load_k4 + 3][load_row]      = vb.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < F32_BK; ++kk) {
            float4 b0 = *reinterpret_cast<threadgroup const float4*>(&Bs[cur][kk][tn]);
            float4 b1 = *reinterpret_cast<threadgroup const float4*>(&Bs[cur][kk][tn + 4]);
            float4 a0 = *reinterpret_cast<threadgroup const float4*>(&As[cur][kk][tm]);
            acc[0][0] = fma(float4(a0.x), b0, acc[0][0]); acc[0][1] = fma(float4(a0.x), b1, acc[0][1]);
            acc[1][0] = fma(float4(a0.y), b0, acc[1][0]); acc[1][1] = fma(float4(a0.y), b1, acc[1][1]);
            acc[2][0] = fma(float4(a0.z), b0, acc[2][0]); acc[2][1] = fma(float4(a0.z), b1, acc[2][1]);
            acc[3][0] = fma(float4(a0.w), b0, acc[3][0]); acc[3][1] = fma(float4(a0.w), b1, acc[3][1]);
        }
        A_base += F32_BK;
        B_base += F32_BK;
        if (s + 1 < steps) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    int col = base_n + tn;
    float4 bias0 = op.weights.y >= 0 ? param4<true>(packed, op.weights.y, col) : float4(0.0f);
    float4 bias1 = op.weights.y >= 0 ? param4<true>(packed, op.weights.y, col + 4) : float4(0.0f);
    for (int i = 0; i < 4; ++i) {
        float4 v0 = acc[i][0] + bias0;
        float4 v1 = acc[i][1] + bias1;
        int out_idx = op.output_offset + (base_m + tm + i) * cout + col;
        if (apply_silu) {
            v0 *= sigmoid4(v0);
            v1 *= sigmoid4(v1);
        } else if (apply_gelu) {
            v0 = fast_gelu4(v0);
            v1 = fast_gelu4(v1);
        } else if (add_res) {
            float4 prev0 = *reinterpret_cast<device const float4*>(data + out_idx);
            float4 prev1 = *reinterpret_cast<device const float4*>(data + out_idx + 4);
            v0 = fma(v0, float4(res_scale), prev0);
            v1 = fma(v1, float4(res_scale), prev1);
        }
        *reinterpret_cast<device float4*>(data + out_idx) = v0;
        *reinterpret_cast<device float4*>(data + out_idx + 4) = v1;
    }
}

// High-throughput float4 3x3 convolution (BM=64, BN=64/128/32, BK=8).
template <int BN, int STRIDE_B, int THREADS>
static void conv3_f32_tiled_impl(
    device float* data,
    device const uint* packed,
    constant Push& op,
    uint group,
    uint tid,
    threadgroup float As[F32_BK][F32_STRIDE_64],
    threadgroup float Bs[F32_BK][STRIDE_B]
) {
    constexpr int N_THREADS = BN / 8;
    int out_blocks = (op.output_channels + BN - 1) / BN;
    int base_m = (int(group) / out_blocks) * 64;
    int base_n = (int(group) % out_blocks) * BN;
    int total_m = op.batch * op.h * op.w;
    if (base_m >= total_m) return;

    int cin = op.channels.x - op.channel_offset;
    int cout = op.output_channels;
    int hw = op.h * op.w;
    int w_stride_n = 9 * cin;
    bool apply_silu = op.scratch != 0;

    int tm = int(tid / N_THREADS) * 4;
    int tn = int(tid % N_THREADS) * 8;

    float4 acc[4][2];
    for (int i = 0; i < 4; ++i) {
        acc[i][0] = float4(0.0f);
        acc[i][1] = float4(0.0f);
    }

    int load_row = int(tid >> 1);
    int load_k4 = int(tid & 1) * 4;
    int rows_step = THREADS / 2;
    int p_a = base_m + load_row;
    int y_a = (p_a % hw) / op.w;
    int x_a = (p_a % hw) % op.w;
    int img_a = (p_a / hw) * hw;
    int p_a2 = p_a + rows_step;
    int y_a2 = (p_a2 % hw) / op.w;
    int x_a2 = (p_a2 % hw) % op.w;
    int img_a2 = (p_a2 / hw) * hw;

    device const float* w_f32 = reinterpret_cast<device const float*>(packed + (op.weights.x >> 2));
    int in_base = op.offsets.x + op.channel_offset;

    for (int tap = 0; tap < 9; ++tap) {
        int dy = tap / 3 - 1;
        int dx = tap % 3 - 1;
        int tap_k_off = tap * cin;
        for (int k = 0; k < cin; k += F32_BK) {
            bool k_ok = (k + load_k4) < cin;
            for (int r = load_row; r < 64; r += rows_step) {
                bool is_second = r != load_row;
                int p = is_second ? p_a2 : p_a;
                int y = (is_second ? y_a2 : y_a) + dy;
                int x = (is_second ? x_a2 : x_a) + dx;
                int img_b = is_second ? img_a2 : img_a;
                float4 v = float4(0.0f);
                if (k_ok && p < total_m && y >= 0 && y < op.h && x >= 0 && x < op.w) {
                    int idx = in_base + (img_b + y * op.w + x) * op.channels.x + k + load_k4;
                    v = *reinterpret_cast<device const float4*>(data + idx);
                }
                As[load_k4 + 0][r] = v.x; As[load_k4 + 1][r] = v.y;
                As[load_k4 + 2][r] = v.z; As[load_k4 + 3][r] = v.w;
            }
            for (int r = load_row; r < BN; r += rows_step) {
                int n = base_n + r;
                float4 w = float4(0.0f);
                if (k_ok && n < cout) {
                    w = *reinterpret_cast<device const float4*>(w_f32 + n * w_stride_n + tap_k_off + k + load_k4);
                }
                Bs[load_k4 + 0][r] = w.x; Bs[load_k4 + 1][r] = w.y;
                Bs[load_k4 + 2][r] = w.z; Bs[load_k4 + 3][r] = w.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int k_end = min(F32_BK, cin - k);
            for (int kk = 0; kk < k_end; ++kk) {
                float4 b0 = *reinterpret_cast<threadgroup const float4*>(&Bs[kk][tn]);
                float4 b1 = *reinterpret_cast<threadgroup const float4*>(&Bs[kk][tn + 4]);
                float4 a0 = *reinterpret_cast<threadgroup const float4*>(&As[kk][tm]);
                acc[0][0] = fma(float4(a0.x), b0, acc[0][0]); acc[0][1] = fma(float4(a0.x), b1, acc[0][1]);
                acc[1][0] = fma(float4(a0.y), b0, acc[1][0]); acc[1][1] = fma(float4(a0.y), b1, acc[1][1]);
                acc[2][0] = fma(float4(a0.z), b0, acc[2][0]); acc[2][1] = fma(float4(a0.z), b1, acc[2][1]);
                acc[3][0] = fma(float4(a0.w), b0, acc[3][0]); acc[3][1] = fma(float4(a0.w), b1, acc[3][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    int col = base_n + tn;
    if (col >= cout) return;
    bool full_n = (col + 7) < cout;
    float4 bias0 = op.weights.y >= 0 ? param4<true>(packed, op.weights.y, col) : float4(0.0f);
    float4 bias1 = (full_n && op.weights.y >= 0) ? param4<true>(packed, op.weights.y, col + 4) : float4(0.0f);
    for (int i = 0; i < 4; ++i) {
        int row = base_m + tm + i;
        if (row >= total_m) break;
        float4 v0 = acc[i][0] + bias0;
        if (apply_silu) v0 *= sigmoid4(v0);
        int out_idx = op.output_offset + row * cout + col;
        *reinterpret_cast<device float4*>(data + out_idx) = v0;
        if (full_n) {
            float4 v1 = acc[i][1] + bias1;
            if (apply_silu) v1 *= sigmoid4(v1);
            *reinterpret_cast<device float4*>(data + out_idx + 4) = v1;
        }
    }
}

kernel void gaterv3_conv3_sg_f32_n128(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float As[F32_BK][F32_STRIDE_64];
    threadgroup float Bs[F32_BK][F32_STRIDE_128];
    conv3_f32_tiled_impl<128, F32_STRIDE_128, 256>(data, packed, op, tg.x, tid, As, Bs);
}

kernel void gaterv3_conv3_sg_f32_n64(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float As[F32_BK][F32_STRIDE_64];
    threadgroup float Bs[F32_BK][F32_STRIDE_64];
    conv3_f32_tiled_impl<64, F32_STRIDE_64, 128>(data, packed, op, tg.x, tid, As, Bs);
}

kernel void gaterv3_conv3_sg_f32_n32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float As[F32_BK][F32_STRIDE_64];
    threadgroup float Bs[F32_BK][36];
    conv3_f32_tiled_impl<32, 36, 64>(data, packed, op, tg.x, tid, As, Bs);
}

// Fused Concat + 1x1 FP32 GEMM (float4 tiled, BM=64).
template <int BN, int STRIDE_B, int THREADS>
static void gemm_concat_f32_tiled_impl(
    device float* data,
    device const uint* packed,
    constant Push& op,
    uint group,
    uint tid,
    threadgroup float As[F32_BK][F32_STRIDE_64],
    threadgroup float Bs[F32_BK][STRIDE_B]
) {
    constexpr int N_THREADS = BN / 8;
    int out_blocks = op.output_channels / BN;
    int base_m = (int(group) / out_blocks) * 64;
    int base_n = (int(group) % out_blocks) * BN;
    int total_cin = op.channels.x + op.channels.y + op.channels.z + op.channels.w;
    int cout = op.output_channels;
    bool apply_silu = op.scratch != 0;

    int tm = int(tid / N_THREADS) * 4;
    int tn = int(tid % N_THREADS) * 8;
    float4 acc[4][2];
    for (int i = 0; i < 4; ++i) {
        acc[i][0] = float4(0.0f);
        acc[i][1] = float4(0.0f);
    }

    int load_row = int(tid >> 1);
    int load_k4 = int(tid & 1) * 4;
    int rows_step = THREADS / 2;
    device const float* B_all = reinterpret_cast<device const float*>(packed + (op.weights.x >> 2));
    int k_base = 0;

    for (int s = 0; s < 4; ++s) {
        int off = op.offsets[s];
        int cin_s = op.channels[s];
        if (off < 0 || cin_s <= 0) break;
        for (int k = 0; k < cin_s; k += F32_BK) {
            for (int r = load_row; r < 64; r += rows_step) {
                float4 va = *reinterpret_cast<device const float4*>(data + off + (base_m + r) * cin_s + k + load_k4);
                As[load_k4 + 0][r] = va.x; As[load_k4 + 1][r] = va.y;
                As[load_k4 + 2][r] = va.z; As[load_k4 + 3][r] = va.w;
            }
            for (int r = load_row; r < BN; r += rows_step) {
                float4 vb = *reinterpret_cast<device const float4*>(B_all + (base_n + r) * total_cin + k_base + k + load_k4);
                Bs[load_k4 + 0][r] = vb.x; Bs[load_k4 + 1][r] = vb.y;
                Bs[load_k4 + 2][r] = vb.z; Bs[load_k4 + 3][r] = vb.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < F32_BK; ++kk) {
                float4 b0 = *reinterpret_cast<threadgroup const float4*>(&Bs[kk][tn]);
                float4 b1 = *reinterpret_cast<threadgroup const float4*>(&Bs[kk][tn + 4]);
                float4 a0 = *reinterpret_cast<threadgroup const float4*>(&As[kk][tm]);
                acc[0][0] = fma(float4(a0.x), b0, acc[0][0]); acc[0][1] = fma(float4(a0.x), b1, acc[0][1]);
                acc[1][0] = fma(float4(a0.y), b0, acc[1][0]); acc[1][1] = fma(float4(a0.y), b1, acc[1][1]);
                acc[2][0] = fma(float4(a0.z), b0, acc[2][0]); acc[2][1] = fma(float4(a0.z), b1, acc[2][1]);
                acc[3][0] = fma(float4(a0.w), b0, acc[3][0]); acc[3][1] = fma(float4(a0.w), b1, acc[3][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        k_base += cin_s;
    }

    int col = base_n + tn;
    float4 bias0 = op.weights.y >= 0 ? param4<true>(packed, op.weights.y, col) : float4(0.0f);
    float4 bias1 = op.weights.y >= 0 ? param4<true>(packed, op.weights.y, col + 4) : float4(0.0f);
    for (int i = 0; i < 4; ++i) {
        float4 v0 = acc[i][0] + bias0;
        float4 v1 = acc[i][1] + bias1;
        if (apply_silu) {
            v0 *= sigmoid4(v0);
            v1 *= sigmoid4(v1);
        }
        int out_idx = op.output_offset + (base_m + tm + i) * cout + col;
        *reinterpret_cast<device float4*>(data + out_idx) = v0;
        *reinterpret_cast<device float4*>(data + out_idx + 4) = v1;
    }
}

kernel void gaterv3_gemm_concat_f32_n128(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float As[F32_BK][F32_STRIDE_64];
    threadgroup float Bs[F32_BK][F32_STRIDE_128];
    gemm_concat_f32_tiled_impl<128, F32_STRIDE_128, 256>(data, packed, op, tg.x, tid, As, Bs);
}

kernel void gaterv3_gemm_concat_f32_n64(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float As[F32_BK][F32_STRIDE_64];
    threadgroup float Bs[F32_BK][F32_STRIDE_64];
    gemm_concat_f32_tiled_impl<64, F32_STRIDE_64, 128>(data, packed, op, tg.x, tid, As, Bs);
}

kernel void gaterv3_gemm_concat_f32_n32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float As[F32_BK][F32_STRIDE_64];
    threadgroup float Bs[F32_BK][36];
    gemm_concat_f32_tiled_impl<32, 36, 64>(data, packed, op, tg.x, tid, As, Bs);
}
