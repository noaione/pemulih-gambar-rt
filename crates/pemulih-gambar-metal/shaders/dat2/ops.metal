#include "../common/math.h"

// DAT2-specific Metal compute kernels (window attention 8x32/32x8, interact, gate).
// Matches crates/pemulih-gambar-vulkan/shaders/dat2/ops.comp + windows.glsl.

constexpr constant int D2_TOKENS = 256;
constexpr constant int D2_SIDE = 32;
constexpr constant int D2_KEYS = 32;
constexpr constant int D2_SPATIAL_HIDDEN = 11;
constexpr constant float D2_ATTN_SCALE = 0.18257418583505536f; // 30^-0.5
constexpr constant float D2_MASKED = -100.0f;

// FlashAttention-style simdgroup_matrix window attention:
// 128 threads (4 SGs), each SG computes 16 queries x 32 dims over 256 keys in chunks of 32.
// TG mem: K[32,32] + V[32,32] (4 KB FP16) [or shared KV 4 KB FP32] + sg_s[4][512] (8 KB, aliased as sg_p)
// = 12.0 KB total (cleanly below the 16 KB Apple GPU occupancy cliff in BOTH FP16 and FP32!).
template <typename T, typename SGMat>
static void dat2_window_attn_impl(
    device T* data, device const uint* packed, constant Push& op,
    uint3 tg, uint tid, uint sg_id, uint lane,
    threadgroup T* stage_k_raw, threadgroup T* stage_v_raw,
    threadgroup float* sg_s_all
) {
    constexpr int PARTS = 4;
    int group = int(tg.x);
    int win_x = op.kernel_size;
    int win_y = D2_TOKENS / win_x;
    int pad_x = ((op.w + D2_SIDE - 1) / D2_SIDE) * D2_SIDE;
    int pad_y = ((op.h + D2_SIDE - 1) / D2_SIDE) * D2_SIDE;
    int cnt_x = pad_x / win_x;
    int cnt_y = pad_y / win_y;
    int index = group / (3 * PARTS);
    int head = op.channel_offset + (group / PARTS) % 3;
    int batch = index / (cnt_x * cnt_y);
    if (batch >= op.batch) return;
    int ox = (index % cnt_x) * win_x;
    int oy = ((index / cnt_x) % cnt_y) * win_y;
    int shift_x = (win_x >> 1) * op.scratch;
    int shift_y = (win_y >> 1) * op.scratch;
    int bias_w = 2 * win_x - 1;
    int head_mod = head % 3;

    int me = int(tid);
    int q_base = (group % PARTS) * 64;
    threadgroup float* sg_s = sg_s_all + sg_id * 512;
    // In FP16, sg_p fits in the first half of sg_s (512 halves = 1 KB < 2 KB).
    // In FP32, sg_p aliases sg_s directly (512 floats = 2 KB).
    threadgroup T* sg_p = reinterpret_cast<threadgroup T*>(sg_s);

    // Load Q[64, 32] into SG registers (in FP32, stage_k_raw/stage_v_raw alias so load 32 rows at a time).
    SGMat q_mat[2][4];
    for (int chunk = 0; chunk < (is_same_v<T, half> ? 1 : 2); ++chunk) {
        int r_start = chunk * 32;
        int r_count = is_same_v<T, half> ? 64 : 32;
        for (int i = me; i < r_count * 8; i += 128) {
            int r = i >> 3;
            int qq = q_base + r_start + r;
            int qcx = qq % win_x;
            int qcy = qq / win_x;
            int qpx = ox + qcx + shift_x;
            int qpy = oy + qcy + shift_y;
            if (qpx >= pad_x) qpx -= pad_x;
            if (qpy >= pad_y) qpy -= pad_y;
            bool valid = qpx < op.w && qpy < op.h;
            int tok = ((batch * op.h + qpy) * op.w + qpx) * op.output_channels + head * 32 + (i & 7) * 4;
            float4 qv = valid ? load4(data, op.offsets.x + tok) : float4(0.0f);
            threadgroup T* dst = (is_same_v<T, half> && r >= 32 ? stage_v_raw : stage_k_raw)
                + ((r & 31) * 32 + (i & 7) * 4);
            if constexpr (is_same_v<T, half>) {
                *reinterpret_cast<threadgroup half4*>(dst) = half4(qv);
            } else {
                *reinterpret_cast<threadgroup float4*>(dst) = qv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_same_v<T, half> || (sg_id >> 1) == uint(chunk)) {
            threadgroup T* my_q_src = (is_same_v<T, half> && sg_id >= 2 ? stage_v_raw : stage_k_raw)
                + (sg_id & 1) * 16 * 32;
            #pragma clang loop unroll(full)
            for (int mi = 0; mi < 2; ++mi) {
                #pragma clang loop unroll(full)
                for (int ki = 0; ki < 4; ++ki) {
                    simdgroup_load(q_mat[mi][ki], my_q_src + mi * 8 * 32 + ki * 8, 32, ulong2(0, 0), false);
                }
            }
        }
        if constexpr (!is_same_v<T, half>) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_float8x8 acc_o[2][4];
    #pragma clang loop unroll(full)
    for (int mi = 0; mi < 2; ++mi) {
        #pragma clang loop unroll(full)
        for (int ni = 0; ni < 4; ++ni) acc_o[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Per-lane online softmax state: 16 rows x 2 lanes/row = 32 lanes.
    int lr = int(lane) >> 1;      // 0..15 within SG
    int half_k = int(lane) & 1;   // 0..1 (16 keys each)
    int q_idx = q_base + int(sg_id) * 16 + lr;
    int qcx = q_idx % win_x;
    int qcy = q_idx / win_x;
    int qrx = int(ox + qcx >= pad_x - win_x) + int(ox + qcx >= pad_x - (win_x >> 1));
    int qry = int(oy + qcy >= pad_y - win_y) + int(oy + qcy >= pad_y - (win_y >> 1));
    float top = -1e30f;
    float total = 0.0f;

    for (int start = 0; start < D2_TOKENS; start += D2_KEYS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Load K (and V in FP16 where stage_v_raw is separate).
        for (int i = me; i < D2_KEYS * 8; i += 128) {
            int st = start + (i >> 3);
            int kx = st % win_x;
            int ky = st / win_x;
            int px = ox + kx + shift_x;
            int py = oy + ky + shift_y;
            if (px >= pad_x) px -= pad_x;
            if (py >= pad_y) py -= pad_y;
            bool valid = px < op.w && py < op.h;
            int k_tok = ((batch * op.h + py) * op.w + px) * op.output_channels + head * 32 + (i & 7) * 4;
            float4 kv = valid ? load4(data, op.offsets.y + k_tok) : float4(0.0f);
            if constexpr (is_same_v<T, half>) {
                float4 vv = valid ? load4(data, op.offsets.z + k_tok) : float4(0.0f);
                *reinterpret_cast<threadgroup half4*>(stage_k_raw + i * 4) = half4(kv);
                *reinterpret_cast<threadgroup half4*>(stage_v_raw + i * 4) = half4(vv);
            } else {
                *reinterpret_cast<threadgroup float4*>(stage_k_raw + i * 4) = kv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S[16, 32] = Q[16, 32] @ K[32, 32]^T
        simdgroup_float8x8 acc_s[2][4];
        #pragma clang loop unroll(full)
        for (int mi = 0; mi < 2; ++mi) {
            #pragma clang loop unroll(full)
            for (int ni = 0; ni < 4; ++ni) acc_s[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma clang loop unroll(full)
        for (int ki = 0; ki < 4; ++ki) {
            SGMat km[4];
            #pragma clang loop unroll(full)
            for (int ni = 0; ni < 4; ++ni) {
                simdgroup_load(km[ni], stage_k_raw + ni * 8 * 32 + ki * 8, 32, ulong2(0, 0), true);
            }
            #pragma clang loop unroll(full)
            for (int mi = 0; mi < 2; ++mi) {
                #pragma clang loop unroll(full)
                for (int ni = 0; ni < 4; ++ni) {
                    simdgroup_multiply_accumulate(acc_s[mi][ni], q_mat[mi][ki], km[ni], acc_s[mi][ni]);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (int mi = 0; mi < 2; ++mi) {
            #pragma clang loop unroll(full)
            for (int ni = 0; ni < 4; ++ni) {
                simdgroup_store(acc_s[mi][ni], sg_s + mi * 8 * 32 + ni * 8, 32, ulong2(0, 0), false);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax over the 32 keys for this SG's 16 rows (keep sv in regs so sg_s is free for rescaling acc_o).
        constexpr float LOG2E = 1.4426950408889634f;
        float sv[16];
        float local_max = -1e30f;
        int k_off = half_k * 16;
        bool shifted = op.scratch != 0;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 16; ++j) {
            int st = start + k_off + j;
            int kcx = st % win_x;
            int kcy = st / win_x;
            int bias_entry = (qcy - kcy + win_y - 1) * bias_w + (qcx - kcx + win_x - 1);
            float s = fma(sg_s[lr * 32 + k_off + j], D2_ATTN_SCALE,
                          param_f32(packed, op.weights.x, bias_entry * 3 + head_mod));
            if (shifted) {
                int krx = int(ox + kcx >= pad_x - win_x) + int(ox + kcx >= pad_x - (win_x >> 1));
                int kry = int(oy + kcy >= pad_y - win_y) + int(oy + kcy >= pad_y - (win_y >> 1));
                if (qrx != krx || qry != kry) s += D2_MASKED;
            }
            sv[j] = s;
            local_max = max(local_max, s);
        }
        float row_max = max(local_max, simd_shuffle_xor(local_max, 1));
        float next = max(top, row_max);
        float rescale = fast::exp2((top - next) * LOG2E);
        float local_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 16; ++j) {
            sv[j] = fast::exp2((sv[j] - next) * LOG2E);
            local_sum += sv[j];
        }
        float row_sum = local_sum + simd_shuffle_xor(local_sum, 1);
        top = next;
        total = fma(total, rescale, row_sum);
        bool need_rescale = (start > 0) && simd_any(rescale < 1.0f);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale previous O[16, 32] in-place inside sg_s BEFORE writing sg_p into sg_s.
        if (need_rescale) {
            #pragma clang loop unroll(full)
            for (int mi = 0; mi < 2; ++mi) {
                #pragma clang loop unroll(full)
                for (int ni = 0; ni < 4; ++ni) {
                    simdgroup_store(acc_o[mi][ni], sg_s + mi * 8 * 32 + ni * 8, 32, ulong2(0, 0), false);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 16; ++j) {
                sg_s[lr * 32 + k_off + j] *= rescale;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (int mi = 0; mi < 2; ++mi) {
                #pragma clang loop unroll(full)
                for (int ni = 0; ni < 4; ++ni) {
                    simdgroup_load(acc_o[mi][ni], sg_s + mi * 8 * 32 + ni * 8, 32, ulong2(0, 0), false);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write P[16, 32] into sg_p (aliased to sg_s).
        #pragma clang loop unroll(full)
        for (int j = 0; j < 16; ++j) {
            sg_p[lr * 32 + k_off + j] = T(sv[j]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // In FP32, stage_v_raw aliases stage_k_raw, so load V now after K is consumed.
        if constexpr (!is_same_v<T, half>) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = me; i < D2_KEYS * 8; i += 128) {
                int st = start + (i >> 3);
                int kx = st % win_x;
                int ky = st / win_x;
                int px = ox + kx + shift_x;
                int py = oy + ky + shift_y;
                if (px >= pad_x) px -= pad_x;
                if (py >= pad_y) py -= pad_y;
                bool valid = px < op.w && py < op.h;
                int k_tok = ((batch * op.h + py) * op.w + px) * op.output_channels + head * 32 + (i & 7) * 4;
                float4 vv = valid ? load4(data, op.offsets.z + k_tok) : float4(0.0f);
                *reinterpret_cast<threadgroup float4*>(stage_v_raw + i * 4) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // O[16, 32] += P[16, 32] @ V[32, 32]
        #pragma clang loop unroll(full)
        for (int ki = 0; ki < 4; ++ki) {
            SGMat pm[2], vm[4];
            #pragma clang loop unroll(full)
            for (int mi = 0; mi < 2; ++mi) {
                simdgroup_load(pm[mi], sg_p + mi * 8 * 32 + ki * 8, 32, ulong2(0, 0), false);
            }
            #pragma clang loop unroll(full)
            for (int ni = 0; ni < 4; ++ni) {
                simdgroup_load(vm[ni], stage_v_raw + ki * 8 * 32 + ni * 8, 32, ulong2(0, 0), false);
            }
            #pragma clang loop unroll(full)
            for (int mi = 0; mi < 2; ++mi) {
                #pragma clang loop unroll(full)
                for (int ni = 0; ni < 4; ++ni) {
                    simdgroup_multiply_accumulate(acc_o[mi][ni], pm[mi], vm[ni], acc_o[mi][ni]);
                }
            }
        }
    }

    // Store final O[16, 32] normalized by 1/total.
    #pragma clang loop unroll(full)
    for (int mi = 0; mi < 2; ++mi) {
        #pragma clang loop unroll(full)
        for (int ni = 0; ni < 4; ++ni) {
            simdgroup_store(acc_o[mi][ni], sg_s + mi * 8 * 32 + ni * 8, 32, ulong2(0, 0), false);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    int qpx = ox + qcx + shift_x;
    int qpy = oy + qcy + shift_y;
    if (qpx >= pad_x) qpx -= pad_x;
    if (qpy >= pad_y) qpy -= pad_y;
    if (qpx < op.w && qpy < op.h) {
        float inv = 1.0f / total;
        int q_tok = ((batch * op.h + qpy) * op.w + qpx) * op.output_channels + head * 32;
        int k_off = half_k * 16;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            float4 v = float4(
                sg_s[lr * 32 + k_off + j * 4 + 0],
                sg_s[lr * 32 + k_off + j * 4 + 1],
                sg_s[lr * 32 + k_off + j * 4 + 2],
                sg_s[lr * 32 + k_off + j * 4 + 3]
            ) * inv;
            store4(data, op.output_offset + q_tok + k_off + j * 4, v, op.mixed);
        }
    }
}

// Coalesced 1-simdgroup-per-token interact with simd_sum.
template <typename T>
static void dat2_interact_impl(
    device T* data, device const uint* packed, device const float* fp32_buf,
    constant Push& op, uint3 tg, uint tid
) {
    int sg_id = int(tid) >> 5;
    int lane = int(tid) & 31;
    int token = int(tg.x) * 4 + sg_id;
    if (token >= op.batch * op.h * op.w) return;
    int c = op.output_channels;
    int quads = c / 4;
    int at = token * c;
    int n = token / (op.h * op.w);
    float hidden[D2_SPATIAL_HIDDEN];
    #pragma clang loop unroll(full)
    for (int i = 0; i < D2_SPATIAL_HIDDEN; ++i) hidden[i] = 0.0f;
    for (int q = lane; q < quads; q += 32) {
        float4 u = load4(data, op.offsets.x + at + 4 * q);
        #pragma clang loop unroll(full)
        for (int i = 0; i < D2_SPATIAL_HIDDEN; ++i) {
            hidden[i] += dot(u, param4<true>(packed, op.weights.x, i * c + 4 * q));
        }
    }
    float map = param_f32(packed, op.weights.y, 2 * D2_SPATIAL_HIDDEN);
    #pragma clang loop unroll(full)
    for (int i = 0; i < D2_SPATIAL_HIDDEN; ++i) {
        float h = simd_sum(hidden[i]) + param_f32(packed, op.weights.y, i);
        map = fma(fast_gelu_f(h), param_f32(packed, op.weights.y, D2_SPATIAL_HIDDEN + i), map);
    }
    map = sigmoid_f(map);
    for (int q = lane; q < quads; q += 32) {
        float4 v = load4(data, op.offsets.x + at + 4 * q);
        float4 cm = *reinterpret_cast<device const float4*>(fp32_buf + op.offsets.z + n * c + 4 * q);
        float4 y = load4(data, op.offsets.y + at + 4 * q);
        store4(data, op.output_offset + at + 4 * q, fma(y, float4(map), v * cm), op.mixed);
    }
}

template <typename T>
static void dat2_gate_impl(device T* data, constant Push& op, uint tid) {
    int i = int(tid);
    if (i >= op.batch * op.h * op.w * (op.output_channels / 4)) return;
    float4 a = load4(data, op.offsets.x + 4 * i);
    float4 b = load4(data, op.offsets.y + 4 * i);
    store4(data, op.output_offset + 4 * i, a * b, op.mixed);
}

#define DEFINE_DAT2_ENTRY(SUFFIX, T, SGMAT, KV_SINGLE) \
kernel void dat2_window_attn_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    (void)rgb_in; (void)fp32_buf; \
    threadgroup T stage_k[D2_KEYS * 32]; \
    threadgroup T stage_v[(KV_SINGLE) ? 1 : (D2_KEYS * 32)]; \
    threadgroup float sg_s[4 * 512]; \
    dat2_window_attn_impl<T, SGMAT>(data, packed, op, tg, tid, sg_id, lane, stage_k, (KV_SINGLE) ? stage_k : stage_v, sg_s); \
} \
kernel void dat2_interact_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    (void)rgb_in; dat2_interact_impl<T>(data, packed, fp32_buf, op, tg, tid); \
} \
kernel void dat2_gate_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)packed; (void)rgb_in; (void)fp32_buf; dat2_gate_impl<T>(data, op, tid); \
}

DEFINE_DAT2_ENTRY(f16, half, simdgroup_half8x8, false)
DEFINE_DAT2_ENTRY(f32, float, simdgroup_float8x8, true)
