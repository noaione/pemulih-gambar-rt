#include "../common/math.h"

// DAT2-specific Metal compute kernels (window attention 8x32/32x8, interact, gate).
// Matches crates/pemulih-gambar-vulkan/shaders/dat2/ops.comp + windows.glsl.

constexpr constant int D2_TOKENS = 256;
constexpr constant int D2_SIDE = 32;
constexpr constant int D2_KEYS = 64;
constexpr constant int D2_SPATIAL_HIDDEN = 11;
constexpr constant float D2_ATTN_SCALE = 0.18257418583505536f; // 30^-0.5
constexpr constant float D2_MASKED = -100.0f;

static inline float d2_fast_gelu(float x) {
    float x2 = min(x * x, 100.0f);
    float z = clamp(x * (0.797704294f + x2 * (0.0368194288f - 0.000320606758f * x2)), -10.0f, 10.0f);
    return 0.5f * x * (1.0f + tanh(z));
}

template <typename T>
static void dat2_window_attn_impl(
    device T* data, device const uint* packed, constant Push& op,
    uint3 tg, uint tid, threadgroup T* stage_k_raw, threadgroup T* stage_v_raw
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

    int me = int(tid);
    int query = (group % PARTS) * 64 + me;
    int qcx = query % win_x;
    int qcy = query / win_x;
    int qpx = ox + qcx + shift_x;
    int qpy = oy + qcy + shift_y;
    if (qpx >= pad_x) qpx -= pad_x;
    if (qpy >= pad_y) qpy -= pad_y;
    bool ok = qpx < op.w && qpy < op.h;
    int q_tok = ((batch * op.h + qpy) * op.w + qpx) * op.output_channels + head * 32;

    int qrx = int(ox + qcx >= pad_x - win_x) + int(ox + qcx >= pad_x - (win_x >> 1));
    int qry = int(oy + qcy >= pad_y - win_y) + int(oy + qcy >= pad_y - (win_y >> 1));

    float4 q[8], acc[8];
    #pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        q[k] = ok ? load4(data, op.offsets.x + q_tok + 4 * k) : float4(0.0f);
        acc[k] = float4(0.0f);
    }

    float top = -1e30f;
    float total = 0.0f;
    int bias_w = 2 * win_x - 1;
    for (int start = 0; start < D2_TOKENS; start += D2_KEYS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = me; i < D2_KEYS * 8; i += 64) {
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
            float4 vv = valid ? load4(data, op.offsets.z + k_tok) : float4(0.0f);
            if constexpr (is_same_v<T, half>) {
                *reinterpret_cast<threadgroup half4*>(stage_k_raw + i * 4) = half4(kv);
                *reinterpret_cast<threadgroup half4*>(stage_v_raw + i * 4) = half4(vv);
            } else {
                *reinterpret_cast<threadgroup float4*>(stage_k_raw + i * 4) = kv;
                *reinterpret_cast<threadgroup float4*>(stage_v_raw + i * 4) = vv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < D2_KEYS; ++j) {
            int st = start + j;
            int kcx = st % win_x;
            int kcy = st / win_x;
            float s = 0.0f;
            #pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                float4 kv = is_same_v<T, half>
                    ? float4(*reinterpret_cast<threadgroup const half4*>(stage_k_raw + (j * 8 + k) * 4))
                    : *reinterpret_cast<threadgroup const float4*>(stage_k_raw + (j * 8 + k) * 4);
                s += dot(q[k], kv);
            }
            int bias_entry = (qcy - kcy + win_y - 1) * bias_w + (qcx - kcx + win_x - 1);
            s = fma(s, D2_ATTN_SCALE, param_f32(packed, op.weights.x, bias_entry * 3 + (head % 3)));
            if (op.scratch != 0) {
                int krx = int(ox + kcx >= pad_x - win_x) + int(ox + kcx >= pad_x - (win_x >> 1));
                int kry = int(oy + kcy >= pad_y - win_y) + int(oy + kcy >= pad_y - (win_y >> 1));
                if (qrx != krx || qry != kry) s += D2_MASKED;
            }
            float next = max(top, s);
            float scale = exp(top - next);
            float p = exp(s - next);
            top = next;
            total = fma(total, scale, p);
            #pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                float4 vv = is_same_v<T, half>
                    ? float4(*reinterpret_cast<threadgroup const half4*>(stage_v_raw + (j * 8 + k) * 4))
                    : *reinterpret_cast<threadgroup const float4*>(stage_v_raw + (j * 8 + k) * 4);
                acc[k] = fma(acc[k], float4(scale), p * vv);
            }
        }
    }
    if (!ok) return;
    float inv = 1.0f / total;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        store4(data, op.output_offset + q_tok + 4 * k, acc[k] * inv, op.mixed);
    }
}

template <typename T>
static void dat2_interact_impl(
    device T* data, device const uint* packed, device const float* fp32_buf,
    constant Push& op, uint tid
) {
    int token = int(tid);
    if (token >= op.batch * op.h * op.w) return;
    int c = op.output_channels;
    int at = token * c;
    int n = token / (op.h * op.w);
    float hidden[D2_SPATIAL_HIDDEN];
    #pragma clang loop unroll(full)
    for (int i = 0; i < D2_SPATIAL_HIDDEN; ++i) hidden[i] = 0.0f;
    for (int q = 0; q < c / 4; ++q) {
        float4 u = load4(data, op.offsets.x + at + 4 * q);
        #pragma clang loop unroll(full)
        for (int i = 0; i < D2_SPATIAL_HIDDEN; ++i) {
            hidden[i] += dot(u, param4<true>(packed, op.weights.x, i * c + 4 * q));
        }
    }
    float map = param_f32(packed, op.weights.y, 2 * D2_SPATIAL_HIDDEN);
    #pragma clang loop unroll(full)
    for (int i = 0; i < D2_SPATIAL_HIDDEN; ++i) {
        float h = hidden[i] + param_f32(packed, op.weights.y, i);
        map = fma(d2_fast_gelu(h), param_f32(packed, op.weights.y, D2_SPATIAL_HIDDEN + i), map);
    }
    map = sigmoid_f(map);
    for (int q = 0; q < c / 4; ++q) {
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

#define DEFINE_DAT2_ENTRY(SUFFIX, T) \
kernel void dat2_window_attn_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    (void)rgb_in; (void)fp32_buf; \
    threadgroup T stage_k[D2_KEYS * 8 * 4]; \
    threadgroup T stage_v[D2_KEYS * 8 * 4]; \
    dat2_window_attn_impl<T>(data, packed, op, tg, tid, stage_k, stage_v); \
} \
kernel void dat2_interact_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)rgb_in; dat2_interact_impl<T>(data, packed, fp32_buf, op, tid); \
} \
kernel void dat2_gate_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)packed; (void)rgb_in; (void)fp32_buf; dat2_gate_impl<T>(data, op, tid); \
}

DEFINE_DAT2_ENTRY(f16, half)
DEFINE_DAT2_ENTRY(f32, float)
