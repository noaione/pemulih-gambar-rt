#include "math.h"

// Shared NHWC token + upscale operations for FDAT and DAT2 Metal backends.
// Each attention head of 30 channels occupies 32 slots; slots 30 and 31 stay zero.
// Buffer convention:
//   buffer(0): activation arena (half or float)
//   buffer(1): packed weights (FP32 params for token ops)
//   buffer(2): auxiliary input FP32 (planar RGB for pack)
//   buffer(3): auxiliary FP32 buffer (row sums, channel map, gram sums, planar RGB output)
//   buffer(4): Push constants

constexpr constant int TOK_SPLITS = 128;
constexpr constant int TOK_PARTIAL = 1088;
constexpr constant int TOK_WINDOW_SIDE = 8;
constexpr constant float TOK_ATTN_SCALE = 0.18257418583505536f; // 30^-0.5

static inline float fast_gelu_f(float x) {
    float x2 = min(x * x, 100.0f);
    float z = clamp(x * (0.797704294f + x2 * (0.0368194288f - 0.000320606758f * x2)), -10.0f, 10.0f);
    return 0.5f * x * (1.0f + tanh(z));
}

static inline float4 fast_gelu4(float4 v) {
    return float4(fast_gelu_f(v.x), fast_gelu_f(v.y), fast_gelu_f(v.z), fast_gelu_f(v.w));
}

static inline float4 real_slots(int q) {
    return (q & 7) == 7 ? float4(1.0f, 1.0f, 0.0f, 0.0f) : float4(1.0f);
}

static inline int reflect_idx(int i, int extent) {
    if (i < extent || extent == 1) return min(i, extent - 1);
    int period = 2 * (extent - 1);
    i %= period;
    return i < extent ? i : period - i;
}

// ============================================================================
// Upscale / I/O ops
// ============================================================================

template <typename T>
static void tok_pack_impl(
    device T* data, device const uint* packed, device const float* rgb_in,
    constant Push& op, uint tid
) {
    int quads = op.output_channels / 4;
    int i = int(tid);
    if (i >= op.batch * op.h * op.w * quads) return;
    int pixel = i / quads;
    int first = (i % quads) * 4;
    int s = op.kernel_size;
    int cell = s * s;
    int n = pixel / (op.h * op.w);
    int y = (pixel / op.w) % op.h;
    int x = pixel % op.w;
    float4 v = float4(0.0f);
    for (int k = 0; k < 4; ++k) {
        int c = (first + k) / cell;
        int part = (first + k) % cell;
        if (c >= 3) break;
        int sy = reflect_idx(y * s + part / s, op.input_h);
        int sx = reflect_idx(x * s + part % s, op.input_w);
        float px = rgb_in[op.offsets.x + ((n * 3 + c) * op.input_h + sy) * op.input_w + sx];
        if (op.weights.x >= 0) px -= param_f32(packed, op.weights.x, c);
        v[k] = px;
    }
    store4(data, op.output_offset + i * 4, v, op.mixed);
}

template <typename T>
static void tok_unpack_impl(
    device const T* data, device const uint* packed, device float* fp32_buf,
    constant Push& op, uint tid
) {
    int area = op.h * op.w;
    int i = int(tid);
    if (i >= op.batch * 3 * area) return;
    int x = i % op.w;
    int y = (i / op.w) % op.h;
    int c = (i / area) % 3;
    int n = i / (3 * area);
    int s = op.kernel_size;
    int pixel = (n * op.input_h + y / s) * op.input_w + x / s;
    float v = load_act(data, op.offsets.x + pixel * op.channels.x + (c * s + y % s) * s + x % s);
    if (op.weights.x >= 0) v += param_f32(packed, op.weights.x, c);
    fp32_buf[op.output_offset + i] = v;
}

template <typename T>
static void tok_shuffle_impl(device T* data, constant Push& op, uint tid) {
    int quads = op.output_channels / 4;
    int i = int(tid);
    if (i >= op.batch * op.h * op.w * quads) return;
    int pixel = i / quads;
    int c = (i % quads) * 4;
    int n = pixel / (op.h * op.w);
    int y = (pixel / op.w) % op.h;
    int x = pixel % op.w;
    int cell = op.offsets.x + ((n * op.input_h + y / 2) * op.input_w + x / 2) * op.channels.x;
    int sub = (y & 1) * 2 + (x & 1);
    float4 v;
    for (int k = 0; k < 4; ++k) v[k] = load_act(data, cell + (c + k) * 4 + sub);
    store4(data, op.output_offset + i * 4, v, op.mixed);
}

template <typename T>
static void tok_gelu_impl(device T* data, constant Push& op, uint tid) {
    int quads = op.output_channels / 4;
    int i = int(tid);
    if (i >= op.batch * op.h * op.w * quads) return;
    int pixel = i / quads;
    int c = (i % quads) * 4;
    float4 v = load4(data, op.offsets.x + pixel * op.channels.x + c);
    store4(data, op.output_offset + i * 4, fast_gelu4(v), op.mixed);
}

template <typename T>
static void tok_leaky_impl(device T* data, constant Push& op, uint tid) {
    int quads = op.output_channels / 4;
    int i = int(tid);
    if (i >= op.batch * op.h * op.w * quads) return;
    int pixel = i / quads;
    int c = (i % quads) * 4;
    float slope = as_type<float>(op.scratch);
    float4 v = load4(data, op.offsets.x + pixel * op.channels.x + c);
    v = select(v, v * slope, v < 0.0f);
    store4(data, op.output_offset + i * 4, v, op.mixed);
}

template <typename T>
static void tok_add_scaled_impl(device T* data, constant Push& op, uint tid) {
    int quads = op.output_channels / 4;
    int i = int(tid);
    if (i >= op.batch * op.h * op.w * quads) return;
    int pixel = i / quads;
    int c = (i % quads) * 4;
    float scale = as_type<float>(op.scratch);
    float4 a = load4(data, op.offsets.x + pixel * op.channels.x + c);
    float4 b = load4(data, op.offsets.y + pixel * op.channels.y + c);
    store4(data, op.output_offset + i * 4, fma(a, float4(scale), b), op.mixed);
}

// ============================================================================
// Token ops (1 simdgroup / token for LayerNorm, coalesced float4 everywhere)
// ============================================================================

template <typename T>
static void tok_norm_impl(
    device T* data, device const uint* packed, constant Push& op,
    uint3 tg, uint tid
) {
    int sg_id = int(tid) >> 5;
    int lane = int(tid) & 31;
    int token = int(tg.x) * 4 + sg_id;
    int total = op.batch * op.h * op.w;
    if (token >= total) return;

    int c = op.output_channels;
    int quads = c / 4;
    float inv_n = 1.0f / float((c / 32) * 30);
    int in_base = op.offsets.x + token * c;
    int out_base = op.output_offset + token * c;
    float eps = as_type<float>(op.scratch);

    float local_sum = 0.0f;
    for (int q = lane; q < quads; q += 32) {
        float4 v = load4(data, in_base + 4 * q) * real_slots(q);
        local_sum += v.x + v.y + v.z + v.w;
    }
    float mean = simd_sum(local_sum) * inv_n;

    float local_sq = 0.0f;
    for (int q = lane; q < quads; q += 32) {
        float4 v = (load4(data, in_base + 4 * q) - mean) * real_slots(q);
        local_sq += dot(v, v);
    }
    float scale = rsqrt(simd_sum(local_sq) * inv_n + eps);

    for (int q = lane; q < quads; q += 32) {
        float4 v = (load4(data, in_base + 4 * q) - mean) * scale;
        float4 g = param4<true>(packed, op.weights.x, 4 * q);
        float4 b = param4<true>(packed, op.weights.y, 4 * q);
        store4(data, out_base + 4 * q, fma(v, g, b) * real_slots(q), op.mixed);
    }
}

template <typename T>
static void tok_depthwise_impl(
    device T* data, device const uint* packed, constant Push& op, uint tid
) {
    int c = op.output_channels;
    int quads = c / 4;
    int i = int(tid);
    if (i >= op.batch * op.h * op.w * quads) return;
    int token = i / quads;
    int q = i % quads;
    int hw = op.h * op.w;
    int n = token / hw;
    int y = (token / op.w) % op.h;
    int x = token % op.w;
    float4 v = op.weights.y >= 0 ? param4<true>(packed, op.weights.y, 4 * q) : float4(0.0f);
    #pragma clang loop unroll(full)
    for (int tap = 0; tap < 9; ++tap) {
        int sy = y + tap / 3 - 1;
        int sx = x + tap % 3 - 1;
        if (sy >= 0 && sy < op.h && sx >= 0 && sx < op.w) {
            float4 in_v = load4(data, op.offsets.x + ((n * op.h + sy) * op.w + sx) * c + 4 * q);
            float4 w_v = param4<true>(packed, op.weights.x, (tap * quads + q) * 4);
            v = fma(in_v, w_v, v);
        }
    }
    store4(data, op.output_offset + i * 4, op.kernel_size == 1 ? fast_gelu4(v) : v, op.mixed);
}

template <typename T>
static void tok_row_sum_impl(
    device const T* data, device float* fp32_buf, constant Push& op, uint tid
) {
    int c = op.output_channels;
    int quads = c / 4;
    int i = int(tid);
    if (i >= op.batch * op.h * quads) return;
    int row = i / quads;
    int q = i % quads;
    float4 v = float4(0.0f);
    int base = op.offsets.x + row * op.input_w * c + 4 * q;
    for (int x = 0; x < op.input_w; ++x) {
        v += load4(data, base + x * c);
    }
    *reinterpret_cast<device float4*>(fp32_buf + op.output_offset + i * 4) = v;
}

static void tok_channel_map_impl(
    device const uint* packed, device float* fp32_buf, constant Push& op,
    uint3 tg, uint tid, threadgroup float4* stage_a, threadgroup float4* stage_b
) {
    int n = int(tg.x);
    if (n >= op.batch) return;
    int c = op.output_channels;
    int quads = c / 4;
    int wide = op.weights.z;
    int me = int(tid);
    float inv_px = 1.0f / float(op.scratch);

    for (int q = me; q < quads; q += 64) {
        float4 v = float4(0.0f);
        for (int y = 0; y < op.input_h; ++y) {
            v += *reinterpret_cast<device const float4*>(
                fp32_buf + op.offsets.x + (n * op.input_h + y) * c + 4 * q
            );
        }
        v *= inv_px;
        if (q == 7) v.z = 1.0f;
        stage_a[q] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = me; q < wide; q += 64) {
        float4 v = float4(0.0f);
        for (int k = 0; k < 4; ++k) {
            int row = 4 * q + k;
            if (row >= op.kernel_size) break;
            float s = 0.0f;
            for (int i = 0; i < quads; ++i) {
                s += dot(param4<true>(packed, op.weights.x, (row * quads + i) * 4), stage_a[i]);
            }
            v[k] = s;
        }
        stage_b[q] = fast_gelu4(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = me; i < c; i += 64) {
        float v = 0.0f;
        for (int q = 0; q < wide; ++q) {
            v += dot(param4<true>(packed, op.weights.y, (i * wide + q) * 4), stage_b[q]);
        }
        fp32_buf[op.output_offset + n * c + i] = sigmoid_f(v);
    }
}

template <typename T>
static void tok_gram_impl(
    device const T* data, device float* fp32_buf, constant Push& op, uint3 tg, uint tid
) {
    int group = int(tg.x);
    int heads = op.channels.x / 32;
    int split = group % TOK_SPLITS;
    int head = (group / TOK_SPLITS) % heads;
    int n = group / (TOK_SPLITS * heads);
    if (n >= op.batch) return;
    int area = op.input_h * op.input_w;
    int start = split * (area / TOK_SPLITS) + (split * (area % TOK_SPLITS)) / TOK_SPLITS;
    int end = (split + 1) * (area / TOK_SPLITS) + ((split + 1) * (area % TOK_SPLITS)) / TOK_SPLITS;
    int to = op.output_offset + ((n * heads + head) * TOK_SPLITS + split) * TOK_PARTIAL;
    int stride = op.channels.x;
    int img_off = n * area * stride + head * 32;

    for (int i = int(tid); i < 256 + 16; i += 64) {
        int row = i >> 3;
        int quad = i & 7;
        float4 sum = float4(0.0f);
        for (int t = start; t < end; ++t) {
            int at = img_off + t * stride;
            if (row == 31 && op.offsets.z >= 0) {
                sum += load4(data, op.offsets.z + at + 4 * quad);
            } else if (row < 32) {
                float qv = load_act(data, op.offsets.x + at + row);
                sum = fma(float4(qv), load4(data, op.offsets.y + at + 4 * quad), sum);
            } else {
                int src = row == 32 ? op.offsets.x : op.offsets.y;
                float4 v = load4(data, src + at + 4 * quad);
                sum = fma(v, v, sum);
            }
        }
        *reinterpret_cast<device float4*>(fp32_buf + to + i * 4) = sum;
    }
}

template <typename T>
static void tok_softmax_impl(
    device T* data, device const uint* packed, device float* fp32_buf,
    constant Push& op, uint3 tg, uint tid, threadgroup float4* stage_a
) {
    int group = int(tg.x);
    int heads = op.kernel_size;
    if (group >= op.batch * heads) return;
    int i = int(tid);
    int from = op.offsets.x + group * TOK_SPLITS * TOK_PARTIAL;
    for (int q = i; q < TOK_PARTIAL / 4; q += 64) {
        float4 sum = float4(0.0f);
        for (int s = 0; s < TOK_SPLITS; ++s) {
            sum += *reinterpret_cast<device const float4*>(fp32_buf + from + s * TOK_PARTIAL + q * 4);
        }
        stage_a[q] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= 32) return;

    float4 g[8];
    float qn = max(sqrt(stage_a[256 + (i >> 2)][i & 3]), 1e-12f);
    float temperature = param_f32(packed, op.weights.x, group % heads);
    float top = -1e30f;
    #pragma clang loop unroll(full)
    for (int q = 0; q < 8; ++q) {
        float4 kn = max(sqrt(stage_a[264 + q]), float4(1e-12f));
        g[q] = stage_a[i * 8 + q] * (temperature / qn) / kn;
        if (q == 7) g[q].zw = float2(-1e30f);
        top = max(top, max(max(g[q].x, g[q].y), max(g[q].z, g[q].w)));
    }
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (int q = 0; q < 8; ++q) {
        g[q] = exp(g[q] - top) * real_slots(q);
        sum += g[q].x + g[q].y + g[q].z + g[q].w;
    }
    float inv_sum = 1.0f / sum;
    float mapped = 0.0f;
    #pragma clang loop unroll(full)
    for (int q = 0; q < 8; ++q) {
        g[q] = i < 30 ? (g[q] * inv_sum) : float4(0.0f);
        mapped += dot(g[q], stage_a[31 * 8 + q]);
        store4(data, op.output_offset + (group * 32 + i) * 32 + 4 * q, g[q], op.mixed);
    }
    if (op.offsets.w >= 0) {
        fp32_buf[op.offsets.w + group * 32 + i] = mapped;
    }
}

template <typename T>
static void tok_apply_impl(device T* data, constant Push& op, uint tid) {
    int c = op.output_channels;
    int quads = c / 4;
    int i = int(tid);
    if (i >= op.batch * op.h * op.w * quads) return;
    int token = i / quads;
    int q = i % quads;
    int head = q >> 3;
    int heads = quads >> 3;
    int n = token / (op.h * op.w);
    int attn = op.offsets.y + (n * heads + head) * 1024 + (q & 7) * 128;
    int v_base = op.offsets.x + token * c + head * 32;
    float4 v = float4(0.0f);
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        float4 value = load4(data, v_base + 4 * j);
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            v[k] += dot(load4(data, attn + k * 32 + 4 * j), value);
        }
    }
    store4(data, op.output_offset + i * 4, v, op.mixed);
}

template <typename T, bool ChannelMode>
static void tok_interact_impl(
    device T* data, device const uint* packed, device const float* fp32_buf,
    constant Push& op, uint tid
) {
    int token = int(tid);
    if (token >= op.batch * op.h * op.w) return;
    int c = op.output_channels;
    int at = token * c;
    int n = token / (op.h * op.w);
    float map = 0.0f;
    if constexpr (ChannelMode) {
        for (int q = 0; q < c / 4; ++q) {
            map += dot(load4(data, op.offsets.y + at + 4 * q), param4<true>(packed, op.weights.x, 4 * q));
        }
        map = sigmoid_f(map);
    }
    for (int q = 0; q < c / 4; ++q) {
        float4 p = load4(data, op.offsets.y + at + 4 * q);
        float4 side = load4(data, op.offsets.z + at + 4 * q);
        if constexpr (ChannelMode) {
            side *= map;
        } else {
            float4 cm = *reinterpret_cast<device const float4*>(fp32_buf + op.offsets.w + n * c + 4 * q);
            p *= cm;
        }
        float4 x = load4(data, op.offsets.x + at + 4 * q);
        store4(data, op.output_offset + at + 4 * q, x + p + side, op.mixed);
    }
}

template <typename T>
static void fdat_window_attn_impl(
    device T* data, device const uint* packed, constant Push& op,
    uint3 tg, uint tid, threadgroup T* stage_k_raw, threadgroup T* stage_v_raw
) {
    int group = int(tg.x);
    int heads = op.output_channels / 32;
    int head = group % heads;
    int window = group / heads;
    int cols = (op.w + TOK_WINDOW_SIDE - 1) / TOK_WINDOW_SIDE;
    int rows = (op.h + TOK_WINDOW_SIDE - 1) / TOK_WINDOW_SIDE;
    int n = window / (cols * rows);
    if (n >= op.batch) return;
    int ox = (window % cols) * TOK_WINDOW_SIDE;
    int oy = ((window / cols) % rows) * TOK_WINDOW_SIDE;
    int query = int(tid);

    for (int i = query; i < 512; i += 64) {
        int slot_t = i >> 3;
        int ax = ox + (slot_t & 7);
        int ay = oy + (slot_t >> 3);
        bool valid = ax < op.w && ay < op.h;
        int tok = ((n * op.h + ay) * op.w + ax) * op.output_channels + head * 32 + (i & 7) * 4;
        float4 kv = valid ? load4(data, op.offsets.y + tok) : float4(0.0f);
        float4 vv = valid ? load4(data, op.offsets.z + tok) : float4(0.0f);
        if constexpr (is_same_v<T, half>) {
            *reinterpret_cast<threadgroup half4*>(stage_k_raw + i * 4) = half4(kv);
            *reinterpret_cast<threadgroup half4*>(stage_v_raw + i * 4) = half4(vv);
        } else {
            *reinterpret_cast<threadgroup float4*>(stage_k_raw + i * 4) = kv;
            *reinterpret_cast<threadgroup float4*>(stage_v_raw + i * 4) = vv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int qx = ox + (query & 7);
    int qy = oy + (query >> 3);
    if (qx >= op.w || qy >= op.h) return;
    int tok = ((n * op.h + qy) * op.w + qx) * op.output_channels + head * 32;
    float4 q[8], acc[8];
    #pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        q[k] = load4(data, op.offsets.x + tok + 4 * k);
        acc[k] = float4(0.0f);
    }
    int bias_base = (head * 64 + query) * 64;
    float top = -1e30f;
    float total = 0.0f;
    for (int j = 0; j < 64; ++j) {
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            float4 kv = is_same_v<T, half>
                ? float4(*reinterpret_cast<threadgroup const half4*>(stage_k_raw + (j * 8 + k) * 4))
                : *reinterpret_cast<threadgroup const float4*>(stage_k_raw + (j * 8 + k) * 4);
            s += dot(q[k], kv);
        }
        s = fma(s, TOK_ATTN_SCALE, param_f32(packed, op.weights.x, bias_base + j));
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
    float inv = 1.0f / total;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        store4(data, op.output_offset + tok + 4 * k, acc[k] * inv, op.mixed);
    }
}

// ============================================================================
// Entry points (FP16 / FP32)
// ============================================================================

#define DEFINE_TOK_ENTRY(SUFFIX, T) \
kernel void token_pack_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)fp32_buf; tok_pack_impl<T>(data, packed, rgb_in, op, tid); \
} \
kernel void token_unpack_##SUFFIX( \
    device const T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)rgb_in; tok_unpack_impl<T>(data, packed, fp32_buf, op, tid); \
} \
kernel void token_shuffle_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)packed; (void)rgb_in; (void)fp32_buf; tok_shuffle_impl<T>(data, op, tid); \
} \
kernel void token_gelu_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)packed; (void)rgb_in; (void)fp32_buf; tok_gelu_impl<T>(data, op, tid); \
} \
kernel void token_leaky_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)packed; (void)rgb_in; (void)fp32_buf; tok_leaky_impl<T>(data, op, tid); \
} \
kernel void token_add_scaled_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)packed; (void)rgb_in; (void)fp32_buf; tok_add_scaled_impl<T>(data, op, tid); \
} \
kernel void token_norm_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    (void)rgb_in; (void)fp32_buf; tok_norm_impl<T>(data, packed, op, tg, tid); \
} \
kernel void token_depthwise_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)rgb_in; (void)fp32_buf; tok_depthwise_impl<T>(data, packed, op, tid); \
} \
kernel void token_row_sum_##SUFFIX( \
    device const T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)packed; (void)rgb_in; tok_row_sum_impl<T>(data, fp32_buf, op, tid); \
} \
kernel void token_gram_##SUFFIX( \
    device const T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    (void)packed; (void)rgb_in; tok_gram_impl<T>(data, fp32_buf, op, tg, tid); \
} \
kernel void token_softmax_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    (void)rgb_in; threadgroup float4 stage_a[272]; \
    tok_softmax_impl<T>(data, packed, fp32_buf, op, tg, tid, stage_a); \
} \
kernel void token_apply_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)packed; (void)rgb_in; (void)fp32_buf; tok_apply_impl<T>(data, op, tid); \
} \
kernel void token_interact_spatial_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)rgb_in; tok_interact_impl<T, false>(data, packed, fp32_buf, op, tid); \
} \
kernel void token_interact_channel_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint tid [[thread_position_in_grid]]) { \
    (void)rgb_in; tok_interact_impl<T, true>(data, packed, fp32_buf, op, tid); \
} \
kernel void fdat_window_attn_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    (void)rgb_in; (void)fp32_buf; \
    threadgroup T stage_k[512 * 4]; \
    threadgroup T stage_v[512 * 4]; \
    fdat_window_attn_impl<T>(data, packed, op, tg, tid, stage_k, stage_v); \
}

DEFINE_TOK_ENTRY(f16, half)
DEFINE_TOK_ENTRY(f32, float)

kernel void token_channel_map(
    device const uint* packed [[buffer(1)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float4 stage_a[64];
    threadgroup float4 stage_b[64];
    tok_channel_map_impl(packed, fp32_buf, op, tg, tid, stage_a, stage_b);
}
