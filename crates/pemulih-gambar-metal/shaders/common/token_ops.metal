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

// Coalesced spatial-halo depthwise 3x3 with 4-row vertical reuse per thread (loads 6x3 vs 4x9).
// Tile: TW=16 x TH=8 px x QT=8 quads (32 ch = 64B FP16 / 128B FP32). 256 thr = (q=0..7, tx=0..15, ty0=0|4).
// TG mem (FP16): 10*18*8 quads = 11.52 KB (< 16 KB). FP32: TW=16, TH=8, QT=4 = 5.76 KB*2 = 11.52 KB.
// Optional fused elementwise multiply when op.offsets.y >= 0 (replaces dat2_gate).
template <typename T, int QT>
static void tok_depthwise_impl(
    device T* data, device const uint* packed, constant Push& op,
    uint3 tg, uint tid, threadgroup T* stage_raw
) {
    constexpr int TW = 16, TH = 8, SW = 18, SH = 10;
    constexpr int TX_PER_ROW = TW;
    constexpr int ROW_STRIDE = QT * TX_PER_ROW;
    int c = op.output_channels;
    int quads = c / 4;
    int x0 = int(tg.x) * TW;
    int y0 = int(tg.y) * TH;
    int z = int(tg.z);
    int q_groups = quads / QT;
    int q0 = (z % q_groups) * QT;
    int n = z / q_groups;
    int img_base = op.offsets.x + n * op.h * op.w * c + q0 * 4;
    int out_base = op.output_offset + n * op.h * op.w * c + q0 * 4;
    bool has_mul = op.offsets.y >= 0;
    int mul_base = has_mul ? (op.offsets.y + n * op.h * op.w * c + q0 * 4) : 0;

    for (int i = int(tid); i < SH * SW * QT; i += 256) {
        int q = i & (QT - 1);
        int p = i / QT;
        int sy = y0 + (p / SW) - 1;
        int sx = x0 + (p % SW) - 1;
        float4 v = float4(0.0f);
        if (sy >= 0 && sy < op.h && sx >= 0 && sx < op.w) {
            v = load4(data, img_base + (sy * op.w + sx) * c + q * 4);
        }
        if constexpr (is_same_v<T, half>) {
            *reinterpret_cast<threadgroup half4*>(stage_raw + i * 4) = half4(v);
        } else {
            *reinterpret_cast<threadgroup float4*>(stage_raw + i * 4) = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int q = int(tid) & (QT - 1);
    int tx = (int(tid) / QT) & (TX_PER_ROW - 1);
    int ty_blk = int(tid) / ROW_STRIDE; // 0..1 (FP16) or 0..3 (FP32)
    constexpr int ROWS_PER_THR = is_same_v<T, half> ? 4 : 2;
    int ty0 = ty_blk * ROWS_PER_THR;
    int x = x0 + tx;
    if (x >= op.w) return;

    int fq = q0 + q;
    float4 bias = op.weights.y >= 0 ? param4<true>(packed, op.weights.y, fq * 4) : float4(0.0f);
    float4 w[9];
    #pragma clang loop unroll(full)
    for (int tap = 0; tap < 9; ++tap) {
        w[tap] = param4<true>(packed, op.weights.x, (tap * quads + fq) * 4);
    }

    float4 acc[ROWS_PER_THR];
    #pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_PER_THR; ++r) acc[r] = bias;

    #pragma clang loop unroll(full)
    for (int sy = 0; sy < ROWS_PER_THR + 2; ++sy) {
        #pragma clang loop unroll(full)
        for (int kx = 0; kx < 3; ++kx) {
            int idx = ((ty0 + sy) * SW + (tx + kx)) * QT + q;
            float4 sv = is_same_v<T, half>
                ? float4(*reinterpret_cast<threadgroup const half4*>(stage_raw + idx * 4))
                : *reinterpret_cast<threadgroup const float4*>(stage_raw + idx * 4);
            #pragma clang loop unroll(full)
            for (int r = 0; r < ROWS_PER_THR; ++r) {
                int ky = sy - r;
                if (ky >= 0 && ky < 3) {
                    acc[r] = fma(sv, w[ky * 3 + kx], acc[r]);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_PER_THR; ++r) {
        int y = y0 + ty0 + r;
        if (y < op.h) {
            float4 v = op.kernel_size == 1 ? fast_gelu4(acc[r]) : acc[r];
            int off = (y * op.w + x) * c + q * 4;
            if (has_mul) v *= load4(data, mul_base + off);
            store4(data, out_base + off, v, op.mixed);
        }
    }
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

// Simdgroup-accelerated channel Gram matrix: 128 threads (4 SGs, 2x2 covering 32x32).
// Computes Q^T @ K with hardware simdgroup_multiply_accumulate while staging Q, K once.
template <typename T, typename SGMat>
static void tok_gram_impl(
    device const T* data, device float* fp32_buf, constant Push& op,
    uint3 tg, uint tid, uint sg_id,
    threadgroup T* s_q, threadgroup T* s_k, threadgroup float4* s_acc
) {
    constexpr int TK = 16;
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
    bool has_v = op.offsets.z >= 0;

    int sg_r = int(sg_id >> 1) * 16;
    int sg_c = int(sg_id & 1) * 16;

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (int mi = 0; mi < 2; ++mi) {
        #pragma clang loop unroll(full)
        for (int ni = 0; ni < 2; ++ni) acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    int load_r = int(tid) >> 3;     // 0..15
    int load_q = int(tid) & 7;      // 0..7 (x4 channels = 0..31)
    float4 q2 = float4(0.0f);
    float4 k2 = float4(0.0f);
    float4 vs = float4(0.0f);

    for (int t0 = start; t0 < end; t0 += TK) {
        int t = t0 + load_r;
        float4 qv = float4(0.0f);
        float4 kv = float4(0.0f);
        if (t < end) {
            int at = img_off + t * stride + load_q * 4;
            qv = load4(data, op.offsets.x + at);
            kv = load4(data, op.offsets.y + at);
            q2 = fma(qv, qv, q2);
            k2 = fma(kv, kv, k2);
            if (has_v) vs += load4(data, op.offsets.z + at);
        }
        int sidx = load_r * 32 + load_q * 4;
        if constexpr (is_same_v<T, half>) {
            *reinterpret_cast<threadgroup half4*>(s_q + sidx) = half4(qv);
            *reinterpret_cast<threadgroup half4*>(s_k + sidx) = half4(kv);
        } else {
            *reinterpret_cast<threadgroup float4*>(s_q + sidx) = qv;
            *reinterpret_cast<threadgroup float4*>(s_k + sidx) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int kk = 0; kk < TK; kk += 8) {
            SGMat qm[2], km[2];
            simdgroup_load(qm[0], s_q + kk * 32 + sg_r, 32, ulong2(0, 0), true);
            simdgroup_load(qm[1], s_q + kk * 32 + sg_r + 8, 32, ulong2(0, 0), true);
            simdgroup_load(km[0], s_k + kk * 32 + sg_c, 32, ulong2(0, 0), false);
            simdgroup_load(km[1], s_k + kk * 32 + sg_c + 8, 32, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(acc[0][0], qm[0], km[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], qm[0], km[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], qm[1], km[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], qm[1], km[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int mi = 0; mi < 2; ++mi) {
        #pragma clang loop unroll(full)
        for (int ni = 0; ni < 2; ++ni) {
            simdgroup_store(acc[mi][ni], fp32_buf + to + (sg_r + mi * 8) * 32 + sg_c + ni * 8, 32, ulong2(0, 0), false);
        }
    }

    // Reduce q2, k2, and optional V_sum across the 16 row lanes into 8 quads.
    s_acc[load_r * 8 + load_q] = q2;
    s_acc[128 + load_r * 8 + load_q] = k2;
    if (has_v) s_acc[256 + load_r * 8 + load_q] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < 8) {
        int q = int(tid);
        float4 sq = float4(0.0f), sk = float4(0.0f), sv = float4(0.0f);
        #pragma clang loop unroll(full)
        for (int r = 0; r < 16; ++r) {
            sq += s_acc[r * 8 + q];
            sk += s_acc[128 + r * 8 + q];
            if (has_v) sv += s_acc[256 + r * 8 + q];
        }
        *reinterpret_cast<device float4*>(fp32_buf + to + 32 * 32 + q * 4) = sq;
        *reinterpret_cast<device float4*>(fp32_buf + to + 33 * 32 + q * 4) = sk;
        if (has_v) {
            *reinterpret_cast<device float4*>(fp32_buf + to + 31 * 32 + q * 4) = sv;
        }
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

// Coalesced interact: spatial runs 1 thread/quad; channel runs 1 simdgroup (32 thr)/token with simd_sum.
template <typename T>
static void tok_interact_spatial_impl(
    device T* data, device const float* fp32_buf, constant Push& op, uint tid
) {
    int c = op.output_channels;
    int quads = c / 4;
    int i = int(tid);
    if (i >= op.batch * op.h * op.w * quads) return;
    int token = i / quads;
    int q = i % quads;
    int n = token / (op.h * op.w);
    int at = i * 4;
    float4 p = load4(data, op.offsets.y + at);
    float4 side = load4(data, op.offsets.z + at);
    float4 cm = *reinterpret_cast<device const float4*>(fp32_buf + op.offsets.w + n * c + 4 * q);
    float4 x = load4(data, op.offsets.x + at);
    store4(data, op.output_offset + at, fma(p, cm, x + side), op.mixed);
}

template <typename T>
static void tok_interact_channel_impl(
    device T* data, device const uint* packed, constant Push& op, uint3 tg, uint tid
) {
    int sg_id = int(tid) >> 5;
    int lane = int(tid) & 31;
    int token = int(tg.x) * 4 + sg_id;
    if (token >= op.batch * op.h * op.w) return;
    int c = op.output_channels;
    int quads = c / 4;
    int at = token * c;
    float local_dot = 0.0f;
    for (int q = lane; q < quads; q += 32) {
        local_dot += dot(load4(data, op.offsets.y + at + 4 * q), param4<true>(packed, op.weights.x, 4 * q));
    }
    float map = sigmoid_f(simd_sum(local_dot));
    for (int q = lane; q < quads; q += 32) {
        float4 p = load4(data, op.offsets.y + at + 4 * q);
        float4 side = load4(data, op.offsets.z + at + 4 * q);
        float4 x = load4(data, op.offsets.x + at + 4 * q);
        store4(data, op.output_offset + at + 4 * q, fma(side, float4(map), x + p), op.mixed);
    }
}

// FlashAttention-style simdgroup_matrix 8x8 window attention (64 tokens x 32 dims).
// 128 threads (4 SGs), each SG computes 16 queries x 32 dims over 64 keys in 2 chunks of 32.
// TG mem: 12.0 KB total in BOTH FP16 and FP32 (cleanly under 16 KB occupancy cliff).
template <typename T, typename SGMat>
static void fdat_window_attn_impl(
    device T* data, device const uint* packed, constant Push& op,
    uint3 tg, uint tid, uint sg_id, uint lane,
    threadgroup T* stage_k_raw, threadgroup T* stage_v_raw,
    threadgroup float* sg_s_all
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

    int me = int(tid);
    threadgroup float* sg_s = sg_s_all + sg_id * 512;
    threadgroup T* sg_p = reinterpret_cast<threadgroup T*>(sg_s);

    // Load Q[64, 32] into SG registers.
    SGMat q_mat[2][4];
    for (int chunk = 0; chunk < (is_same_v<T, half> ? 1 : 2); ++chunk) {
        int r_start = chunk * 32;
        int r_count = is_same_v<T, half> ? 64 : 32;
        for (int i = me; i < r_count * 8; i += 128) {
            int r = i >> 3;
            int qq = r_start + r;
            int ax = ox + (qq & 7);
            int ay = oy + (qq >> 3);
            bool valid = ax < op.w && ay < op.h;
            int tok = ((n * op.h + ay) * op.w + ax) * op.output_channels + head * 32 + (i & 7) * 4;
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

    int lr = int(lane) >> 1;      // 0..15 within SG
    int half_k = int(lane) & 1;   // 0..1 (16 keys each)
    int q_idx = int(sg_id) * 16 + lr;
    int bias_base = (head * 64 + q_idx) * 64;
    float top = -1e30f;
    float total = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;

    for (int start = 0; start < 64; start += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = me; i < 32 * 8; i += 128) {
            int slot_t = start + (i >> 3);
            int ax = ox + (slot_t & 7);
            int ay = oy + (slot_t >> 3);
            bool valid = ax < op.w && ay < op.h;
            int tok = ((n * op.h + ay) * op.w + ax) * op.output_channels + head * 32 + (i & 7) * 4;
            float4 kv = valid ? load4(data, op.offsets.y + tok) : float4(0.0f);
            if constexpr (is_same_v<T, half>) {
                float4 vv = valid ? load4(data, op.offsets.z + tok) : float4(0.0f);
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

        float sv[16];
        float local_max = -1e30f;
        int k_off = half_k * 16;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 16; ++j) {
            float s = fma(sg_s[lr * 32 + k_off + j], TOK_ATTN_SCALE,
                          param_f32(packed, op.weights.x, bias_base + start + k_off + j));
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

        #pragma clang loop unroll(full)
        for (int j = 0; j < 16; ++j) {
            sg_p[lr * 32 + k_off + j] = T(sv[j]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (!is_same_v<T, half>) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = me; i < 32 * 8; i += 128) {
                int slot_t = start + (i >> 3);
                int ax = ox + (slot_t & 7);
                int ay = oy + (slot_t >> 3);
                bool valid = ax < op.w && ay < op.h;
                int tok = ((n * op.h + ay) * op.w + ax) * op.output_channels + head * 32 + (i & 7) * 4;
                float4 vv = valid ? load4(data, op.offsets.z + tok) : float4(0.0f);
                *reinterpret_cast<threadgroup float4*>(stage_v_raw + i * 4) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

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

    #pragma clang loop unroll(full)
    for (int mi = 0; mi < 2; ++mi) {
        #pragma clang loop unroll(full)
        for (int ni = 0; ni < 4; ++ni) {
            simdgroup_store(acc_o[mi][ni], sg_s + mi * 8 * 32 + ni * 8, 32, ulong2(0, 0), false);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    int qx = ox + (q_idx & 7);
    int qy = oy + (q_idx >> 3);
    if (qx < op.w && qy < op.h) {
        float inv = 1.0f / total;
        int tok = ((n * op.h + qy) * op.w + qx) * op.output_channels + head * 32;
        int k_off = half_k * 16;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            float4 v = float4(
                sg_s[lr * 32 + k_off + j * 4 + 0],
                sg_s[lr * 32 + k_off + j * 4 + 1],
                sg_s[lr * 32 + k_off + j * 4 + 2],
                sg_s[lr * 32 + k_off + j * 4 + 3]
            ) * inv;
            store4(data, op.output_offset + tok + k_off + j * 4, v, op.mixed);
        }
    }
}

// ============================================================================
// Entry points (FP16 / FP32)
// ============================================================================

#define DEFINE_TOK_ENTRY(SUFFIX, T, SGMAT, DW_QT, KV_SINGLE) \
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
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    (void)rgb_in; (void)fp32_buf; \
    threadgroup T stage[10 * 18 * (DW_QT) * 4]; \
    tok_depthwise_impl<T, DW_QT>(data, packed, op, tg, tid, stage); \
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
    uint tid [[thread_index_in_threadgroup]], \
    uint sg_id [[simdgroup_index_in_threadgroup]]) { \
    (void)packed; (void)rgb_in; \
    threadgroup T s_q[16 * 32]; \
    threadgroup T s_k[16 * 32]; \
    threadgroup float4 s_acc[384]; \
    tok_gram_impl<T, SGMAT>(data, fp32_buf, op, tg, tid, sg_id, s_q, s_k, s_acc); \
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
    (void)packed; (void)rgb_in; tok_interact_spatial_impl<T>(data, fp32_buf, op, tid); \
} \
kernel void token_interact_channel_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    (void)rgb_in; (void)fp32_buf; tok_interact_channel_impl<T>(data, packed, op, tg, tid); \
} \
kernel void fdat_window_attn_##SUFFIX( \
    device T* data [[buffer(0)]], device const uint* packed [[buffer(1)]], \
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]], \
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    (void)rgb_in; (void)fp32_buf; \
    threadgroup T stage_k[32 * 32]; \
    threadgroup T stage_v[(KV_SINGLE) ? 1 : (32 * 32)]; \
    threadgroup float sg_s[4 * 512]; \
    fdat_window_attn_impl<T, SGMAT>(data, packed, op, tg, tid, sg_id, lane, stage_k, (KV_SINGLE) ? stage_k : stage_v, sg_s); \
}

DEFINE_TOK_ENTRY(f16, half, simdgroup_half8x8, 8, false)
DEFINE_TOK_ENTRY(f32, float, simdgroup_float8x8, 4, true)

kernel void token_channel_map(
    device const uint* packed [[buffer(1)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float4 stage_a[64];
    threadgroup float4 stage_b[64];
    tok_channel_map_impl(packed, fp32_buf, op, tg, tid, stage_a, stage_b);
}
