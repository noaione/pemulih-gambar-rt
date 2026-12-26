#include "../common/math.h"
#include "../common/tiling_helpers.h"

// MoESR non-Winograd Metal kernels:
// - InputConvNorm (reflection-padded 3->64 3x3 conv -> init + norm0) & fused tiled variant
// - Norm (modes 0..4: Mish+gamma+res+LN, Mish+gamma+res, LeakyUnshuffle+LN, LeakyShuffle+res+LN/last)
// - GateFused (depthwise square 3x3 + row 1x11 + col 11x1 -> dw[24])
// - GateMish (exp + dw -> gate)
// - ShuffleOut (4x pixel shuffle -> RGB) & fused tiled copy/planar variants

static inline int moesr_reflect(int v, int size) {
    return v < 0 ? -v : (v >= size ? max(0, 2 * size - 2 - v) : v);
}

static inline float4 moesr_mish4(float4 x) {
    float4 e = exp(-fabs(x));
    float4 sq = e * e;
    bool4 nn = x >= float4(0.0f);
    float4 num = 2.0f * e + select(sq, float4(1.0f), nn);
    return x * num / (num + select(float4(2.0f), 2.0f * sq, nn));
}

static inline float4 moesr_leaky4(float4 x) {
    return max(x, 0.1f * x);
}

template <typename T>
static inline vec<T, 4> moesr_load4(device const T* data, int idx) {
    if constexpr (is_same_v<T, half>) {
        device const half2* p = reinterpret_cast<device const half2*>(data + idx);
        return vec<T, 4>(p[0], p[1]);
    } else {
        return *reinterpret_cast<device const float4*>(data + idx);
    }
}

template <typename T>
static inline void moesr_store4(device T* data, int idx, float4 v, int mixed) {
    store4(data, idx, v, mixed);
}

// ============================================================================
// InputConvNorm: [N, 3, h0, w0] -> norm0 (output_offset) + init (offsets.w)
// ============================================================================
template <typename T>
static void moesr_input_conv_norm_core(
    device T* data,
    device const uint* packed,
    constant Push& op,
    int p,
    float taps[27],
    threadgroup float* kw
) {
    float values[64];
    float sum = 0.0f;
    for (int c = 0; c < 64; ++c) {
        float acc = 0.0f;
        int wb = c * 27;
        for (int t = 0; t < 27; ++t) acc = fma(kw[wb + t], taps[t], acc);
        float v = acc + param_f32(packed, op.weights.y, c);
        values[c] = v;
        sum += v;
    }
    int init_dst = op.offsets.w + p * 64;
    for (int c = 0; c < 64; c += 4) {
        moesr_store4(data, init_dst + c, float4(values[c], values[c + 1], values[c + 2], values[c + 3]), op.mixed);
    }
    float mean = sum * (1.0f / 64.0f);
    float var = 0.0f;
    for (int c = 0; c < 64; ++c) {
        float d = values[c] - mean;
        var = fma(d, d, var);
    }
    float inv_std = rsqrt(var * (1.0f / 64.0f) + 1e-6f);
    int norm_dst = op.output_offset + p * 64;
    for (int c = 0; c < 64; c += 4) {
        float4 val = float4(values[c], values[c + 1], values[c + 2], values[c + 3]) - mean;
        moesr_store4(data, norm_dst + c, fma(val * inv_std, param4<true>(packed, op.weights.z, c), param4<true>(packed, op.weights.w, c)), op.mixed);
    }
}

template <typename T>
static void moesr_input_conv_norm_impl(
    device T* data,
    device const uint* packed,
    device const float* rgb_in,
    constant Push& op,
    uint3 tg,
    uint lane,
    threadgroup float* kw
) {
    for (int i = int(lane); i < 64 * 27; i += 64) kw[i] = param_f32(packed, op.weights.x, i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int p = int(tg.x) * 64 + int(lane);
    int ph = op.h;
    int pw = op.w;
    if (p >= op.batch * ph * pw) return;
    int h0 = op.input_h;
    int w0 = op.input_w;
    int x = p % pw;
    int y = (p / pw) % ph;
    int n = p / (ph * pw);
    int plane = h0 * w0;

    float taps[27];
    for (int c = 0; c < 3; ++c) {
        int ch_base = (n * 3 + c) * plane;
        for (int ky = 0; ky < 3; ++ky) {
            int py = y + ky - 1;
            int ry = (py >= 0 && py < ph) ? moesr_reflect(py, h0) * w0 : -1;
            for (int kx = 0; kx < 3; ++kx) {
                int px = x + kx - 1;
                float v = 0.0f;
                if (ry >= 0 && px >= 0 && px < pw) {
                    v = rgb_in[op.offsets.x + ch_base + ry + moesr_reflect(px, w0)];
                }
                taps[(c * 3 + ky) * 3 + kx] = v;
            }
        }
    }
    moesr_input_conv_norm_core(data, packed, op, p, taps, kw);
}

kernel void moesr_input_conv_norm_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_out;
    threadgroup float kw[64 * 27];
    moesr_input_conv_norm_impl<half>(data, packed, rgb_in, op, tg, lane, kw);
}

kernel void moesr_input_conv_norm_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_out;
    threadgroup float kw[64 * 27];
    moesr_input_conv_norm_impl<float>(data, packed, rgb_in, op, tg, lane, kw);
}

template <typename T>
static void moesr_input_conv_norm_tiled_impl(
    device T* data,
    device const uint* packed,
    device const uchar* page_bytes,
    device const uint* args_raw,
    constant Push& op,
    uint3 tg,
    uint lane,
    threadgroup float* kw,
    threadgroup float* lut
) {
    device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
    for (int i = int(lane); i < 64 * 27; i += 64) kw[i] = param_f32(packed, op.weights.x, i);
    for (uint i = lane; i < 256u; i += 64u) lut[i] = hdr->table[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const Record rec = get_record(args_raw, op.more[0].x);
    const TileGrid grid = rec.grid;
    int first_column = rec.a[0], first_row = rec.a[1], real = rec.a[2];
    int p = int(tg.x) * 64 + int(lane);
    int ph = op.h;
    int pw = op.w;
    if (p >= op.batch * ph * pw) return;
    int plane = ph * pw;
    int slot = p / plane;
    if (slot >= real) return;
    int rem = p - slot * plane;
    int y = rem / pw;
    int x = rem - y * pw;
    int h0 = op.input_h;
    int w0 = op.input_w;
    int width = grid.width;
    int height = grid.height;
    uint tile = uint(first_column) + uint(slot);
    int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, width,
                           grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even);
    int top = tile_origin(grid.row + first_row + int(tile / uint(grid.columns)), grid.page_rows, height,
                          grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even);
    bool edge_padding = grid.overlap != 0 || grid.context != 0 || grid.replicate != 0;

    float taps[27];
    for (int c = 0; c < 3; ++c) {
        for (int ky = 0; ky < 3; ++ky) {
            int py = y + ky - 1;
            bool ry_ok = (py >= 0 && py < ph);
            int sy_in = ry_ok ? (top - grid.context + moesr_reflect(py, h0)) : 0;
            int sy = ry_ok ? page_coordinate(sy_in, height, grid.flush_edges != 0) : 0;
            for (int kx = 0; kx < 3; ++kx) {
                int px = x + kx - 1;
                float v = 0.0f;
                if (ry_ok && px >= 0 && px < pw) {
                    int sx_in = left - grid.context + moesr_reflect(px, w0);
                    int sx = page_coordinate(sx_in, width, grid.flush_edges != 0);
                    if (edge_padding || (sx == sx_in && sy == sy_in)) {
                        uint src = uint(hdr->header[0]) + (uint(sy) * uint(width) + uint(sx)) * 3u;
                        v = lut[uint(page_bytes[src + uint(c)])];
                    } else {
                        v = lut[uint(grid.background)];
                    }
                }
                taps[(c * 3 + ky) * 3 + kx] = v;
            }
        }
    }
    moesr_input_conv_norm_core(data, packed, op, p, taps, kw);
}

kernel void moesr_input_conv_norm_tiled_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float kw[64 * 27];
    threadgroup float lut[256];
    moesr_input_conv_norm_tiled_impl<half>(data, packed, page_bytes, args_raw, op, tg, lane, kw, lut);
}

kernel void moesr_input_conv_norm_tiled_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float kw[64 * 27];
    threadgroup float lut[256];
    moesr_input_conv_norm_tiled_impl<float>(data, packed, page_bytes, args_raw, op, tg, lane, kw, lut);
}

// ============================================================================
// Norm: kinds 0..4 matching shaders/moesr/norm.comp
// ============================================================================
template <typename T>
static void moesr_norm_impl(
    device T* data,
    device const uint* packed,
    constant Push& op,
    uint3 tg,
    uint lane,
    threadgroup float s_reduce[64]
) {
    int k = int(lane) & 3;
    int row = int(lane) >> 2;
    int base4 = row * 4;
    int p = int(tg.x) * 16 + row;
    int pixels = op.batch * op.h * op.w;
    bool valid = p < pixels;
    int ch_base = k * 16;

    if (op.kind == 1) { // NORM_MISH_RESIDUAL_ONLY
        if (!valid) return;
        int idx = p * 64 + ch_base;
        for (int j = 0; j < 16; j += 4) {
            float4 pr = float4(moesr_load4(data, op.offsets.x + idx + j));
            float4 rs = float4(moesr_load4(data, op.offsets.y + idx + j));
            moesr_store4(data, op.output_offset + idx + j, fma(moesr_mish4(pr), param4<true>(packed, op.weights.x, ch_base + j), rs), op.mixed);
        }
        return;
    }

    float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
    if (op.kind == 0) { // NORM_MISH_RESIDUAL_PAIR
        if (valid) {
            int idx = p * 64 + ch_base;
            s0 = fma(moesr_mish4(float4(moesr_load4(data, op.offsets.x + idx + 0))), param4<true>(packed, op.weights.x, ch_base + 0), float4(moesr_load4(data, op.offsets.y + idx + 0)));
            s1 = fma(moesr_mish4(float4(moesr_load4(data, op.offsets.x + idx + 4))), param4<true>(packed, op.weights.x, ch_base + 4), float4(moesr_load4(data, op.offsets.y + idx + 4)));
            s2 = fma(moesr_mish4(float4(moesr_load4(data, op.offsets.x + idx + 8))), param4<true>(packed, op.weights.x, ch_base + 8), float4(moesr_load4(data, op.offsets.y + idx + 8)));
            s3 = fma(moesr_mish4(float4(moesr_load4(data, op.offsets.x + idx + 12))), param4<true>(packed, op.weights.x, ch_base + 12), float4(moesr_load4(data, op.offsets.y + idx + 12)));
            int ex = op.offsets.w + idx;
            moesr_store4(data, ex + 0, s0, op.mixed);
            moesr_store4(data, ex + 4, s1, op.mixed);
            moesr_store4(data, ex + 8, s2, op.mixed);
            moesr_store4(data, ex + 12, s3, op.mixed);
        }
    } else if (op.kind == 2) { // NORM_REDUCE_PAIR
        if (valid) {
            int x = p % op.w;
            int y = (p / op.w) % op.h;
            int n = p / (op.h * op.w);
            int w_in = op.input_w;
            int h_in = op.input_h;
            int bi = op.offsets.x + (n * h_in + y * 2) * w_in * 16 + x * 32 + k * 4;
            float4 q00 = moesr_leaky4(float4(moesr_load4(data, bi)));
            float4 q01 = moesr_leaky4(float4(moesr_load4(data, bi + 16)));
            float4 q10 = moesr_leaky4(float4(moesr_load4(data, bi + w_in * 16)));
            float4 q11 = moesr_leaky4(float4(moesr_load4(data, bi + w_in * 16 + 16)));
            s0 = float4(q00.x, q01.x, q10.x, q11.x);
            s1 = float4(q00.y, q01.y, q10.y, q11.y);
            s2 = float4(q00.z, q01.z, q10.z, q11.z);
            s3 = float4(q00.w, q01.w, q10.w, q11.w);
            int ex = op.offsets.w + p * 64 + ch_base;
            moesr_store4(data, ex + 0, s0, op.mixed);
            moesr_store4(data, ex + 4, s1, op.mixed);
            moesr_store4(data, ex + 8, s2, op.mixed);
            moesr_store4(data, ex + 12, s3, op.mixed);
        }
    } else { // NORM_SHUFFLE_RESIDUAL_PAIR (3) / LAST (4)
        if (valid) {
            int x = p % op.w;
            int y = (p / op.w) % op.h;
            int n = p / (op.h * op.w);
            int wh = op.w >> 1;
            int hh = op.h >> 1;
            int p2 = (n * hh + (y >> 1)) * wh + (x >> 1);
            int sub = (y & 1) * 2 + (x & 1);
            int ub = op.offsets.x + p2 * 256 + k * 64;
            int ri = p * 64 + ch_base;
            s0 = moesr_leaky4(float4(float(moesr_load4(data, ub + 0)[sub]), float(moesr_load4(data, ub + 4)[sub]), float(moesr_load4(data, ub + 8)[sub]), float(moesr_load4(data, ub + 12)[sub]))) + float4(moesr_load4(data, op.offsets.y + ri + 0));
            s1 = moesr_leaky4(float4(float(moesr_load4(data, ub + 16)[sub]), float(moesr_load4(data, ub + 20)[sub]), float(moesr_load4(data, ub + 24)[sub]), float(moesr_load4(data, ub + 28)[sub]))) + float4(moesr_load4(data, op.offsets.y + ri + 4));
            s2 = moesr_leaky4(float4(float(moesr_load4(data, ub + 32)[sub]), float(moesr_load4(data, ub + 36)[sub]), float(moesr_load4(data, ub + 40)[sub]), float(moesr_load4(data, ub + 44)[sub]))) + float4(moesr_load4(data, op.offsets.y + ri + 8));
            s3 = moesr_leaky4(float4(float(moesr_load4(data, ub + 48)[sub]), float(moesr_load4(data, ub + 52)[sub]), float(moesr_load4(data, ub + 56)[sub]), float(moesr_load4(data, ub + 60)[sub]))) + float4(moesr_load4(data, op.offsets.y + ri + 12));
            if (op.kind == 4) {
                int ib = op.offsets.z + ri;
                int dst = op.output_offset + ri;
                moesr_store4(data, dst + 0, s0 + float4(moesr_load4(data, ib + 0)), op.mixed);
                moesr_store4(data, dst + 4, s1 + float4(moesr_load4(data, ib + 4)), op.mixed);
                moesr_store4(data, dst + 8, s2 + float4(moesr_load4(data, ib + 8)), op.mixed);
                moesr_store4(data, dst + 12, s3 + float4(moesr_load4(data, ib + 12)), op.mixed);
                return;
            }
            int ex = op.offsets.w + ri;
            moesr_store4(data, ex + 0, s0, op.mixed);
            moesr_store4(data, ex + 4, s1, op.mixed);
            moesr_store4(data, ex + 8, s2, op.mixed);
            moesr_store4(data, ex + 12, s3, op.mixed);
        }
        if (op.kind == 4) return;
    }

    float local_sum = valid ? (s0.x + s0.y + s0.z + s0.w + s1.x + s1.y + s1.z + s1.w + s2.x + s2.y + s2.z + s2.w + s3.x + s3.y + s3.z + s3.w) : 0.0f;
    s_reduce[lane] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (s_reduce[base4] + s_reduce[base4 + 1] + s_reduce[base4 + 2] + s_reduce[base4 + 3]) * (1.0f / 64.0f);
    float4 d0 = s0 - mean, d1 = s1 - mean, d2 = s2 - mean, d3 = s3 - mean;
    s_reduce[lane] = valid ? (dot(d0, d0) + dot(d1, d1) + dot(d2, d2) + dot(d3, d3)) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
        float var = (s_reduce[base4] + s_reduce[base4 + 1] + s_reduce[base4 + 2] + s_reduce[base4 + 3]) * (1.0f / 64.0f);
        float inv_std = rsqrt(var + 1e-6f);
        int dst = op.output_offset + p * 64 + ch_base;
        moesr_store4(data, dst + 0, fma(d0 * inv_std, param4<true>(packed, op.weights.y, ch_base + 0), param4<true>(packed, op.weights.z, ch_base + 0)), op.mixed);
        moesr_store4(data, dst + 4, fma(d1 * inv_std, param4<true>(packed, op.weights.y, ch_base + 4), param4<true>(packed, op.weights.z, ch_base + 4)), op.mixed);
        moesr_store4(data, dst + 8, fma(d2 * inv_std, param4<true>(packed, op.weights.y, ch_base + 8), param4<true>(packed, op.weights.z, ch_base + 8)), op.mixed);
        moesr_store4(data, dst + 12, fma(d3 * inv_std, param4<true>(packed, op.weights.y, ch_base + 12), param4<true>(packed, op.weights.z, ch_base + 12)), op.mixed);
    }
}

kernel void moesr_norm_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float s_reduce[64];
    moesr_norm_impl<half>(data, packed, op, tg, lane, s_reduce);
}

kernel void moesr_norm_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float s_reduce[64];
    moesr_norm_impl<float>(data, packed, op, tg, lane, s_reduce);
}

// ============================================================================
// GateFused: square 3x3 + row 1x11 + col 11x1 depthwise convs -> dw[24]
// ============================================================================
template <typename T>
static void moesr_gate_fused_impl(
    device T* data,
    device const uint* packed,
    constant Push& op,
    uint3 tg,
    uint tid,
    threadgroup vec<T, 4> (*s_sq)[2],
    threadgroup vec<T, 4> (*s_row)[2],
    threadgroup vec<T, 4> (*s_col)[2],
    threadgroup float4* s_dw_w,
    threadgroup float4* s_dw_b
) {
    int lx = int(tid) & 15;
    int ly = int(tid) >> 4;
    int g = int(tg.x);
    int H = op.h;
    int W = op.w;
    int cx = (W + 15) / 16;
    int cy = (H + 7) / 8;
    int per_img = cx * cy;
    int n = g / per_img;
    if (n >= op.batch) return;
    int rem = g % per_img;
    int yb = (rem / cx) * 8;
    int xb = (rem % cx) * 16;
    int exp_c = op.channels.x;
    int src_n = op.offsets.x + n * H * W * exp_c + op.channel_offset;

    for (int idx = int(tid); idx < 180; idx += 128) {
        int gy = yb + (idx / 18) - 1;
        int gx = xb + (idx % 18) - 1;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            int p = src_n + (gy * W + gx) * exp_c;
            s_sq[idx][0] = moesr_load4(data, p);
            s_sq[idx][1] = moesr_load4(data, p + 4);
        } else {
            s_sq[idx][0] = vec<T, 4>(0);
            s_sq[idx][1] = vec<T, 4>(0);
        }
    }
    for (int idx = int(tid); idx < 208; idx += 128) {
        int gy = yb + (idx / 26);
        int gx = xb + (idx % 26) - 5;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            int p = src_n + (gy * W + gx) * exp_c + 8;
            s_row[idx][0] = moesr_load4(data, p);
            s_row[idx][1] = moesr_load4(data, p + 4);
        } else {
            s_row[idx][0] = vec<T, 4>(0);
            s_row[idx][1] = vec<T, 4>(0);
        }
    }
    for (int idx = int(tid); idx < 288; idx += 128) {
        int gy = yb + (idx / 16) - 5;
        int gx = xb + (idx % 16);
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            int p = src_n + (gy * W + gx) * exp_c + 16;
            s_col[idx][0] = moesr_load4(data, p);
            s_col[idx][1] = moesr_load4(data, p + 4);
        } else {
            s_col[idx][0] = vec<T, 4>(0);
            s_col[idx][1] = vec<T, 4>(0);
        }
    }
    if (int(tid) < 62) {
        s_dw_w[tid] = param4<is_same_v<T, float>>(packed, op.weights.x, int(tid) * 4);
    }
    if (int(tid) < 6) s_dw_b[tid] = param4<true>(packed, op.weights.y, int(tid) * 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int x = xb + lx;
    int y = yb + ly;
    if (x >= W || y >= H) return;

    float4 sq0 = s_dw_b[0], sq1 = s_dw_b[1];
    #pragma clang loop unroll(full)
    for (int ky = 0; ky < 3; ++ky) {
        #pragma clang loop unroll(full)
        for (int kx = 0; kx < 3; ++kx) {
            int si = (ly + ky) * 18 + (lx + kx);
            int wi = (ky * 3 + kx) * 2;
            sq0 = fma(float4(s_sq[si][0]), s_dw_w[wi], sq0);
            sq1 = fma(float4(s_sq[si][1]), s_dw_w[wi + 1], sq1);
        }
    }
    float4 rw0 = s_dw_b[2], rw1 = s_dw_b[3];
    #pragma clang loop unroll(full)
    for (int kx = 0; kx < 11; ++kx) {
        int si = ly * 26 + (lx + kx);
        int wi = 18 + kx * 2;
        rw0 = fma(float4(s_row[si][0]), s_dw_w[wi], rw0);
        rw1 = fma(float4(s_row[si][1]), s_dw_w[wi + 1], rw1);
    }
    float4 cl0 = s_dw_b[4], cl1 = s_dw_b[5];
    #pragma clang loop unroll(full)
    for (int ky = 0; ky < 11; ++ky) {
        int si = (ly + ky) * 16 + lx;
        int wi = 40 + ky * 2;
        cl0 = fma(float4(s_col[si][0]), s_dw_w[wi], cl0);
        cl1 = fma(float4(s_col[si][1]), s_dw_w[wi + 1], cl1);
    }
    int dst = op.output_offset + ((n * H + y) * W + x) * 24;
    moesr_store4(data, dst + 0, sq0, op.mixed);
    moesr_store4(data, dst + 4, sq1, op.mixed);
    moesr_store4(data, dst + 8, rw0, op.mixed);
    moesr_store4(data, dst + 12, rw1, op.mixed);
    moesr_store4(data, dst + 16, cl0, op.mixed);
    moesr_store4(data, dst + 20, cl1, op.mixed);
}

kernel void moesr_gate_fused_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half4 s_sq[180][2];
    threadgroup half4 s_row[208][2];
    threadgroup half4 s_col[288][2];
    threadgroup float4 s_dw_w[62];
    threadgroup float4 s_dw_b[6];
    moesr_gate_fused_impl<half>(data, packed, op, tg, tid, s_sq, s_row, s_col, s_dw_w, s_dw_b);
}

kernel void moesr_gate_fused_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float4 s_sq[180][2];
    threadgroup float4 s_row[208][2];
    threadgroup float4 s_col[288][2];
    threadgroup float4 s_dw_w[62];
    threadgroup float4 s_dw_b[6];
    moesr_gate_fused_impl<float>(data, packed, op, tg, tid, s_sq, s_row, s_col, s_dw_w, s_dw_b);
}

// ============================================================================
// GateMish (branch-only after fused plain MishGate in moesr_winograd):
//   exp_buf[48] (g_br[0..24], v_br[24..48]) + dw_buf[24] -> gate_buf[plain_pad..gate_c]
// ============================================================================
template <typename T>
static void moesr_gate_mish_impl(device T* data, constant Push& op, uint3 tg, uint lane) {
    int q8 = int(lane) & 7;
    int p = int(tg.x) * 8 + (int(lane) >> 3);
    if (p >= op.batch * op.h * op.w) return;
    int dst_c = op.output_channels;
    int pad_q = (op.channels.z >> 2); // extra zero-padding quartets at the end of gate_buf (4 for 176->192)
    int plain_q = (dst_c >> 2) - 6 - pad_q;
    int dst_base = op.output_offset + p * dst_c + plain_q * 4;
    if (q8 < 6) {
        int exp_base = op.offsets.x + p * 48;
        int dw_base = op.offsets.y + p * 24;
        float4 gv = float4(moesr_load4(data, exp_base + q8 * 4));
        float4 vv = float4(moesr_load4(data, dw_base + q8 * 4));
        moesr_store4(data, dst_base + q8 * 4, moesr_mish4(gv) * vv, op.mixed);
    }
    for (int pq = q8; pq < pad_q; pq += 8) {
        moesr_store4(data, dst_base + (6 + pq) * 4, float4(0.0f), op.mixed);
    }
}

kernel void moesr_gate_mish_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed; (void)rgb_in; (void)rgb_out;
    moesr_gate_mish_impl<half>(data, op, tg, lane);
}

kernel void moesr_gate_mish_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed; (void)rgb_in; (void)rgb_out;
    moesr_gate_mish_impl<float>(data, op, tg, lane);
}

// ============================================================================
// ShuffleOut (4x pixel shuffle): [N, ph, pw, 48] -> RGB [N, 4*h0, 4*w0]
// ============================================================================
template <typename T>
static void moesr_shuffle_out_impl(device const T* data, device float* rgb_out, constant Push& op, uint gid) {
    int h_out = op.h, w_out = op.w;
    int plane = h_out * w_out;
    int i = int(gid);
    if (i >= op.batch * 3 * plane) return;
    int x = i % w_out;
    int y = (i / w_out) % h_out;
    int c = (i / plane) % 3;
    int n = i / (3 * plane);
    int lane_ch = c * 16 + (y & 3) * 4 + (x & 3);
    rgb_out[op.output_offset + i] = load_act(data, op.offsets.x + ((n * op.input_h + (y >> 2)) * op.input_w + (x >> 2)) * 48 + lane_ch);
}

kernel void moesr_shuffle_out_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_in;
    moesr_shuffle_out_impl<half>(data, rgb_out, op, gid);
}

kernel void moesr_shuffle_out_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_in;
    moesr_shuffle_out_impl<float>(data, rgb_out, op, gid);
}

template <typename T>
static void moesr_shuffle_tiled_impl(
    device const T* data,
    device uchar* page_bytes,
    device const uint* args_raw,
    device float* planar_out,
    constant Push& op,
    uint3 tg,
    uint lane
) {
    device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
    const Record rec = get_record(args_raw, op.more[0].x);
    const TileGrid grid = rec.grid;
    int first_column = rec.a[0], first_row = rec.a[1], real = rec.a[2];
    int plane = op.h * op.w;
    int p = int(tg.x) * 64 + int(lane);
    if (p >= min(op.batch, real) * plane) return;
    int slot = p / plane;
    int rem = p - slot * plane;
    int y = rem / op.w;
    int x = rem - y * op.w;
    int sub = (y & 3) * 4 + (x & 3);
    int base = op.offsets.x + ((slot * op.input_h + (y >> 2)) * op.input_w + (x >> 2)) * 48;
    float r = load_act(data, base + sub);
    float g = load_act(data, base + 16 + sub);
    float b = load_act(data, base + 32 + sub);

    if (op.scratch == 0) {
        int scale = grid.scale;
        int out_w = grid.width * scale;
        int out_h = grid.height * scale;
        uint tile = uint(first_column) + uint(slot);
        int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, grid.width,
                               grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even) * scale;
        int top = tile_origin(grid.row + first_row + int(tile / uint(grid.columns)), grid.page_rows, grid.height,
                              grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even) * scale;
        if (left + x >= out_w || top + y >= out_h) return;
        uint out_base = uint(hdr->header[3]) + (uint(top + y) * uint(out_w) + uint(left + x)) * 3u;
        page_bytes[out_base + 0u] = uchar(uint(rint(clamp(r, 0.0f, 1.0f) * 255.0f)));
        page_bytes[out_base + 1u] = uchar(uint(rint(clamp(g, 0.0f, 1.0f) * 255.0f)));
        page_bytes[out_base + 2u] = uchar(uint(rint(clamp(b, 0.0f, 1.0f) * 255.0f)));
    } else {
        int dst = op.output_offset + slot * 3 * plane + y * op.w + x;
        planar_out[dst] = r;
        planar_out[dst + plane] = g;
        planar_out[dst + 2 * plane] = b;
    }
}

kernel void moesr_shuffle_copy_tiled_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    moesr_shuffle_tiled_impl<half>(data, page_bytes, args_raw, nullptr, op, tg, lane);
}

kernel void moesr_shuffle_copy_tiled_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    moesr_shuffle_tiled_impl<float>(data, page_bytes, args_raw, nullptr, op, tg, lane);
}

kernel void moesr_shuffle_planar_tiled_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    moesr_shuffle_tiled_impl<half>(data, page_bytes, args_raw, planar_out, op, tg, lane);
}

kernel void moesr_shuffle_planar_tiled_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    moesr_shuffle_tiled_impl<float>(data, page_bytes, args_raw, planar_out, op, tg, lane);
}
