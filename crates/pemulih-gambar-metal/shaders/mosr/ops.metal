#include "../common/math.h"
#include "../common/tiling_helpers.h"

// MoSR Metal kernels (covering mosr_v2, mosr_l k=17, and mosr_t dim=48 DySample):
// - InputStemNorm (zero-pad 3->dim conv, optional x_init + LayerNorm) & fused tiled variant
// - Mish elementwise
// - Sc0Mish (zero-pad 3->dim conv + Mish) & fused tiled variant
// - TailMergeSc11 (tail2 + mish(sc1) + sc11(rgb) - 0.5) & fused tiled variant
// - Norm (kind=0: mish+x-0.5+LN, kind=1: mish+x-0.5)
// - GateSplit (kind=0: split fc[2*hidden] -> plain_gate + dw_pair; kind=1: merge -> gate)
// - DwConv (coalesced 8-ch planar depthwise conv k=7/17/gen fused with * br_mish)
// - ShuffleOut (folded GPS) & fused tiled copy/planar variants
// - DySample (bilinear grid sample)
// - DysEnd (1x1 dim->3 RGB) & fused tiled copy/planar variants

constexpr constant int MOSR_MAX_DIM = 128;

template <typename T>
static inline float4 mosr_load4(device const T* data, int idx) {
    if constexpr (is_same_v<T, half>) {
        device const half2* p = reinterpret_cast<device const half2*>(data + idx);
        return float4(float2(p[0]), float2(p[1]));
    } else {
        return *reinterpret_cast<device const float4*>(data + idx);
    }
}

static inline void mosr_conv3x3_zero_taps_core(
    int dim, int k4, int p, int w_off, int b_off,
    device const uint* packed,
    threadgroup float* s_w,
    float taps[27],
    thread float4& out
) {
    out = float4(0.0f);
    for (int i = 0; i < 4; ++i) {
        int ch = k4 + i;
        if (ch < dim) {
            float sum = param_f32(packed, b_off, ch);
            int bw = ch * 27;
            for (int t = 0; t < 27; ++t) sum = fma(s_w[bw + t], taps[t], sum);
            out[i] = sum;
        }
    }
    (void)p; (void)w_off;
}

static inline void mosr_load_rgb_taps_planar(
    device const float* rgb, int base, int n, int h, int w, int px, int py, float taps[27]
) {
    int plane = h * w;
    for (int c = 0; c < 3; ++c) {
        int cb = (n * 3 + c) * plane;
        for (int ky = 0; ky < 3; ++ky) {
            int iy = py + ky - 1;
            int rb = (iy >= 0 && iy < h) ? (cb + iy * w) : -1;
            for (int kx = 0; kx < 3; ++kx) {
                int ix = px + kx - 1;
                taps[(c * 3 + ky) * 3 + kx] = (rb >= 0 && ix >= 0 && ix < w) ? rgb[base + rb + ix] : 0.0f;
            }
        }
    }
}

static inline void mosr_load_rgb_taps_tiled(
    device const uchar* page_bytes,
    device const uint* args_raw,
    threadgroup float* lut,
    const TileGrid grid,
    int first_column, int slot, int first_row,
    int h, int w, int px, int py,
    float taps[27]
) {
    device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
    int width = grid.width;
    int height = grid.height;
    uint tile = uint(first_column) + uint(slot);
    int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, width,
                           grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even);
    int top = tile_origin(grid.row + first_row + int(tile / uint(grid.columns)), grid.page_rows, height,
                          grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even);
    bool edge_padding = grid.overlap != 0 || grid.context != 0 || grid.replicate != 0;
    for (int c = 0; c < 3; ++c) {
        for (int ky = 0; ky < 3; ++ky) {
            int iy = py + ky - 1;
            bool y_ok = (iy >= 0 && iy < h);
            int sy_in = y_ok ? (top - grid.context + iy) : 0;
            int sy = y_ok ? page_coordinate(sy_in, height, grid.flush_edges != 0) : 0;
            for (int kx = 0; kx < 3; ++kx) {
                int ix = px + kx - 1;
                float v = 0.0f;
                if (y_ok && ix >= 0 && ix < w) {
                    int sx_in = left - grid.context + ix;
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
}

// ============================================================================
// InputStemNorm (planar and fused tiled)
// ============================================================================
template <typename T, bool Tiled>
static void mosr_input_stem_norm_impl(
    device T* data,
    device const uint* packed,
    device const float* rgb_in,
    device const uchar* page_bytes,
    device const uint* args_raw,
    constant Push& op,
    uint3 tg,
    uint lane,
    threadgroup float* s_w,
    threadgroup float* s_reduce,
    threadgroup float* lut
) {
    int dim = op.output_channels;
    for (int i = int(lane); i < dim * 27; i += 64) s_w[i] = param_f32(packed, op.weights.x, i);
    if constexpr (Tiled) {
        device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
        for (uint i = lane; i < 256u; i += 64u) lut[i] = hdr->table[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int k = int(lane) & 3;
    int row = int(lane) >> 2;
    int base4 = row * 4;
    int p = int(tg.x) * 16 + row;
    int plane = op.h * op.w;
    bool valid = p < op.batch * plane;
    if constexpr (Tiled) {
        const Record rec = get_record(args_raw, op.more[0].x);
        if (p / plane >= rec.a[2]) valid = false;
    }
    bool emit_norm = op.weights.z >= 0;
    int init_base = (emit_norm ? op.offsets.w : op.output_offset) + p * dim;
    int chunks = (dim + 15) >> 4;
    float4 v[8];
    float local_sum = 0.0f;

    if (valid) {
        int n = p / plane;
        int rem = p - n * plane;
        int py = rem / op.w;
        int px = rem - py * op.w;
        float taps[27];
        if constexpr (Tiled) {
            const Record rec = get_record(args_raw, op.more[0].x);
            mosr_load_rgb_taps_tiled(page_bytes, args_raw, lut, rec.grid, rec.a[0], n, rec.a[1], op.h, op.w, px, py, taps);
        } else {
            mosr_load_rgb_taps_planar(rgb_in, op.offsets.x, n, op.h, op.w, px, py, taps);
        }
        for (int j = 0; j < chunks; ++j) {
            int ch = j * 16 + k * 4;
            float4 val = float4(0.0f);
            if (ch < dim) {
                mosr_conv3x3_zero_taps_core(dim, ch, p, op.weights.x, op.weights.y, packed, s_w, taps, val);
                store4(data, init_base + ch, val, op.mixed);
                local_sum += val.x + val.y + val.z + val.w;
            }
            v[j] = val;
        }
    }
    if (!emit_norm) return;

    local_sum += simd_shuffle_xor(local_sum, 1);
    local_sum += simd_shuffle_xor(local_sum, 2);
    float mean = local_sum / float(dim);

    float local_var = 0.0f;
    if (valid) {
        for (int j = 0; j < chunks; ++j) {
            int ch = j * 16 + k * 4;
            if (ch < dim) {
                float4 d = v[j] - mean;
                v[j] = d;
                local_var += dot(d, d);
            }
        }
    }
    local_var += simd_shuffle_xor(local_var, 1);
    local_var += simd_shuffle_xor(local_var, 2);
    if (!valid) return;

    float var = local_var / float(dim);
    float inv_std = rsqrt(var + 1e-6f);
    (void)s_reduce; (void)base4;
    int norm_dst = op.output_offset + p * dim;
    for (int j = 0; j < chunks; ++j) {
        int ch = j * 16 + k * 4;
        if (ch < dim) {
            store4(data, norm_dst + ch, fma(v[j] * inv_std, param4<true>(packed, op.weights.z, ch), param4<true>(packed, op.weights.w, ch)), op.mixed);
        }
    }
}

kernel void mosr_input_stem_norm_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_out;
    threadgroup float s_w[MOSR_MAX_DIM * 27];
    threadgroup float s_reduce[64];
    threadgroup float lut[1];
    mosr_input_stem_norm_impl<half, false>(data, packed, rgb_in, nullptr, nullptr, op, tg, lane, s_w, s_reduce, lut);
}

kernel void mosr_input_stem_norm_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_out;
    threadgroup float s_w[MOSR_MAX_DIM * 27];
    threadgroup float s_reduce[64];
    threadgroup float lut[1];
    mosr_input_stem_norm_impl<float, false>(data, packed, rgb_in, nullptr, nullptr, op, tg, lane, s_w, s_reduce, lut);
}

kernel void mosr_input_stem_norm_tiled_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[MOSR_MAX_DIM * 27];
    threadgroup float s_reduce[64];
    threadgroup float lut[256];
    mosr_input_stem_norm_impl<half, true>(data, packed, nullptr, page_bytes, args_raw, op, tg, lane, s_w, s_reduce, lut);
}

kernel void mosr_input_stem_norm_tiled_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[MOSR_MAX_DIM * 27];
    threadgroup float s_reduce[64];
    threadgroup float lut[256];
    mosr_input_stem_norm_impl<float, true>(data, packed, nullptr, page_bytes, args_raw, op, tg, lane, s_w, s_reduce, lut);
}

// ============================================================================
// Mish elementwise
// ============================================================================
kernel void mosr_mish_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_in; (void)rgb_out;
    int total = (op.batch * op.h * op.w * op.output_channels) >> 2;
    if (int(gid) >= total) return;
    int idx = int(gid) << 2;
    store4(data, op.output_offset + idx, mish4(mosr_load4(data, op.offsets.x + idx)), op.mixed);
}

kernel void mosr_mish_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_in; (void)rgb_out;
    int total = op.batch * op.h * op.w * op.output_channels;
    if (int(gid) >= total) return;
    int idx = int(gid);
    store_act(data, op.output_offset + idx, mish_f(load_act(data, op.offsets.x + idx)), op.mixed);
}

// ============================================================================
// Sc0Mish (zero-pad 3->dim conv + Mish)
// ============================================================================
template <typename T, bool Tiled>
static void mosr_sc0_mish_impl(
    device T* data, device const uint* packed,
    device const float* rgb_in, device const uchar* page_bytes, device const uint* args_raw,
    constant Push& op, uint3 tg, uint lane,
    threadgroup float* s_w, threadgroup float* lut
) {
    int dim = op.output_channels;
    for (int i = int(lane); i < dim * 27; i += 64) s_w[i] = param_f32(packed, op.weights.x, i);
    if constexpr (Tiled) {
        device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
        for (uint i = lane; i < 256u; i += 64u) lut[i] = hdr->table[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int k = int(lane) & 3;
    int p = int(tg.x) * 16 + (int(lane) >> 2);
    int plane = op.h * op.w;
    if (p >= op.batch * plane) return;
    int n = p / plane;
    if constexpr (Tiled) {
        const Record rec = get_record(args_raw, op.more[0].x);
        if (n >= rec.a[2]) return;
    }
    int rem = p - n * plane;
    int py = rem / op.w;
    int px = rem - py * op.w;
    float taps[27];
    if constexpr (Tiled) {
        const Record rec = get_record(args_raw, op.more[0].x);
        mosr_load_rgb_taps_tiled(page_bytes, args_raw, lut, rec.grid, rec.a[0], n, rec.a[1], op.h, op.w, px, py, taps);
    } else {
        mosr_load_rgb_taps_planar(rgb_in, op.offsets.x, n, op.h, op.w, px, py, taps);
    }
    int dst = op.output_offset + p * dim;
    for (int ch = k * 4; ch < dim; ch += 16) {
        float4 val;
        mosr_conv3x3_zero_taps_core(dim, ch, p, op.weights.x, op.weights.y, packed, s_w, taps, val);
        store4(data, dst + ch, mish4(val), op.mixed);
    }
}

kernel void mosr_sc0_mish_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_out;
    threadgroup float s_w[MOSR_MAX_DIM * 27];
    threadgroup float lut[1];
    mosr_sc0_mish_impl<half, false>(data, packed, rgb_in, nullptr, nullptr, op, tg, lane, s_w, lut);
}

kernel void mosr_sc0_mish_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_out;
    threadgroup float s_w[MOSR_MAX_DIM * 27];
    threadgroup float lut[1];
    mosr_sc0_mish_impl<float, false>(data, packed, rgb_in, nullptr, nullptr, op, tg, lane, s_w, lut);
}

kernel void mosr_sc0_mish_tiled_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[MOSR_MAX_DIM * 27];
    threadgroup float lut[256];
    mosr_sc0_mish_impl<half, true>(data, packed, nullptr, page_bytes, args_raw, op, tg, lane, s_w, lut);
}

kernel void mosr_sc0_mish_tiled_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[MOSR_MAX_DIM * 27];
    threadgroup float lut[256];
    mosr_sc0_mish_impl<float, true>(data, packed, nullptr, page_bytes, args_raw, op, tg, lane, s_w, lut);
}

// ============================================================================
// TailMergeSc11: tail2 + mish(sc1) + sc11(rgb) - 0.5
// ============================================================================
template <typename T, bool Tiled>
static void mosr_tail_merge_sc11_impl(
    device T* data, device const uint* packed,
    device const float* rgb_in, device const uchar* page_bytes, device const uint* args_raw,
    constant Push& op, uint3 tg, uint lane,
    threadgroup float* s_w, threadgroup float* lut
) {
    int dim = op.output_channels;
    for (int i = int(lane); i < dim * 3; i += 64) s_w[i] = param_f32(packed, op.weights.x, i);
    if constexpr (Tiled) {
        device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
        for (uint i = lane; i < 256u; i += 64u) lut[i] = hdr->table[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int k = int(lane) & 3;
    int p = int(tg.x) * 16 + (int(lane) >> 2);
    int plane = op.h * op.w;
    if (p >= op.batch * plane) return;
    int n = p / plane;
    int yx = p - n * plane;
    float r, g_v, b;
    if constexpr (Tiled) {
        device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
        const Record rec = get_record(args_raw, op.more[0].x);
        if (n >= rec.a[2]) return;
        const TileGrid grid = rec.grid;
        int y = yx / op.w;
        int x = yx - y * op.w;
        uint tile = uint(rec.a[0]) + uint(n);
        int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, grid.width,
                               grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even);
        int top = tile_origin(grid.row + rec.a[1] + int(tile / uint(grid.columns)), grid.page_rows, grid.height,
                              grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even);
        int sx_in = left - grid.context + x;
        int sy_in = top - grid.context + y;
        int sx = page_coordinate(sx_in, grid.width, grid.flush_edges != 0);
        int sy = page_coordinate(sy_in, grid.height, grid.flush_edges != 0);
        bool edge_padding = grid.overlap != 0 || grid.context != 0 || grid.replicate != 0;
        if (edge_padding || (sx == sx_in && sy == sy_in)) {
            uint src = uint(hdr->header[0]) + (uint(sy) * uint(grid.width) + uint(sx)) * 3u;
            r = lut[uint(page_bytes[src + 0u])];
            g_v = lut[uint(page_bytes[src + 1u])];
            b = lut[uint(page_bytes[src + 2u])];
        } else {
            r = g_v = b = lut[uint(grid.background)];
        }
    } else {
        int rb = op.offsets.z + n * 3 * plane + yx;
        r = rgb_in[rb]; g_v = rgb_in[rb + plane]; b = rgb_in[rb + 2 * plane];
    }

    int poff = p * dim;
    for (int ch = k * 4; ch < dim; ch += 16) {
        float4 t2 = mosr_load4(data, op.offsets.x + poff + ch);
        float4 s1 = mosr_load4(data, op.offsets.y + poff + ch);
        float4 w0 = float4(s_w[(ch + 0) * 3 + 0], s_w[(ch + 1) * 3 + 0], s_w[(ch + 2) * 3 + 0], s_w[(ch + 3) * 3 + 0]);
        float4 w1 = float4(s_w[(ch + 0) * 3 + 1], s_w[(ch + 1) * 3 + 1], s_w[(ch + 2) * 3 + 1], s_w[(ch + 3) * 3 + 1]);
        float4 w2 = float4(s_w[(ch + 0) * 3 + 2], s_w[(ch + 1) * 3 + 2], s_w[(ch + 2) * 3 + 2], s_w[(ch + 3) * 3 + 2]);
        float4 sc11 = fma(w0, float4(r), fma(w1, float4(g_v), fma(w2, float4(b), param4<true>(packed, op.weights.y, ch))));
        store4(data, op.output_offset + poff + ch, t2 + (mish4(s1) + sc11) - 0.5f, op.mixed);
    }
}

kernel void mosr_tail_merge_sc11_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_out;
    threadgroup float s_w[MOSR_MAX_DIM * 3];
    threadgroup float lut[1];
    mosr_tail_merge_sc11_impl<half, false>(data, packed, rgb_in, nullptr, nullptr, op, tg, lane, s_w, lut);
}

kernel void mosr_tail_merge_sc11_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_out;
    threadgroup float s_w[MOSR_MAX_DIM * 3];
    threadgroup float lut[1];
    mosr_tail_merge_sc11_impl<float, false>(data, packed, rgb_in, nullptr, nullptr, op, tg, lane, s_w, lut);
}

kernel void mosr_tail_merge_sc11_tiled_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[MOSR_MAX_DIM * 3];
    threadgroup float lut[256];
    mosr_tail_merge_sc11_impl<half, true>(data, packed, nullptr, page_bytes, args_raw, op, tg, lane, s_w, lut);
}

kernel void mosr_tail_merge_sc11_tiled_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[MOSR_MAX_DIM * 3];
    threadgroup float lut[256];
    mosr_tail_merge_sc11_impl<float, true>(data, packed, nullptr, page_bytes, args_raw, op, tg, lane, s_w, lut);
}

// ============================================================================
// Norm: kind=0 mish+x-0.5+LN pair, kind=1 mish+x-0.5 only
// ============================================================================
template <typename T>
static void mosr_norm_impl(
    device T* data, device const uint* packed, constant Push& op, uint3 tg, uint lane, threadgroup float s_reduce[64]
) {
    int k = int(lane) & 3;
    int row = int(lane) >> 2;
    int base4 = row * 4;
    int p = int(tg.x) * 16 + row;
    bool valid = p < op.batch * op.h * op.w;
    int dim = op.output_channels;
    int chunks = (dim + 15) >> 4;

    if (op.kind == 1) {
        if (!valid) return;
        int idx = p * dim;
        for (int ch = k * 4; ch < dim; ch += 16) {
            store4(data, op.output_offset + idx + ch, mish4(mosr_load4(data, op.offsets.x + idx + ch)) + mosr_load4(data, op.offsets.y + idx + ch) - 0.5f, op.mixed);
        }
        return;
    }

    float4 v[8];
    float local_sum = 0.0f;
    if (valid) {
        int idx = p * dim;
        int ex = op.offsets.w + idx;
        for (int j = 0; j < chunks; ++j) {
            int ch = j * 16 + k * 4;
            float4 nx = float4(0.0f);
            if (ch < dim) {
                nx = mish4(mosr_load4(data, op.offsets.x + idx + ch)) + mosr_load4(data, op.offsets.y + idx + ch) - 0.5f;
                store4(data, ex + ch, nx, op.mixed);
                local_sum += nx.x + nx.y + nx.z + nx.w;
            }
            v[j] = nx;
        }
    }
    local_sum += simd_shuffle_xor(local_sum, 1);
    local_sum += simd_shuffle_xor(local_sum, 2);
    float mean = local_sum / float(dim);

    float local_var = 0.0f;
    if (valid) {
        for (int j = 0; j < chunks; ++j) {
            int ch = j * 16 + k * 4;
            if (ch < dim) {
                float4 d = v[j] - mean;
                v[j] = d;
                local_var += dot(d, d);
            }
        }
    }
    local_var += simd_shuffle_xor(local_var, 1);
    local_var += simd_shuffle_xor(local_var, 2);
    if (!valid) return;

    float var = local_var / float(dim);
    float inv_std = rsqrt(var + 1e-6f);
    (void)s_reduce; (void)base4;
    int dst = op.output_offset + p * dim;
    for (int j = 0; j < chunks; ++j) {
        int ch = j * 16 + k * 4;
        if (ch < dim) {
            store4(data, dst + ch, fma(v[j] * inv_std, param4<true>(packed, op.weights.x, ch), param4<true>(packed, op.weights.y, ch)), op.mixed);
        }
    }
}

kernel void mosr_norm_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float s_reduce[64];
    mosr_norm_impl<half>(data, packed, op, tg, lane, s_reduce);
}

kernel void mosr_norm_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float s_reduce[64];
    mosr_norm_impl<float>(data, packed, op, tg, lane, s_reduce);
}

// ============================================================================
// Fused MoSR fc1 Winograd F(2x2, 3x3) + GateSplit k0:
//   Each 8-ch SG holds an interleaved (g0..g3, v0..v3) pair.
//   - sg_n < plain_exp: writes mish(g)*v -> gate_buf[px * gate_c + (sg_n>>1)]
//   - sg_n >= plain_exp: writes mish(g) -> br_buf (4-ch planar) and v -> dw_in (4-ch planar)
// ============================================================================
static inline float4 mosr_bt_col(float4 d0, float4 d1, float4 d2, float4 d3, int u) {
    if (u == 0) return d0 - d2;
    if (u == 1) return d1 + d2;
    if (u == 2) return d2 - d1;
    return d1 - d3;
}

static inline void mosr_accum_row(
    float m0, float m1, float m2, float m3, int u,
    thread float& o00, thread float& o01, thread float& o10, thread float& o11
) {
    float t0 = m0 + m1 + m2;
    float t1 = m1 - m2 - m3;
    if (u == 0) { o00 += t0; o01 += t1; }
    else if (u == 1) { o00 += t0; o01 += t1; o10 += t0; o11 += t1; }
    else if (u == 2) { o00 += t0; o01 += t1; o10 -= t0; o11 -= t1; }
    else { o10 -= t0; o11 -= t1; }
}

template <typename T>
static inline void mosr_emit_fc1(
    device T* data,
    threadgroup float* sg_stage,
    int image, int py, int px, int h, int w, int s,
    bool is_plain, int lc,
    float b0, float b1, float bv0, float bv1,
    int gate_buf, int gate_c, int plain_col,
    int dw_in_buf, int br_buf, int slice, int pixels
) {
    if (py >= h || px >= w || lc >= 4) return;
    float4 g_v = float4(sg_stage[s] + b0, sg_stage[s + 1] + b1, 0.0f, 0.0f);
    float4 v_v = float4(sg_stage[s + 4] + bv0, sg_stage[s + 5] + bv1, 0.0f, 0.0f);
    if constexpr (is_same_v<T, half>) {
        g_v = float4(half4(g_v));
    }
    int px_idx = (image * h + py) * w + px;
    if (is_plain) {
        if constexpr (is_same_v<T, half>) {
            v_v = float4(half4(v_v));
        }
        float rx = mish_f(g_v.x) * v_v.x;
        float ry = mish_f(g_v.y) * v_v.y;
        int dst = gate_buf + px_idx * gate_c + plain_col + lc;
        if constexpr (is_same_v<T, half>) {
            *reinterpret_cast<device half2*>(data + dst) = half2(half(rx), half(ry));
        } else {
            *reinterpret_cast<device float2*>(data + dst) = float2(rx, ry);
        }
    } else {
        float gx = mish_f(g_v.x);
        float gy = mish_f(g_v.y);
        int po = (slice * pixels + px_idx) * 4 + lc;
        if constexpr (is_same_v<T, half>) {
            *reinterpret_cast<device half2*>(data + br_buf + po) = half2(half(gx), half(gy));
            *reinterpret_cast<device half2*>(data + dw_in_buf + po) = half2(half(v_v.x), half(v_v.y));
        } else {
            *reinterpret_cast<device float2*>(data + br_buf + po) = float2(gx, gy);
            *reinterpret_cast<device float2*>(data + dw_in_buf + po) = float2(v_v.x, v_v.y);
        }
    }
}

template <typename T, typename SGMat, bool FloatBias, int KT>
static void mosr_winograd_fc1_impl(
    device T* data, device const uint* packed, constant Push& op,
    uint3 tg, uint tid, uint sg_id, uint lane,
    threadgroup T* patch_raw, threadgroup T* V_raw
) {
    constexpr int MW_TX = 4;
    constexpr int MW_TY = 4;
    constexpr int MW_T = 16;
    constexpr int MW_IN = 10;
    constexpr int THREADS = 128;
    int tiles_x = (op.w + 1) / 2;
    int tiles_y = (op.h + 1) / 2;
    int bx = (tiles_x + MW_TX - 1) / MW_TX;
    int by = (tiles_y + MW_TY - 1) / MW_TY;
    int tile_bx = int(tg.x) % bx;
    int rem = int(tg.x) / bx;
    int tile_by = rem % by;
    int image = rem / by;
    if (image >= op.batch) return;

    int cout = op.output_channels;
    int n_base = int(tg.y) * 32;
    int sg_n = n_base + int(sg_id) * 8;
    bool sg_valid = (sg_n < cout);

    int origin_x = tile_bx * (2 * MW_TX);
    int origin_y = tile_by * (2 * MW_TY);
    int hw = op.h * op.w;
    int pixels = op.batch * hw;
    int cin = op.channels.x;
    int slice_elems = cout * cin;
    int in_base = op.offsets.x + image * hw * cin;

    threadgroup T (*patch)[MW_IN][KT] = reinterpret_cast<threadgroup T (*)[MW_IN][KT]>(patch_raw);
    threadgroup T (*V)[MW_T][KT] = reinterpret_cast<threadgroup T (*)[MW_T][KT]>(V_raw);
    device const T* U_base = reinterpret_cast<device const T*>(packed + (op.weights.x >> 2));

    float o00[2][2] = {{0, 0}, {0, 0}};
    float o01[2][2] = {{0, 0}, {0, 0}};
    float o10[2][2] = {{0, 0}, {0, 0}};
    float o11[2][2] = {{0, 0}, {0, 0}};

    constexpr int V4_PER_PX = KT / 4;
    constexpr int TOTAL_V4 = MW_IN * MW_IN * V4_PER_PX;
    constexpr int TX_STRIDE = KT / 4;
    constexpr int TX_TOTAL = MW_T * TX_STRIDE;

    for (int k0 = 0; k0 < cin; k0 += KT) {
        for (int i = int(tid); i < TOTAL_V4; i += THREADS) {
            int c4 = i % V4_PER_PX;
            int px_idx = i / V4_PER_PX;
            int lx = px_idx % MW_IN;
            int ly = px_idx / MW_IN;
            int y = origin_y + ly - 1;
            int x = origin_x + lx - 1;
            vec<T, 4> val = vec<T, 4>(0);
            int ch = k0 + c4 * 4;
            if (y >= 0 && y < op.h && x >= 0 && x < op.w) {
                int addr = in_base + (y * op.w + x) * cin + ch;
                if constexpr (is_same_v<T, half>) {
                    device const half2* p = reinterpret_cast<device const half2*>(data + addr);
                    val = vec<T, 4>(p[0], p[1]);
                } else {
                    val = *reinterpret_cast<device const float4*>(data + addr);
                }
            }
            *reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ly][lx][c4 * 4]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int u = 0; u < 4; ++u) {
            if (int(tid) < TX_TOTAL) {
                int tile_i = int(tid) / TX_STRIDE;
                int tch = (int(tid) % TX_STRIDE) * 4;
                int ty_l = (tile_i / MW_TX) * 2;
                int tx_l = (tile_i % MW_TX) * 2;
                float4 b[4];
                for (int ix = 0; ix < 4; ++ix) {
                    float4 r = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 0][tx_l + ix][tch]));
                    float4 s = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 1][tx_l + ix][tch]));
                    float4 q = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 2][tx_l + ix][tch]));
                    float4 p = float4(*reinterpret_cast<threadgroup vec<T, 4>*>(&patch[ty_l + 3][tx_l + ix][tch]));
                    b[ix] = mosr_bt_col(r, s, q, p, u);
                }
                *reinterpret_cast<threadgroup vec<T, 4>*>(&V[0][tile_i][tch]) = vec<T, 4>(b[0] - b[2]);
                *reinterpret_cast<threadgroup vec<T, 4>*>(&V[1][tile_i][tch]) = vec<T, 4>(b[1] + b[2]);
                *reinterpret_cast<threadgroup vec<T, 4>*>(&V[2][tile_i][tch]) = vec<T, 4>(b[2] - b[1]);
                *reinterpret_cast<threadgroup vec<T, 4>*>(&V[3][tile_i][tch]) = vec<T, 4>(b[1] - b[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float mv[2][4][2] = {};
            if (sg_valid) {
                for (int v = 0; v < 4; ++v) {
                    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    device const T* U_slice = U_base + (u * 4 + v) * slice_elems + sg_n * cin + k0;
                    #pragma clang loop unroll(full)
                    for (int k = 0; k < KT; k += 8) {
                        SGMat a0, a1, b;
                        simdgroup_load(a0, &V[v][0][k], KT, ulong2(0, 0), false);
                        simdgroup_load(a1, &V[v][8][k], KT, ulong2(0, 0), false);
                        simdgroup_load(b, U_slice + k, cin, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc0, a0, b, acc0);
                        simdgroup_multiply_accumulate(acc1, a1, b, acc1);
                    }
                    auto t0 = acc0.thread_elements();
                    auto t1 = acc1.thread_elements();
                    mv[0][v][0] = t0[0]; mv[0][v][1] = t0[1];
                    mv[1][v][0] = t1[0]; mv[1][v][1] = t1[1];
                }
                for (int mi = 0; mi < 2; ++mi) {
                    mosr_accum_row(mv[mi][0][0], mv[mi][1][0], mv[mi][2][0], mv[mi][3][0], u,
                                   o00[mi][0], o01[mi][0], o10[mi][0], o11[mi][0]);
                    mosr_accum_row(mv[mi][0][1], mv[mi][1][1], mv[mi][2][1], mv[mi][3][1], u,
                                   o00[mi][1], o01[mi][1], o10[mi][1], o11[mi][1]);
                }
            }
            if (!(k0 + KT >= cin && u == 3)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg_valid) return;
    constexpr int STAGE_CORNERS = (MW_IN * MW_IN * KT * int(sizeof(T)) >= 4 * 256 * 4) ? 4 : 2;
    threadgroup float* sg_stage = reinterpret_cast<threadgroup float*>(patch_raw) + sg_id * (STAGE_CORNERS * 64);
    int lr = int(lane) / 4;
    int lc = int(lane % 4) * 2;
    int st_idx = lr * 8 + lc;
    int col = sg_n + lc;
    float b0 = 0.0f, b1 = 0.0f, bv0 = 0.0f, bv1 = 0.0f;
    if (lc < 4) {
        b0 = param<FloatBias>(packed, op.weights.y, col);
        b1 = param<FloatBias>(packed, op.weights.y, col + 1);
        bv0 = param<FloatBias>(packed, op.weights.y, col + 4);
        bv1 = param<FloatBias>(packed, op.weights.y, col + 5);
    }

    int plain_exp = op.channels.z;
    bool is_plain = (sg_n < plain_exp);
    int gate_buf = op.offsets.y;
    int gate_c = op.channels.y;
    int plain_col = sg_n >> 1;
    int dw_in_buf = op.offsets.z;
    int dim = (cout - plain_exp) >> 1;
    int br_buf = dw_in_buf + dim * pixels;
    int slice = (sg_n - plain_exp) >> 3;

    for (int mi = 0; mi < 2; ++mi) {
        int tile = mi * 8 + lr;
        int py_t = origin_y + (tile / MW_TX) * 2;
        int px_t = origin_x + (tile % MW_TX) * 2;
        if constexpr (STAGE_CORNERS == 4) {
            simdgroup_float8x8 m0, m1, m2, m3;
            m0.thread_elements()[0] = o00[mi][0]; m0.thread_elements()[1] = o00[mi][1];
            m1.thread_elements()[0] = o01[mi][0]; m1.thread_elements()[1] = o01[mi][1];
            m2.thread_elements()[0] = o10[mi][0]; m2.thread_elements()[1] = o10[mi][1];
            m3.thread_elements()[0] = o11[mi][0]; m3.thread_elements()[1] = o11[mi][1];
            simdgroup_store(m0, sg_stage +   0, 8, ulong2(0, 0), false);
            simdgroup_store(m1, sg_stage +  64, 8, ulong2(0, 0), false);
            simdgroup_store(m2, sg_stage + 128, 8, ulong2(0, 0), false);
            simdgroup_store(m3, sg_stage + 192, 8, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int corner = 0; corner < 4; ++corner) {
                mosr_emit_fc1(data, sg_stage, image, py_t + (corner >> 1), px_t + (corner & 1), op.h, op.w,
                              corner * 64 + st_idx, is_plain, lc, b0, b1, bv0, bv1,
                              gate_buf, gate_c, plain_col, dw_in_buf, br_buf, slice, pixels);
            }
            if (mi == 0) simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                simdgroup_float8x8 m0, m1;
                if (half_idx == 0) {
                    m0.thread_elements()[0] = o00[mi][0]; m0.thread_elements()[1] = o00[mi][1];
                    m1.thread_elements()[0] = o01[mi][0]; m1.thread_elements()[1] = o01[mi][1];
                } else {
                    m0.thread_elements()[0] = o10[mi][0]; m0.thread_elements()[1] = o10[mi][1];
                    m1.thread_elements()[0] = o11[mi][0]; m1.thread_elements()[1] = o11[mi][1];
                }
                simdgroup_store(m0, sg_stage +  0, 8, ulong2(0, 0), false);
                simdgroup_store(m1, sg_stage + 64, 8, ulong2(0, 0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int ci = 0; ci < 2; ++ci) {
                    int corner = half_idx * 2 + ci;
                    mosr_emit_fc1(data, sg_stage, image, py_t + (corner >> 1), px_t + (corner & 1), op.h, op.w,
                                  ci * 64 + st_idx, is_plain, lc, b0, b1, bv0, bv1,
                                  gate_buf, gate_c, plain_col, dw_in_buf, br_buf, slice, pixels);
                }
                if (!(mi == 1 && half_idx == 1)) simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void mosr_winograd_fc1_k32_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[100 * 32];
    threadgroup half V[64 * 32];
    mosr_winograd_fc1_impl<half, simdgroup_half8x8, false, 32>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void mosr_winograd_fc1_k32_mixed(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[100 * 32];
    threadgroup half V[64 * 32];
    mosr_winograd_fc1_impl<half, simdgroup_half8x8, true, 32>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void mosr_winograd_fc1_k16_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[100 * 16];
    threadgroup half V[64 * 16];
    mosr_winograd_fc1_impl<half, simdgroup_half8x8, false, 16>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void mosr_winograd_fc1_k16_mixed(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half patch[100 * 16];
    threadgroup half V[64 * 16];
    mosr_winograd_fc1_impl<half, simdgroup_half8x8, true, 16>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

kernel void mosr_winograd_fc1_k16_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float patch[100 * 16];
    threadgroup float V[64 * 16];
    mosr_winograd_fc1_impl<float, simdgroup_float8x8, true, 16>(data, packed, op, tg, tid, sg_id, lane, patch, V);
}

// ============================================================================
// DwConv: 4-ch planar depthwise conv fused with * br and direct write into
// gate_buf[px * gate_c + plain + slice*4] (+ optional fc2_pad zeroing).
//   - k=7  FP16: 32x16 tile, 128 thr (4 rows/thr),  7.1 KB TG mem
//   - k=17 FP16: 32x16 tile, 128 thr (4 rows/thr), 14.6 KB TG mem (< 16 KB!)
//   - k=7  FP32: 32x8  tile,  64 thr (4 rows/thr),  8.5 KB TG mem (uniform L1 w)
//   - k=17 FP32: 16x8  tile,  32 thr (4 rows/thr), 12.3 KB TG mem (uniform L1 w)
// ============================================================================
template <int FIXED_K, int THREADS>
static void mosr_dw_conv_f16_impl(
    device half* data, device const uint* packed, constant Push& op, uint3 tg, uint lane,
    threadgroup half2* s_in0, threadgroup half2* s_in1,
    threadgroup half2* s_w0, threadgroup half2* s_w1
) {
    constexpr int TW = 32;
    constexpr int TH = 16;
    constexpr int ROWS_PER_THR = (TW * TH) / THREADS; // 2 for 256, 4 for 128
    constexpr int k = FIXED_K;
    constexpr int rad = k >> 1;
    int dim = op.channels.y;
    int slices = dim >> 2;
    int plane = op.h * op.w;
    int pixels = op.batch * plane;

    int tx_n = (op.w + TW - 1) / TW;
    int ty_n = (op.h + TH - 1) / TH;
    int g = int(tg.x);
    int slice = g % slices;
    int t = g / slices;
    int tx_t = t % tx_n;
    int ty_t = (t / tx_n) % ty_n;
    int n = t / (tx_n * ty_n);
    if (n >= op.batch) return;

    int tx0 = tx_t * TW;
    int ty0 = ty_t * TH;
    constexpr int hw = TW + k - 1;
    constexpr int hh = TH + k - 1;
    constexpr int ht = hw * hh;
    int sin_b = op.offsets.x + (slice * pixels + n * plane) * 4;
    for (int idx = int(lane); idx < ht; idx += THREADS) {
        int hy = idx / hw;
        int hx = idx - hy * hw;
        int iy = ty0 - rad + hy;
        int ix = tx0 - rad + hx;
        half2 v0 = half2(0.0h), v1 = half2(0.0h);
        if (iy >= 0 && iy < op.h && ix >= 0 && ix < op.w) {
            device const half2* hp = reinterpret_cast<device const half2*>(data + sin_b + (iy * op.w + ix) * 4);
            v0 = hp[0];
            v1 = hp[1];
        }
        s_in0[idx] = v0;
        s_in1[idx] = v1;
    }
    constexpr int taps = k * k;
    int wb = op.weights.x + slice * taps * 8;
    for (int idx = int(lane); idx < taps; idx += THREADS) {
        float4 wv = param4<false>(packed, wb, idx * 4);
        s_w0[idx] = half2(half(wv.x), half(wv.y));
        s_w1[idx] = half2(half(wv.z), half(wv.w));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int tx = int(lane) & 31;
    int ty = int(lane) >> 5;
    int x = tx0 + tx;
    int y0 = ty0 + ty * ROWS_PER_THR;
    half2 a0[ROWS_PER_THR], a1[ROWS_PER_THR];
    #pragma clang loop unroll(full)
    for (int i = 0; i < ROWS_PER_THR; ++i) { a0[i] = half2(0.0h); a1[i] = half2(0.0h); }
    int col_base = (ty * ROWS_PER_THR) * hw + tx;
    for (int kx = 0; kx < k; ++kx) {
        int col = col_base + kx;
        half2 p0[ROWS_PER_THR - 1], p1[ROWS_PER_THR - 1];
        #pragma clang loop unroll(full)
        for (int i = 0; i < ROWS_PER_THR - 1; ++i) {
            p0[i] = s_in0[col];
            p1[i] = s_in1[col];
            col += hw;
        }
        int wi = kx;
        #pragma clang loop unroll_count(4)
        for (int ky = 0; ky < k; ++ky) {
            half2 n0 = s_in0[col];
            half2 n1 = s_in1[col];
            col += hw;
            half2 w0 = s_w0[wi];
            half2 w1 = s_w1[wi];
            wi += k;
            #pragma clang loop unroll(full)
            for (int i = 0; i < ROWS_PER_THR - 1; ++i) {
                a0[i] = fma(p0[i], w0, a0[i]);
                a1[i] = fma(p1[i], w1, a1[i]);
            }
            a0[ROWS_PER_THR - 1] = fma(n0, w0, a0[ROWS_PER_THR - 1]);
            a1[ROWS_PER_THR - 1] = fma(n1, w1, a1[ROWS_PER_THR - 1]);
            #pragma clang loop unroll(full)
            for (int i = 0; i < ROWS_PER_THR - 2; ++i) {
                p0[i] = p0[i + 1];
                p1[i] = p1[i + 1];
            }
            p0[ROWS_PER_THR - 2] = n0;
            p1[ROWS_PER_THR - 2] = n1;
        }
    }
    if (x < op.w) {
        float4 bv = param4<true>(packed, op.weights.y, slice * 4);
        int brb = op.offsets.x + dim * pixels + (slice * pixels + n * plane) * 4;
        int gate_c = op.channels.z;
        int plain = op.weights.z;
        int pad = op.weights.w;
        int gate_base = op.output_offset + (n * plane) * gate_c + plain + slice * 4;
        bool emit_pad = (pad > 0 && slice == slices - 1);
        for (int i = 0; i < ROWS_PER_THR; ++i) {
            int y = y0 + i;
            if (y < op.h) {
                int px = y * op.w + x;
                int gp = gate_base + px * gate_c;
                float4 acc = float4(float2(a0[i]), float2(a1[i]));
                store4(data, gp, (acc + bv) * mosr_load4(data, brb + px * 4), op.mixed);
                if (emit_pad) {
                    for (int pc = 0; pc < pad; pc += 4) {
                        store4(data, gp + 4 + pc, float4(0.0f), op.mixed);
                    }
                }
            }
        }
    }
}

kernel void mosr_dw_conv_k7_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half2 s_in0[38 * 22];
    threadgroup half2 s_in1[38 * 22]; // 6,688 B total
    threadgroup half2 s_w0[49];
    threadgroup half2 s_w1[49];       //   392 B (total 7,080 B)
    mosr_dw_conv_f16_impl<7, 256>(data, packed, op, tg, lane, s_in0, s_in1, s_w0, s_w1);
}

kernel void mosr_dw_conv_k17_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half2 s_in0[48 * 32];
    threadgroup half2 s_in1[48 * 32]; // 12,288 B total
    threadgroup half2 s_w0[289];
    threadgroup half2 s_w1[289];      //  2,312 B (total 14,600 B < 16 KB!)
    mosr_dw_conv_f16_impl<17, 128>(data, packed, op, tg, lane, s_in0, s_in1, s_w0, s_w1);
}

template <int FIXED_K, int TW, int TH, int THREADS>
static void mosr_dw_conv_f32_impl(
    device float* data, device const uint* packed, constant Push& op, uint3 tg, uint lane,
    threadgroup float4* s_in
) {
    constexpr int k = FIXED_K;
    constexpr int rad = k >> 1;
    int dim = op.channels.y;
    int slices = dim >> 2;
    int plane = op.h * op.w;
    int pixels = op.batch * plane;

    int tx_n = (op.w + TW - 1) / TW;
    int ty_n = (op.h + TH - 1) / TH;
    int g = int(tg.x);
    int slice = g % slices;
    int t = g / slices;
    int tx_t = t % tx_n;
    int ty_t = (t / tx_n) % ty_n;
    int n = t / (tx_n * ty_n);
    if (n >= op.batch) return;

    int tx0 = tx_t * TW;
    int ty0 = ty_t * TH;
    constexpr int hw = TW + k - 1;
    constexpr int hh = TH + k - 1;
    constexpr int ht = hw * hh;
    int sin_b = op.offsets.x + (slice * pixels + n * plane) * 4;
    for (int idx = int(lane); idx < ht; idx += THREADS) {
        int hy = idx / hw;
        int hx = idx - hy * hw;
        int iy = ty0 - rad + hy;
        int ix = tx0 - rad + hx;
        float4 v = float4(0.0f);
        if (iy >= 0 && iy < op.h && ix >= 0 && ix < op.w) {
            v = *reinterpret_cast<device const float4*>(data + sin_b + (iy * op.w + ix) * 4);
        }
        s_in[idx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int tx = int(lane) & (TW - 1);
    int ty = int(lane) / TW;
    int x = tx0 + tx;
    int y0 = ty0 + (ty << 2);
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    constexpr int taps = k * k;
    int wb = op.weights.x + slice * taps * 16;
    int col_base = (ty << 2) * hw + tx;
    for (int kx = 0; kx < k; ++kx) {
        int col = col_base + kx;
        float4 r0 = s_in[col]; col += hw;
        float4 r1 = s_in[col]; col += hw;
        float4 r2 = s_in[col]; col += hw;
        int wi = kx;
        for (int ky = 0; ky < k; ++ky) {
            float4 r3 = s_in[col]; col += hw;
            float4 wv = param4<true>(packed, wb, wi * 4); wi += k;
            a0 = fma(r0, wv, a0);
            a1 = fma(r1, wv, a1);
            a2 = fma(r2, wv, a2);
            a3 = fma(r3, wv, a3);
            r0 = r1; r1 = r2; r2 = r3;
        }
    }
    if (x < op.w) {
        float4 bv = param4<true>(packed, op.weights.y, slice * 4);
        int brb = op.offsets.x + dim * pixels + (slice * pixels + n * plane) * 4;
        int gate_c = op.channels.z;
        int plain = op.weights.z;
        int pad = op.weights.w;
        int gate_base = op.output_offset + (n * plane) * gate_c + plain + slice * 4;
        bool emit_pad = (pad > 0 && slice == slices - 1);
        for (int i = 0; i < 4; ++i) {
            int y = y0 + i;
            if (y < op.h) {
                float4 acc = (i == 0) ? a0 : ((i == 1) ? a1 : ((i == 2) ? a2 : a3));
                int px = y * op.w + x;
                int gp = gate_base + px * gate_c;
                *reinterpret_cast<device float4*>(data + gp) = (acc + bv) * (*reinterpret_cast<device const float4*>(data + brb + px * 4));
                if (emit_pad) {
                    for (int pc = 0; pc < pad; pc += 4) {
                        *reinterpret_cast<device float4*>(data + gp + 4 + pc) = float4(0.0f);
                    }
                }
            }
        }
    }
}

kernel void mosr_dw_conv_k7_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float4 s_in[38 * 14]; // 8,512 B (< 16 KB)
    mosr_dw_conv_f32_impl<7, 32, 8, 64>(data, packed, op, tg, lane, s_in);
}

kernel void mosr_dw_conv_k17_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    // 2-ch float2, 32x16 tile, 128 thr (4 SGs, 4 rows/thr), s_w cached: 12,288 + 2,312 = 14,600 B (< 16 KB!)
    constexpr int TW = 32;
    constexpr int TH = 16;
    constexpr int k = 17;
    constexpr int rad = k >> 1;
    constexpr int hw = TW + k - 1; // 48
    constexpr int hh = TH + k - 1; // 32
    constexpr int ht = hw * hh;    // 1536
    constexpr int taps = k * k;    // 289
    threadgroup float2 s_in[ht];   // 12,288 B
    threadgroup float2 s_w[taps];  //  2,312 B

    int dim = op.channels.y;
    int slices = dim >> 2;
    int plane = op.h * op.w;
    int pixels = op.batch * plane;

    int tx_n = (op.w + TW - 1) / TW;
    int ty_n = (op.h + TH - 1) / TH;
    int g = int(tg.x);
    int half_slice = g & 1;
    int ch_off = half_slice * 2;
    int rem = g >> 1;
    int slice = rem % slices;
    int t = rem / slices;
    int tx_t = t % tx_n;
    int ty_t = (t / tx_n) % ty_n;
    int n = t / (tx_n * ty_n);
    if (n >= op.batch) return;

    int tx0 = tx_t * TW;
    int ty0 = ty_t * TH;
    int sin_b = op.offsets.x + (slice * pixels + n * plane) * 4 + ch_off;
    for (int idx = int(lane); idx < ht; idx += 128) {
        int hy = idx / hw;
        int hx = idx - hy * hw;
        int iy = ty0 - rad + hy;
        int ix = tx0 - rad + hx;
        float2 v = float2(0.0f);
        if (iy >= 0 && iy < op.h && ix >= 0 && ix < op.w) {
            v = *reinterpret_cast<device const float2*>(data + sin_b + (iy * op.w + ix) * 4);
        }
        s_in[idx] = v;
    }
    int wb = op.weights.x + slice * taps * 16;
    for (int idx = int(lane); idx < taps; idx += 128) {
        s_w[idx] = *reinterpret_cast<device const float2*>(packed + (wb >> 2) + idx * 4 + ch_off);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int tx = int(lane) & 31;
    int ty = int(lane) >> 5;
    int x = tx0 + tx;
    int y0 = ty0 + (ty << 2);
    float2 a0 = float2(0.0f), a1 = float2(0.0f), a2 = float2(0.0f), a3 = float2(0.0f);
    int col_base = (ty << 2) * hw + tx;
    for (int kx = 0; kx < k; ++kx) {
        int col = col_base + kx;
        float2 r0 = s_in[col]; col += hw;
        float2 r1 = s_in[col]; col += hw;
        float2 r2 = s_in[col]; col += hw;
        int wi = kx;
        #pragma clang loop unroll_count(4)
        for (int ky = 0; ky < k; ++ky) {
            float2 r3 = s_in[col]; col += hw;
            float2 wv = s_w[wi]; wi += k;
            a0 = fma(r0, wv, a0);
            a1 = fma(r1, wv, a1);
            a2 = fma(r2, wv, a2);
            a3 = fma(r3, wv, a3);
            r0 = r1; r1 = r2; r2 = r3;
        }
    }
    if (x < op.w) {
        float2 bv = *reinterpret_cast<device const float2*>(packed + (op.weights.y >> 2) + slice * 4 + ch_off);
        int brb = op.offsets.x + dim * pixels + (slice * pixels + n * plane) * 4 + ch_off;
        int gate_c = op.channels.z;
        int plain = op.weights.z;
        int pad = op.weights.w;
        int gate_base = op.output_offset + (n * plane) * gate_c + plain + slice * 4 + ch_off;
        bool emit_pad = (pad > 0 && half_slice == 1 && slice == slices - 1);
        for (int i = 0; i < 4; ++i) {
            int y = y0 + i;
            if (y < op.h) {
                float2 acc = (i == 0) ? a0 : ((i == 1) ? a1 : ((i == 2) ? a2 : a3));
                int px = y * op.w + x;
                int gp = gate_base + px * gate_c;
                *reinterpret_cast<device float2*>(data + gp) =
                    (acc + bv) * (*reinterpret_cast<device const float2*>(data + brb + px * 4));
                if (emit_pad) {
                    for (int pc = 0; pc < pad; pc += 4) {
                        *reinterpret_cast<device float4*>(data + gp + 2 + pc) = float4(0.0f);
                    }
                }
            }
        }
    }
}

// ============================================================================
// ShuffleOut (GPS folded, b=1): [N, h, w, up_ch] -> RGB [N, h*s, w*s]
// ============================================================================
template <typename T>
static void mosr_shuffle_out_impl(device const T* data, device float* rgb_out, constant Push& op, uint gid) {
    int h_out = op.h, w_out = op.w, plane = h_out * w_out;
    int i = int(gid);
    if (i >= op.batch * 3 * plane) return;
    int x = i % w_out;
    int y = (i / w_out) % h_out;
    int c = (i / plane) % 3;
    int n = i / (3 * plane);
    int s = op.weights.x;
    int up_ch = op.weights.z;
    int py = y / s, px = x / s;
    int sub = (y - py * s) * s + (x - px * s);
    rgb_out[op.output_offset + i] = load_act(data, op.offsets.x + ((n * op.input_h + py) * op.input_w + px) * up_ch + c * s * s + sub);
}

kernel void mosr_shuffle_out_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_in;
    mosr_shuffle_out_impl<half>(data, rgb_out, op, gid);
}

kernel void mosr_shuffle_out_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_in;
    mosr_shuffle_out_impl<float>(data, rgb_out, op, gid);
}

template <typename T>
static void mosr_shuffle_tiled_impl(
    device const T* data, device uchar* page_bytes, device const uint* args_raw,
    device float* planar_out, constant Push& op, uint3 tg, uint lane
) {
    device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
    const Record rec = get_record(args_raw, op.more[0].x);
    const TileGrid grid = rec.grid;
    int plane = op.h * op.w;
    int p = int(tg.x) * 64 + int(lane);
    if (p >= min(op.batch, rec.a[2]) * plane) return;
    int slot = p / plane;
    int rem = p - slot * plane;
    int y = rem / op.w;
    int x = rem - y * op.w;
    int s = op.weights.x;
    int ss = s * s;
    int up_ch = op.weights.z;
    int py = y / s, px = x / s;
    int sub = (y - py * s) * s + (x - px * s);
    int base = op.offsets.x + ((slot * op.input_h + py) * op.input_w + px) * up_ch + sub;
    float r = load_act(data, base + 0);
    float g = load_act(data, base + ss);
    float b = load_act(data, base + 2 * ss);
    if (op.scratch == 0) {
        int out_w = grid.width * grid.scale;
        int out_h = grid.height * grid.scale;
        uint tile = uint(rec.a[0]) + uint(slot);
        int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, grid.width,
                               grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even) * grid.scale;
        int top = tile_origin(grid.row + rec.a[1] + int(tile / uint(grid.columns)), grid.page_rows, grid.height,
                              grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even) * grid.scale;
        if (left + x >= out_w || top + y >= out_h) return;
        uint ob = uint(hdr->header[3]) + (uint(top + y) * uint(out_w) + uint(left + x)) * 3u;
        page_bytes[ob + 0u] = uchar(uint(rint(clamp(r, 0.0f, 1.0f) * 255.0f)));
        page_bytes[ob + 1u] = uchar(uint(rint(clamp(g, 0.0f, 1.0f) * 255.0f)));
        page_bytes[ob + 2u] = uchar(uint(rint(clamp(b, 0.0f, 1.0f) * 255.0f)));
    } else {
        int dst = op.output_offset + slot * 3 * plane + y * op.w + x;
        planar_out[dst] = r;
        planar_out[dst + plane] = g;
        planar_out[dst + 2 * plane] = b;
    }
}

kernel void mosr_shuffle_copy_tiled_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) { (void)packed; mosr_shuffle_tiled_impl<half>(data, page_bytes, args_raw, nullptr, op, tg, lane); }

kernel void mosr_shuffle_copy_tiled_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) { (void)packed; mosr_shuffle_tiled_impl<float>(data, page_bytes, args_raw, nullptr, op, tg, lane); }

kernel void mosr_shuffle_planar_tiled_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) { (void)packed; mosr_shuffle_tiled_impl<half>(data, page_bytes, args_raw, planar_out, op, tg, lane); }

kernel void mosr_shuffle_planar_tiled_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) { (void)packed; mosr_shuffle_tiled_impl<float>(data, page_bytes, args_raw, planar_out, op, tg, lane); }

// ============================================================================
// DySample bilinear grid sample (mosr_t)
// ============================================================================
template <typename T>
static void mosr_dysample_impl(device T* data, constant Push& op, uint gid) {
    int a = op.weights.x, b = op.weights.y, gch = op.weights.z;
    bool vec_path = op.weights.w != 0;
    int R = op.input_h, S = op.input_w, dim = op.output_channels, off_ch = op.channels.y;
    int pixels_out = op.batch * op.h * op.w;
    int idx = int(gid);
    if (vec_path) {
        int q4 = dim >> 2;
        if (idx >= pixels_out * q4) return;
        int p = idx / q4;
        int cb = (idx - p * q4) << 2;
        int x = p % op.w, y = (p / op.w) % op.h, n = p / (op.h * op.w);
        int grp = cb / gch;
        int py = y / a, px = x / a, sub = (y - py * a) * a + (x - px * a), aa = a * a;
        int ob = ((n * R + py) * S + px) * off_ch;
        int cx = grp * aa + sub, cy = (b + grp) * aa + sub;
        float ox = load_act(data, op.offsets.y + ob + cx);
        float oy = load_act(data, op.offsets.y + ob + cy);
        float sx = load_act(data, op.offsets.z + ob + cx);
        float sy = load_act(data, op.offsets.z + ob + cy);
        float2 pos = clamp((float2(x, y) + 0.5f) / float(a) - 0.5f + 0.5f * float2(ox * sigmoid_f(sx), oy * sigmoid_f(sy)),
                           float2(0.0f), float2(float(S - 1), float(R - 1)));
        int x0 = int(floor(pos.x)), y0 = int(floor(pos.y));
        int x1 = min(x0 + 1, S - 1), y1 = min(y0 + 1, R - 1);
        float fx = pos.x - float(x0), fy = pos.y - float(y0);
        int r0 = op.offsets.x + ((n * R + y0) * S) * dim + cb;
        int r1 = op.offsets.x + ((n * R + y1) * S) * dim + cb;
        float4 v00 = mosr_load4(data, r0 + x0 * dim), v01 = mosr_load4(data, r0 + x1 * dim);
        float4 v10 = mosr_load4(data, r1 + x0 * dim), v11 = mosr_load4(data, r1 + x1 * dim);
        store4(data, op.output_offset + p * dim + cb, mix(mix(v00, v01, fx), mix(v10, v11, fx), fy), op.mixed);
    } else {
        if (idx >= pixels_out * dim) return;
        int p = idx / dim, c = idx - p * dim;
        int x = p % op.w, y = (p / op.w) % op.h, n = p / (op.h * op.w);
        int grp = c / gch;
        int py = y / a, px = x / a, sub = (y - py * a) * a + (x - px * a), aa = a * a;
        int ob = ((n * R + py) * S + px) * off_ch;
        int cx = grp * aa + sub, cy = (b + grp) * aa + sub;
        float ox = load_act(data, op.offsets.y + ob + cx);
        float oy = load_act(data, op.offsets.y + ob + cy);
        float sx = load_act(data, op.offsets.z + ob + cx);
        float sy = load_act(data, op.offsets.z + ob + cy);
        float2 pos = clamp((float2(x, y) + 0.5f) / float(a) - 0.5f + 0.5f * float2(ox * sigmoid_f(sx), oy * sigmoid_f(sy)),
                           float2(0.0f), float2(float(S - 1), float(R - 1)));
        int x0 = int(floor(pos.x)), y0 = int(floor(pos.y));
        int x1 = min(x0 + 1, S - 1), y1 = min(y0 + 1, R - 1);
        float fx = pos.x - float(x0), fy = pos.y - float(y0);
        int r0 = op.offsets.x + ((n * R + y0) * S) * dim + c;
        int r1 = op.offsets.x + ((n * R + y1) * S) * dim + c;
        float v00 = load_act(data, r0 + x0 * dim), v01 = load_act(data, r0 + x1 * dim);
        float v10 = load_act(data, r1 + x0 * dim), v11 = load_act(data, r1 + x1 * dim);
        store_act(data, op.output_offset + p * dim + c, mix(mix(v00, v01, fx), mix(v10, v11, fx), fy), op.mixed);
    }
}

kernel void mosr_dysample_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) { (void)packed; (void)rgb_in; (void)rgb_out; mosr_dysample_impl<half>(data, op, gid); }

kernel void mosr_dysample_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) { (void)packed; (void)rgb_in; (void)rgb_out; mosr_dysample_impl<float>(data, op, gid); }

// ============================================================================
// DysEnd: 1x1 dim->3 RGB (planar and fused tiled copy/planar)
// ============================================================================
template <typename T, int Mode> // 0=planar, 1=tiled copy, 2=tiled planar
static void mosr_dys_end_impl(
    device const T* data, device const uint* packed,
    device uchar* page_bytes, device const uint* args_raw, device float* rgb_out,
    constant Push& op, uint3 tg, uint lane,
    threadgroup float* s_w
) {
    int dim = op.channels.x;
    for (int i = int(lane); i < 3 * dim; i += 64) s_w[i] = param_f32(packed, op.weights.x, i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int plane = op.h * op.w;
    int p = int(tg.x) * 64 + int(lane);
    int limit = op.batch * plane;
    if constexpr (Mode != 0) {
        const Record rec = get_record(args_raw, op.more[0].x);
        limit = min(op.batch, rec.a[2]) * plane;
    }
    if (p >= limit) return;
    int bi = op.offsets.x + p * dim;
    float r = param_f32(packed, op.weights.y, 0);
    float g = param_f32(packed, op.weights.y, 1);
    float b = param_f32(packed, op.weights.y, 2);
    for (int ch = 0; ch < dim; ch += 4) {
        float4 v = mosr_load4(data, bi + ch);
        r += dot(v, float4(s_w[ch + 0], s_w[ch + 1], s_w[ch + 2], s_w[ch + 3]));
        g += dot(v, float4(s_w[dim + ch + 0], s_w[dim + ch + 1], s_w[dim + ch + 2], s_w[dim + ch + 3]));
        b += dot(v, float4(s_w[2 * dim + ch + 0], s_w[2 * dim + ch + 1], s_w[2 * dim + ch + 2], s_w[2 * dim + ch + 3]));
    }
    int slot = p / plane;
    int yx = p - slot * plane;
    if constexpr (Mode == 1) {
        device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
        const Record rec = get_record(args_raw, op.more[0].x);
        const TileGrid grid = rec.grid;
        int y = yx / op.w, x = yx - y * op.w;
        int out_w = grid.width * grid.scale, out_h = grid.height * grid.scale;
        uint tile = uint(rec.a[0]) + uint(slot);
        int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, grid.width,
                               grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even) * grid.scale;
        int top = tile_origin(grid.row + rec.a[1] + int(tile / uint(grid.columns)), grid.page_rows, grid.height,
                              grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even) * grid.scale;
        if (left + x >= out_w || top + y >= out_h) return;
        uint ob = uint(hdr->header[3]) + (uint(top + y) * uint(out_w) + uint(left + x)) * 3u;
        page_bytes[ob + 0u] = uchar(uint(rint(clamp(r, 0.0f, 1.0f) * 255.0f)));
        page_bytes[ob + 1u] = uchar(uint(rint(clamp(g, 0.0f, 1.0f) * 255.0f)));
        page_bytes[ob + 2u] = uchar(uint(rint(clamp(b, 0.0f, 1.0f) * 255.0f)));
    } else {
        int dst = op.output_offset + slot * 3 * plane + yx;
        rgb_out[dst] = r;
        rgb_out[dst + plane] = g;
        rgb_out[dst + 2 * plane] = b;
    }
}

kernel void mosr_dys_end_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in;
    threadgroup float s_w[MOSR_MAX_DIM * 3];
    mosr_dys_end_impl<half, 0>(data, packed, nullptr, nullptr, rgb_out, op, tg, lane, s_w);
}

kernel void mosr_dys_end_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in;
    threadgroup float s_w[MOSR_MAX_DIM * 3];
    mosr_dys_end_impl<float, 0>(data, packed, nullptr, nullptr, rgb_out, op, tg, lane, s_w);
}

kernel void mosr_dys_end_copy_tiled_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[MOSR_MAX_DIM * 3];
    mosr_dys_end_impl<half, 1>(data, packed, page_bytes, args_raw, nullptr, op, tg, lane, s_w);
}

kernel void mosr_dys_end_copy_tiled_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[MOSR_MAX_DIM * 3];
    mosr_dys_end_impl<float, 1>(data, packed, page_bytes, args_raw, nullptr, op, tg, lane, s_w);
}

kernel void mosr_dys_end_planar_tiled_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[MOSR_MAX_DIM * 3];
    mosr_dys_end_impl<half, 2>(data, packed, page_bytes, args_raw, planar_out, op, tg, lane, s_w);
}

kernel void mosr_dys_end_planar_tiled_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[MOSR_MAX_DIM * 3];
    mosr_dys_end_impl<float, 2>(data, packed, page_bytes, args_raw, planar_out, op, tg, lane, s_w);
}
