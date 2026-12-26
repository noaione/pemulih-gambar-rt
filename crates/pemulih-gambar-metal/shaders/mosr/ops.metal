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

    s_reduce[lane] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (s_reduce[base4] + s_reduce[base4 + 1] + s_reduce[base4 + 2] + s_reduce[base4 + 3]) / float(dim);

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
    s_reduce[lane] = local_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!valid) return;

    float var = (s_reduce[base4] + s_reduce[base4 + 1] + s_reduce[base4 + 2] + s_reduce[base4 + 3]) / float(dim);
    float inv_std = rsqrt(var + 1e-6f);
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
    s_reduce[lane] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (s_reduce[base4] + s_reduce[base4 + 1] + s_reduce[base4 + 2] + s_reduce[base4 + 3]) / float(dim);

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
    s_reduce[lane] = local_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!valid) return;

    float var = (s_reduce[base4] + s_reduce[base4 + 1] + s_reduce[base4 + 2] + s_reduce[base4 + 3]) / float(dim);
    float inv_std = rsqrt(var + 1e-6f);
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
// GateSplit (kind=0 split, kind=1 merge with optional zero-pad channels.z)
// ============================================================================
template <typename T>
static void mosr_gate_split_impl(device T* data, constant Push& op, uint3 tg, uint lane) {
    int t4 = int(lane) & 3;
    int p = int(tg.x) * 16 + (int(lane) >> 2);
    int pixels = op.batch * op.h * op.w;
    if (p >= pixels) return;
    int plain = op.weights.x;
    int dim = op.weights.y;
    int plain_q = plain >> 2;
    int dim_q = dim >> 2;

    if (op.kind == 1) {
        int gate_stride = op.output_channels;
        int pad_q = (op.channels.z >> 2);
        int pb = op.offsets.x + p * plain;
        int db = op.offsets.y;
        int gb = op.output_offset + p * gate_stride;
        for (int q = t4; q < plain_q; q += 4) {
            store4(data, gb + q * 4, mosr_load4(data, pb + q * 4), op.mixed);
        }
        for (int q = t4; q < dim_q; q += 4) {
            int slice = q >> 1;
            int hi = (q & 1) << 2;
            store4(data, gb + plain + q * 4, mosr_load4(data, db + (slice * pixels + p) * 8 + hi), op.mixed);
        }
        for (int q = t4; q < pad_q; q += 4) {
            store4(data, gb + plain + dim + q * 4, float4(0.0f), op.mixed);
        }
        return;
    }

    int fc_c = op.channels.x;
    int hidden = op.weights.z;
    int fcb = op.offsets.x + p * fc_c;
    int pb = op.output_offset + p * plain;
    int dwi = op.offsets.w;
    int brb = dwi + dim * pixels;
    for (int q = t4; q < plain_q; q += 4) {
        int off = q * 4;
        store4(data, pb + off, mish4(mosr_load4(data, fcb + off)) * mosr_load4(data, fcb + hidden + off), op.mixed);
    }
    for (int q = t4; q < dim_q; q += 4) {
        int off = q * 4;
        int slice = q >> 1;
        int hi = (q & 1) << 2;
        int po = (slice * pixels + p) * 8 + hi;
        store4(data, brb + po, mish4(mosr_load4(data, fcb + plain + off)), op.mixed);
        store4(data, dwi + po, mosr_load4(data, fcb + hidden + plain + off), op.mixed);
    }
}

kernel void mosr_gate_split_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed; (void)rgb_in; (void)rgb_out;
    mosr_gate_split_impl<half>(data, op, tg, lane);
}

kernel void mosr_gate_split_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed; (void)rgb_in; (void)rgb_out;
    mosr_gate_split_impl<float>(data, op, tg, lane);
}

// ============================================================================
// DwConv: coalesced 8-ch planar depthwise conv fused with * br_mish
// ============================================================================
template <int FIXED_K>
static void mosr_dw_conv_f16_impl(
    device half* data, device const uint* packed, constant Push& op, uint3 tg, uint lane,
    threadgroup half4 (*s_in)[2], threadgroup half4 (*s_w)[2]
) {
    constexpr int TW = 32;
    constexpr int TH = 16;
    int k = FIXED_K > 0 ? FIXED_K : op.kernel_size;
    int rad = k >> 1;
    int dim = op.channels.y;
    int slices = dim >> 3;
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
    int hw = TW + k - 1;
    int hh = TH + k - 1;
    int ht = hw * hh;
    int sin_b = op.offsets.x + (slice * pixels + n * plane) * 8;
    for (int idx = int(lane); idx < ht; idx += 256) {
        int hy = idx / hw;
        int hx = idx - hy * hw;
        int iy = ty0 - rad + hy;
        int ix = tx0 - rad + hx;
        half4 v0 = half4(0.0h), v1 = half4(0.0h);
        if (iy >= 0 && iy < op.h && ix >= 0 && ix < op.w) {
            int p = sin_b + (iy * op.w + ix) * 8;
            device const half2* hp = reinterpret_cast<device const half2*>(data + p);
            v0 = half4(hp[0], hp[1]);
            v1 = half4(hp[2], hp[3]);
        }
        s_in[idx][0] = v0;
        s_in[idx][1] = v1;
    }
    int taps = k * k;
    int wb = op.weights.x + slice * taps * 16;
    for (int idx = int(lane); idx < taps; idx += 256) {
        s_w[idx][0] = half4(param4<false>(packed, wb, idx * 8));
        s_w[idx][1] = half4(param4<false>(packed, wb, idx * 8 + 4));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int tx = int(lane) & 31;
    int ty = int(lane) >> 5;
    int x = tx0 + tx;
    int y0 = ty0 + (ty << 1);
    int y1 = y0 + 1;
    half4 a00 = half4(0.0h), a01 = half4(0.0h), a10 = half4(0.0h), a11 = half4(0.0h);
    int col_base = (ty << 1) * hw + tx;
    for (int kx = 0; kx < k; ++kx) {
        int col = col_base + kx;
        half4 c0 = s_in[col][0], c1 = s_in[col][1];
        int wi = kx;
        for (int ky = 0; ky < k; ++ky) {
            col += hw;
            half4 n0 = s_in[col][0], n1 = s_in[col][1];
            half4 w0 = s_w[wi][0], w1 = s_w[wi][1];
            a00 = fma(c0, w0, a00); a01 = fma(c1, w1, a01);
            a10 = fma(n0, w0, a10); a11 = fma(n1, w1, a11);
            c0 = n0; c1 = n1;
            wi += k;
        }
    }
    if (x < op.w) {
        float4 b0 = param4<true>(packed, op.weights.y, slice * 8);
        float4 b1 = param4<true>(packed, op.weights.y, slice * 8 + 4);
        int brb = op.offsets.x + dim * pixels + (slice * pixels + n * plane) * 8;
        int outb = op.output_offset + (slice * pixels + n * plane) * 8;
        if (y0 < op.h) {
            int p0 = (y0 * op.w + x) * 8;
            store4(data, outb + p0, (float4(a00) + b0) * mosr_load4(data, brb + p0), op.mixed);
            store4(data, outb + p0 + 4, (float4(a01) + b1) * mosr_load4(data, brb + p0 + 4), op.mixed);
        }
        if (y1 < op.h) {
            int p1 = (y1 * op.w + x) * 8;
            store4(data, outb + p1, (float4(a10) + b0) * mosr_load4(data, brb + p1), op.mixed);
            store4(data, outb + p1 + 4, (float4(a11) + b1) * mosr_load4(data, brb + p1 + 4), op.mixed);
        }
    }
}

kernel void mosr_dw_conv_k7_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half4 s_in[836][2];
    threadgroup half4 s_w[49][2];
    mosr_dw_conv_f16_impl<7>(data, packed, op, tg, lane, s_in, s_w);
}

kernel void mosr_dw_conv_k17_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half4 s_in[1536][2];
    threadgroup half4 s_w[289][2];
    mosr_dw_conv_f16_impl<17>(data, packed, op, tg, lane, s_in, s_w);
}

kernel void mosr_dw_conv_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    constexpr int TW = 16;
    constexpr int TH = 8;
    threadgroup float4 s_in[768][2];
    int k = op.kernel_size;
    int rad = k >> 1;
    int dim = op.channels.y;
    int slices = dim >> 3;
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
    int hw = TW + k - 1;
    int hh = TH + k - 1;
    int ht = hw * hh;
    int sin_b = op.offsets.x + (slice * pixels + n * plane) * 8;
    for (int idx = int(lane); idx < ht; idx += 128) {
        int hy = idx / hw;
        int hx = idx - hy * hw;
        int iy = ty0 - rad + hy;
        int ix = tx0 - rad + hx;
        float4 v0 = float4(0.0f), v1 = float4(0.0f);
        if (iy >= 0 && iy < op.h && ix >= 0 && ix < op.w) {
            int p = sin_b + (iy * op.w + ix) * 8;
            v0 = mosr_load4(data, p);
            v1 = mosr_load4(data, p + 4);
        }
        s_in[idx][0] = v0;
        s_in[idx][1] = v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int tx = int(lane) & 15;
    int ty = int(lane) >> 4;
    int x = tx0 + tx;
    int y = ty0 + ty;
    float4 a0 = param4<true>(packed, op.weights.y, slice * 8);
    float4 a1 = param4<true>(packed, op.weights.y, slice * 8 + 4);
    int taps = k * k;
    int wb = op.weights.x + slice * taps * 32;
    int rb = ty * hw + tx;
    for (int ky = 0; ky < k; ++ky) {
        int row = rb + ky * hw;
        int tb = ky * k;
        for (int kx = 0; kx < k; ++kx) {
            int tap = tb + kx;
            a0 = fma(s_in[row + kx][0], param4<true>(packed, wb, tap * 8), a0);
            a1 = fma(s_in[row + kx][1], param4<true>(packed, wb, tap * 8 + 4), a1);
        }
    }
    if (x < op.w && y < op.h) {
        int po = (n * plane + y * op.w + x) * 8 + slice * pixels * 8;
        int brb = op.offsets.x + dim * pixels + po;
        int outb = op.output_offset + po;
        store4(data, outb, a0 * mosr_load4(data, brb), op.mixed);
        store4(data, outb + 4, a1 * mosr_load4(data, brb + 4), op.mixed);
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
