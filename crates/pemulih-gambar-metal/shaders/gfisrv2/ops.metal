#include "../common/fft_stockham.h"
#include "../common/tiling_helpers.h"

// GFISRv2 Metal kernels (exact port of shaders/gfisrv2/*.comp, reusing fft_run_stockham):
// - gfisrv2_input_conv_norm{,_tiled}_{f16,f32}
// - gfisrv2_norm_{f16,f32}
// - gfisrv2_silu_{f16,f32}, gfisrv2_add_{f16,f32}
// - gfisrv2_shuffle_{out,copy_tiled,planar_tiled}_{f16,f32}
// - gfisrv2_fft_{f16,f32}       (FP32 spectrum in buffer(3)=fp32_buf)
// - gfisrv2_spectral            (FP32 RMSNorm60 -> 3x3 DW + res -> 1x1 -> GELU)
// - gfisrv2_gate_{f16,f32}      (plain + RMSNorm30(fourier) + 3x3/1x11/11x1 DW branches)

template <typename T>
static inline float4 gf2_load4(device const T* data, int idx) {
    if constexpr (is_same_v<T, half>) {
        device const half2* p = reinterpret_cast<device const half2*>(data + idx);
        return float4(float2(p[0]), float2(p[1]));
    } else {
        return *reinterpret_cast<device const float4*>(data + idx);
    }
}

static inline float4 gf2_silu4(float4 x) {
    return x / (float4(1.0f) + fast::exp(-x));
}

// ============================================================================
// InputConvNorm (48 ch, 3x3 zero-pad + RMSNorm -> output_offset, init -> offsets.w)
// ============================================================================
template <typename T, bool Tiled>
static void gf2_input_conv_norm_impl(
    device T* data, device const uint* packed,
    device const float* rgb_in, device const uchar* page_bytes, device const uint* args_raw,
    constant Push& op, uint3 tg, uint lane,
    threadgroup float* s_w, threadgroup float* lut
) {
    for (int i = int(lane); i < 48 * 27; i += 64) s_w[i] = param_f32(packed, op.weights.x, i);
    if constexpr (Tiled) {
        device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
        for (uint i = lane; i < 256u; i += 64u) lut[i] = hdr->table[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int p = int(tg.x) * 64 + int(lane);
    int H = op.h, W = op.w;
    if (p >= op.batch * H * W) return;
    int x = p % W;
    int y = (p / W) % H;
    int n = p / (H * W);
    if constexpr (Tiled) {
        const Record rec = get_record(args_raw, op.more[0].x);
        if (n >= rec.a[2]) return;
    }

    float taps[27];
    if constexpr (Tiled) {
        device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
        const Record rec = get_record(args_raw, op.more[0].x);
        const TileGrid grid = rec.grid;
        uint tile = uint(rec.a[0]) + uint(n);
        int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, grid.width,
                               grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even);
        int top = tile_origin(grid.row + rec.a[1] + int(tile / uint(grid.columns)), grid.page_rows, grid.height,
                              grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even);
        bool edge_padding = grid.overlap != 0 || grid.context != 0 || grid.replicate != 0;
        for (int c = 0; c < 3; ++c) {
            for (int ky = 0; ky < 3; ++ky) {
                int py = y + ky - 1;
                bool y_ok = (py >= 0 && py < H);
                int sy_in = y_ok ? (top - grid.context + py) : 0;
                int sy = y_ok ? page_coordinate(sy_in, grid.height, grid.flush_edges != 0) : 0;
                for (int kx = 0; kx < 3; ++kx) {
                    int px = x + kx - 1;
                    float v = 0.0f;
                    if (y_ok && px >= 0 && px < W) {
                        int sx_in = left - grid.context + px;
                        int sx = page_coordinate(sx_in, grid.width, grid.flush_edges != 0);
                        if (edge_padding || (sx == sx_in && sy == sy_in)) {
                            uint src = uint(hdr->header[0]) + (uint(sy) * uint(grid.width) + uint(sx)) * 3u;
                            v = lut[uint(page_bytes[src + uint(c)])];
                        } else {
                            v = lut[uint(grid.background)];
                        }
                    }
                    taps[(c * 3 + ky) * 3 + kx] = v;
                }
            }
        }
    } else {
        int plane = H * W;
        for (int c = 0; c < 3; ++c) {
            int cb = op.offsets.x + (n * 3 + c) * plane;
            for (int ky = 0; ky < 3; ++ky) {
                int py = y + ky - 1;
                for (int kx = 0; kx < 3; ++kx) {
                    int px = x + kx - 1;
                    bool inside = (py >= 0 && py < H && px >= 0 && px < W);
                    taps[(c * 3 + ky) * 3 + kx] = inside ? rgb_in[cb + py * W + px] : 0.0f;
                }
            }
        }
    }

    float values[48];
    float sum = 0.0f;
    for (int c = 0; c < 48; ++c) {
        float acc = 0.0f;
        int wb = c * 27;
        for (int t = 0; t < 27; ++t) acc = fma(s_w[wb + t], taps[t], acc);
        float v = acc + param_f32(packed, op.weights.y, c);
        if constexpr (is_same_v<T, half>) {
            v = float(half(v));
        } else {
            v = rounded_if_mixed(v, op.mixed);
        }
        values[c] = v;
        sum = fma(v, v, sum);
    }

    int init_dst = op.offsets.w + p * 48;
    for (int c = 0; c < 48; c += 4) {
        store4(data, init_dst + c, float4(values[c], values[c + 1], values[c + 2], values[c + 3]), op.mixed);
    }
    float inv = 1.0f / (sqrt(sum) * rsqrt(48.0f) + 1e-6f);
    int norm_dst = op.output_offset + p * 48;
    for (int c = 0; c < 48; c += 4) {
        float4 val = float4(values[c], values[c + 1], values[c + 2], values[c + 3]) * inv;
        store4(data, norm_dst + c, fma(val, param4<true>(packed, op.weights.z, c), param4<true>(packed, op.weights.w, c)), op.mixed);
    }
}

kernel void gfisrv2_input_conv_norm_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_out;
    threadgroup float s_w[48 * 27];
    threadgroup float lut[1];
    gf2_input_conv_norm_impl<half, false>(data, packed, rgb_in, nullptr, nullptr, op, tg, lane, s_w, lut);
}

kernel void gfisrv2_input_conv_norm_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_out;
    threadgroup float s_w[48 * 27];
    threadgroup float lut[1];
    gf2_input_conv_norm_impl<float, false>(data, packed, rgb_in, nullptr, nullptr, op, tg, lane, s_w, lut);
}

kernel void gfisrv2_input_conv_norm_tiled_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[48 * 27];
    threadgroup float lut[256];
    gf2_input_conv_norm_impl<half, true>(data, packed, nullptr, page_bytes, args_raw, op, tg, lane, s_w, lut);
}

kernel void gfisrv2_input_conv_norm_tiled_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[48 * 27];
    threadgroup float lut[256];
    gf2_input_conv_norm_impl<float, true>(data, packed, nullptr, page_bytes, args_raw, op, tg, lane, s_w, lut);
}

// ============================================================================
// Norm: state + silu(update)*gamma, optional RMSNorm48 (simd_shuffle_xor)
// ============================================================================
template <typename T>
static void gf2_norm_impl(device T* data, device const uint* packed, constant Push& op, uint3 tg, uint lane) {
    int k = int(lane) & 3;
    int row = int(lane) >> 2;
    int p = int(tg.x) * 16 + row;
    bool valid = p < op.batch * op.h * op.w;
    int idx = p * 48 + k * 12;

    float4 s[3];
    float sum = 0.0f;
    for (int j = 0; j < 3; ++j) {
        s[j] = float4(0.0f);
        if (valid) {
            int c = idx + 4 * j;
            s[j] = fma(gf2_silu4(gf2_load4(data, op.offsets.x + c)),
                       param4<true>(packed, op.weights.x, k * 12 + 4 * j),
                       gf2_load4(data, op.offsets.y + c));
            if constexpr (is_same_v<T, half>) {
                s[j] = float4(half4(s[j]));
            }
            sum += dot(s[j], s[j]);
        }
    }
    if (op.kind == 1) {
        if (valid) {
            for (int j = 0; j < 3; ++j) store4(data, op.output_offset + idx + 4 * j, s[j], op.mixed);
        }
        return;
    }
    if (valid) {
        for (int j = 0; j < 3; ++j) store4(data, op.offsets.w + idx + 4 * j, s[j], op.mixed);
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    if (!valid) return;
    float inv = 1.0f / (sqrt(sum) * rsqrt(48.0f) + 1e-6f);
    for (int j = 0; j < 3; ++j) {
        int c = k * 12 + 4 * j;
        store4(data, op.output_offset + idx + 4 * j,
               fma(s[j] * inv, param4<true>(packed, op.weights.y, c), param4<true>(packed, op.weights.z, c)), op.mixed);
    }
}

kernel void gfisrv2_norm_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) { (void)rgb_in; (void)fp32_buf; gf2_norm_impl<half>(data, packed, op, tg, lane); }

kernel void gfisrv2_norm_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) { (void)rgb_in; (void)fp32_buf; gf2_norm_impl<float>(data, packed, op, tg, lane); }

// ============================================================================
// Silu / Add elementwise
// ============================================================================
template <typename T>
static void gf2_silu_add_impl(device T* data, constant Push& op, uint gid) {
    int elems = op.batch * op.h * op.w * op.output_channels;
    if constexpr (is_same_v<T, half>) {
        int i = int(gid) << 2;
        if (i >= elems) return;
        float4 a = gf2_load4(data, op.offsets.x + i);
        store4(data, op.output_offset + i, op.kind == 1 ? gf2_silu4(a) : a + gf2_load4(data, op.offsets.y + i), op.mixed);
    } else {
        int i = int(gid);
        if (i >= elems) return;
        float a = data[op.offsets.x + i];
        data[op.output_offset + i] = rounded_if_mixed(op.kind == 1 ? (a / (1.0f + fast::exp(-a))) : (a + data[op.offsets.y + i]), op.mixed);
    }
}

kernel void gfisrv2_silu_add_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) { (void)packed; (void)rgb_in; (void)fp32_buf; gf2_silu_add_impl<half>(data, op, gid); }

kernel void gfisrv2_silu_add_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) { (void)packed; (void)rgb_in; (void)fp32_buf; gf2_silu_add_impl<float>(data, op, gid); }

// ============================================================================
// ShuffleOut (4x): [N, H, W, 48] -> [N, 3, 4H, 4W] (planar, copy, planar_tiled)
// ============================================================================
template <typename T>
static void gf2_shuffle_out_impl(device const T* data, device float* rgb_out, constant Push& op, uint gid) {
    int h_out = op.h, w_out = op.w, plane = h_out * w_out;
    int i = int(gid);
    if (i >= op.batch * 3 * plane) return;
    int x = i % w_out;
    int y = (i / w_out) % h_out;
    int c = (i / plane) % 3;
    int n = i / (3 * plane);
    int lane_ch = c * 16 + (y & 3) * 4 + (x & 3);
    rgb_out[op.output_offset + i] = load_act(data, op.offsets.x + ((n * op.input_h + (y >> 2)) * op.input_w + (x >> 2)) * 48 + lane_ch);
}

kernel void gfisrv2_shuffle_out_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) { (void)packed; (void)rgb_in; gf2_shuffle_out_impl<half>(data, rgb_out, op, gid); }

kernel void gfisrv2_shuffle_out_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) { (void)packed; (void)rgb_in; gf2_shuffle_out_impl<float>(data, rgb_out, op, gid); }

template <typename T>
static void gf2_shuffle_tiled_impl(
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
    int sub = (y & 3) * 4 + (x & 3);
    int base = op.offsets.x + ((slot * op.input_h + (y >> 2)) * op.input_w + (x >> 2)) * 48 + sub;
    float r = load_act(data, base + 0);
    float g = load_act(data, base + 16);
    float b = load_act(data, base + 32);
    if (op.scratch == 0) {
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
        int dst = op.output_offset + slot * 3 * plane + y * op.w + x;
        planar_out[dst] = r;
        planar_out[dst + plane] = g;
        planar_out[dst + 2 * plane] = b;
    }
}

kernel void gfisrv2_shuffle_copy_tiled_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) { (void)packed; gf2_shuffle_tiled_impl<half>(data, page_bytes, args_raw, nullptr, op, tg, lane); }

kernel void gfisrv2_shuffle_copy_tiled_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) { (void)packed; gf2_shuffle_tiled_impl<float>(data, page_bytes, args_raw, nullptr, op, tg, lane); }

kernel void gfisrv2_shuffle_planar_tiled_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) { (void)packed; gf2_shuffle_tiled_impl<half>(data, page_bytes, args_raw, planar_out, op, tg, lane); }

kernel void gfisrv2_shuffle_planar_tiled_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) { (void)packed; gf2_shuffle_tiled_impl<float>(data, page_bytes, args_raw, planar_out, op, tg, lane); }

// ============================================================================
// FFT (reuses fft_run_stockham from ../common/fft_stockham.h)
// Spectrum lives in fp32_buf (buffer(3)) as 64 floats/bin (30 active complex pairs).
// ============================================================================
static inline float4 gf2_load_fp32_4(device const float* buf, int idx) {
    return *reinterpret_cast<device const float4*>(buf + idx);
}

static inline void gf2_store_fp32_4(device float* buf, int idx, float4 v) {
    *reinterpret_cast<device float4*>(buf + idx) = v;
}

static inline void gf2_load_quad(device const float* buf, int bin, int rq, thread float4& re, thread float4& im) {
    float4 a = gf2_load_fp32_4(buf, bin + 8 * rq);
    float4 b = gf2_load_fp32_4(buf, bin + 8 * rq + 4);
    re = float4(a.xz, b.xz);
    im = float4(a.yw, b.yw);
}

static inline void gf2_store_quad(device float* buf, int bin, int rq, float4 re, float4 im) {
    gf2_store_fp32_4(buf, bin + 8 * rq, float4(re.x, im.x, re.y, im.y));
    gf2_store_fp32_4(buf, bin + 8 * rq + 4, float4(re.z, im.z, re.w, im.w));
}

static inline float4 gf2_packed_endpoints(
    device const float* buf, int row, int bins, int rq, int x, int enabled
) {
    if (enabled == 0) return float4(0.0f);
    float4 re, dc, nyq;
    gf2_load_quad(buf, row, rq, re, dc);
    gf2_load_quad(buf, row + (bins - 1) * 64, rq, re, nyq);
    return nyq + ((x & 1) == 0 ? dc : -dc);
}

template <typename T>
static void gf2_fft_impl(
    device const T* data, device float* fp32_buf, constant Push& op, uint3 tg, uint tid,
    threadgroup float4 s_fft[2][528]
) {
    int g = int(tg.x);
    if (op.kind == 0) { // RowsForward
        int cols = op.kernel_size;
        int slices = 8 / cols;
        int slice = g % slices;
        int row = g / slices;
        if (row >= op.batch * op.h) return;
        int W = op.input_w, bins = op.w;
        int rq0 = slice * cols;
        int src = op.offsets.x + row * W * op.channels.x + op.channel_offset + 4 * rq0;
        for (int i = int(tid); i < W * cols; i += 128) {
            int x = i / cols, c = i % cols;
            float4 v = gf2_load4(data, src + x * op.channels.x + 4 * c);
            if (rq0 + c == 7) v = float4(v.xy, 0.0f, 0.0f);
            s_fft[0][i] = v.xzyw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int buf = fft_run_stockham(s_fft, int(tid), W, cols, op.scratch, -1.0f);
        float half_ortho = 0.5f * rsqrt(float(W));
        int dst_row = op.output_offset + row * bins * 64;
        for (int i = int(tid); i < bins * cols; i += 128) {
            int k = i / cols, c = i % cols;
            int mirror = k == 0 ? 0 : (W - k);
            float4 z = s_fft[buf][i];
            float4 m = s_fft[buf][mirror * cols + c];
            float4 re = float4(z.x + m.x, z.z + m.z, z.y + m.y, z.w + m.w) * half_ortho;
            float4 im = float4(z.z - m.z, m.x - z.x, z.w - m.w, m.y - z.y) * half_ortho;
            gf2_store_quad(fp32_buf, dst_row + k * 64, rq0 + c, re, im);
        }
        return;
    }

    if (op.kind == 1 || op.kind == 2) { // ColsForward / ColsInverse
        int H = op.h, bins = op.w, cols = op.input_w;
        int pairs = 16 / cols;
        int cp0 = (g % pairs) * cols;
        int bin = g / pairs;
        if (bin >= op.batch * bins) return;
        int n = bin / bins, k = bin % bins;
        float dir = op.kind == 1 ? -1.0f : 1.0f;
        int base = n * H * bins * 64 + k * 64 + 4 * cp0;
        for (int i = int(tid); i < H * cols; i += 128) {
            s_fft[0][i] = gf2_load_fp32_4(fp32_buf, op.offsets.x + base + (i / cols) * bins * 64 + 4 * (i % cols)).xzyw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int buf = fft_run_stockham(s_fft, int(tid), H, cols, op.scratch, dir);
        float ortho = rsqrt(float(H));
        for (int i = int(tid); i < H * cols; i += 128) {
            gf2_store_fp32_4(fp32_buf, op.output_offset + base + (i / cols) * bins * 64 + 4 * (i % cols), s_fft[buf][i].xzyw * ortho);
        }
        return;
    }

    if (op.kind == 3) { // RowsInverse
        int cols = op.kernel_size;
        int slices = 8 / cols;
        int slice = g % slices;
        int row = g / slices;
        if (row >= op.batch * op.h) return;
        int W = op.w, bins = op.input_w;
        int rq0 = slice * cols;
        int src_row = op.offsets.x + row * bins * 64;
        for (int i = int(tid); i < W * cols; i += 128) {
            int k = i / cols, c = i % cols;
            int mirror = k < bins ? k : (W - k);
            float imag_sign = (k == 0 || 2 * k == W) ? 0.0f : (k < bins ? 1.0f : -1.0f);
            float4 r, im;
            gf2_load_quad(fp32_buf, src_row + mirror * 64, rq0 + c, r, im);
            im *= imag_sign;
            s_fft[0][i] = float4(r.x - im.y, r.z - im.w, im.x + r.y, im.z + r.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int buf = fft_run_stockham(s_fft, int(tid), W, cols, op.scratch, 1.0f);
        float ortho = rsqrt(float(W));
        int dst_row = op.output_offset + row * W * 32;
        for (int i = int(tid); i < W * cols; i += 128) {
            int x = i / cols, rq = rq0 + i % cols;
            float4 z = s_fft[buf][i].xzyw - gf2_packed_endpoints(fp32_buf, src_row, bins, rq, x, op.channel_offset);
            gf2_store_fp32_4(fp32_buf, dst_row + x * 32 + 4 * rq, z * ortho);
        }
        return;
    }

    // Direct DFT fallbacks
    int t = g * 128 + int(tid);
    if (op.kind == 4) { // RowsForwardDirect
        int W = op.input_w, bins = op.w;
        int rq = t % 8, k = (t / 8) % bins, row = t / (8 * bins);
        if (row >= op.batch * op.h) return;
        int src = op.offsets.x + row * W * op.channels.x + op.channel_offset + 4 * rq;
        float4 re = float4(0.0f), im = float4(0.0f);
        int phase = 0;
        for (int x = 0; x < W; ++x) {
            float a = FFT_TWO_PI * float(phase) / float(W);
            float4 v = gf2_load4(data, src + x * op.channels.x);
            if (rq == 7) v = float4(v.xy, 0.0f, 0.0f);
            re = fma(v, float4(cos(a)), re);
            im = fma(v, float4(-sin(a)), im);
            phase = (phase + k) % W;
        }
        float ortho = rsqrt(float(W));
        gf2_store_quad(fp32_buf, op.output_offset + (row * bins + k) * 64, rq, re * ortho, im * ortho);
        return;
    }
    if (op.kind == 5 || op.kind == 6) { // ColsDirect
        int H = op.h, bins = op.w;
        int cp = t % 16, k = (t / 16) % bins, y = (t / (16 * bins)) % H, n = t / (16 * bins * H);
        if (n >= op.batch) return;
        float dir = op.kind == 5 ? -1.0f : 1.0f;
        int src = op.offsets.x + (n * H * bins + k) * 64 + 4 * cp;
        float4 acc = float4(0.0f);
        int phase = 0;
        for (int z = 0; z < H; ++z) {
            float a = dir * FFT_TWO_PI * float(phase) / float(H);
            acc += fft_cmul(gf2_load_fp32_4(fp32_buf, src + z * bins * 64).xzyw, float2(cos(a), sin(a)));
            phase = (phase + y) % H;
        }
        gf2_store_fp32_4(fp32_buf, op.output_offset + ((n * H + y) * bins + k) * 64 + 4 * cp, acc.xzyw * rsqrt(float(H)));
        return;
    }
    // RowsInverseDirect
    int W = op.w, bins = op.input_w;
    int rq = t % 8, x = (t / 8) % W, row = t / (8 * W);
    if (row >= op.batch * op.h) return;
    int src_row = op.offsets.x + row * bins * 64;
    float4 acc, im;
    gf2_load_quad(fp32_buf, src_row, rq, acc, im);
    int phase = 0;
    for (int k = 1; k < bins; ++k) {
        phase = (phase + x) % W;
        float a = FFT_TWO_PI * float(phase) / float(W);
        float4 re;
        gf2_load_quad(fp32_buf, src_row + k * 64, rq, re, im);
        acc += (2 * k == W) ? (re * cos(a)) : (2.0f * (re * cos(a) - im * sin(a)));
    }
    acc -= gf2_packed_endpoints(fp32_buf, src_row, bins, rq, x, op.channel_offset);
    gf2_store_fp32_4(fp32_buf, op.output_offset + (row * W + x) * 32 + 4 * rq, acc * rsqrt(float(W)));
}

kernel void gfisrv2_fft_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    (void)packed; (void)rgb_in;
    threadgroup float4 s_fft[2][528];
    gf2_fft_impl<half>(data, fp32_buf, op, tg, tid, s_fft);
}

kernel void gfisrv2_fft_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    (void)packed; (void)rgb_in;
    threadgroup float4 s_fft[2][528];
    gf2_fft_impl<float>(data, fp32_buf, op, tg, tid, s_fft);
}

// ============================================================================
// Spectral: FP32 RMSNorm60 -> 3x3 DW + residual -> 1x1 64->64 -> GELU
// ============================================================================
static inline float gf2_gelu(float u) {
    float z = fabs(u) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float erf = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f)
        * t * fast::exp(-z * z);
    return u * 0.5f * (1.0f + (u >= 0.0f ? erf : -erf));
}

static inline float4 gf2_gelu4(float4 v) {
    return float4(gf2_gelu(v.x), gf2_gelu(v.y), gf2_gelu(v.z), gf2_gelu(v.w));
}

kernel void gfisrv2_spec_norm(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)data; (void)rgb_in;
    // 16 pixels/TG, 4 lanes/pixel (4 float4 = 16 floats/lane), simd_shuffle_xor reduction.
    int k = int(lane) & 3;
    int row = int(lane) >> 2;
    int p = int(tg.x) * 16 + row;
    int total = op.batch * op.h * op.w;
    if (p >= total) return;
    int base = op.offsets.x + p * 64 + k * 16;
    float4 v[4];
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        v[j] = gf2_load_fp32_4(fp32_buf, base + j * 4);
        sum += dot(v[j], v[j]);
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    float inv = 1.0f / (sqrt(sum) * rsqrt(60.0f) + 1e-6f);
    int dst = op.output_offset + p * 64 + k * 16;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        int c = k * 16 + j * 4;
        gf2_store_fp32_4(fp32_buf, dst + j * 4,
            fma(v[j] * inv, param4<true>(packed, op.weights.x, c), param4<true>(packed, op.weights.x, 64 + c)));
    }
}

kernel void gfisrv2_spec_dw_gemm(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    (void)data; (void)rgb_in;
    // Fused 3x3 DW + residual + 64x64 projection (simdgroup_float8x8) + GELU.
    // 4x16 bin tile (64 bins x 64 ch), 8 SGs (256 thr), TG mem = 64*64*4 = 16,384 B.
    constexpr int TW = 16, TH = 4;
    threadgroup float A[64 * 64];

    int H = op.h, bins = op.w;
    int tiles_x = (bins + TW - 1) / TW;
    int per_img = tiles_x * ((H + TH - 1) / TH);
    int g = int(tg.x);
    int n = g / per_img;
    if (n >= op.batch) return;
    int rem = g % per_img;
    int y0 = (rem / tiles_x) * TH;
    int x0 = (rem % tiles_x) * TW;
    int base = op.offsets.x + n * H * bins * 64;

    // Phase 1: 256 threads = 64 bins * 4 groups of 16 ch (4 float4/thr).
    int b = int(tid) & 63;
    int q0 = (int(tid) >> 6) * 16;
    int ty = b >> 4, tx = b & 15;
    int gy = y0 + ty, gx = x0 + tx;

    float4 acc[4];
    #pragma clang loop unroll(full)
    for (int m = 0; m < 4; ++m) {
        acc[m] = param4<true>(packed, op.weights.y, 9 * 64 + q0 + m * 4);
    }
    if (gy < H && gx < bins) {
        int center = base + (gy * bins + gx) * 64 + q0;
        #pragma clang loop unroll(full)
        for (int m = 0; m < 4; ++m) acc[m] += gf2_load_fp32_4(fp32_buf, center + m * 4);
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = gy + dy;
            if (ny < 0 || ny >= H) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = gx + dx;
                if (nx < 0 || nx >= bins) continue;
                int tap = (dy + 1) * 3 + (dx + 1);
                int src = base + (ny * bins + nx) * 64 + q0;
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) {
                    acc[m] = fma(gf2_load_fp32_4(fp32_buf, src + m * 4),
                                 param4<true>(packed, op.weights.y, tap * 64 + q0 + m * 4), acc[m]);
                }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (int m = 0; m < 4; ++m) acc[m] = float4(0.0f);
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < 4; ++m) {
        *reinterpret_cast<threadgroup float4*>(&A[b * 64 + q0 + m * 4]) = acc[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: 64x64 GEMM using 8 SGs (2x4 -> 32x16 per SG = 4x2 float8x8 accumulators).
    int sg_m = int(sg_id >> 2) * 32;
    int sg_n = int(sg_id & 3) * 16;
    device const float* W_base = reinterpret_cast<device const float*>(packed + (op.weights.z >> 2));

    simdgroup_float8x8 c[4][2];
    #pragma clang loop unroll(full)
    for (int mi = 0; mi < 4; ++mi) {
        c[mi][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c[mi][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (int k = 0; k < 64; k += 8) {
        simdgroup_float8x8 av[4], bv[2];
        #pragma clang loop unroll(full)
        for (int mi = 0; mi < 4; ++mi) {
            simdgroup_load(av[mi], &A[(sg_m + mi * 8) * 64 + k], 64, ulong2(0, 0), false);
        }
        simdgroup_load(bv[0], W_base + k * 64 + sg_n, 64, ulong2(0, 0), false);
        simdgroup_load(bv[1], W_base + k * 64 + sg_n + 8, 64, ulong2(0, 0), false);
        #pragma clang loop unroll(full)
        for (int mi = 0; mi < 4; ++mi) {
            simdgroup_multiply_accumulate(c[mi][0], av[mi], bv[0], c[mi][0]);
            simdgroup_multiply_accumulate(c[mi][1], av[mi], bv[1], c[mi][1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (int mi = 0; mi < 4; ++mi) {
        simdgroup_store(c[mi][0], &A[(sg_m + mi * 8) * 64 + sg_n], 64, ulong2(0, 0), false);
        simdgroup_store(c[mi][1], &A[(sg_m + mi * 8) * 64 + sg_n + 8], 64, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gy >= H || gx >= bins) return;
    int dst = op.output_offset + (n * H * bins + gy * bins + gx) * 64 + q0;
    #pragma clang loop unroll(full)
    for (int m = 0; m < 4; ++m) {
        float4 v = *reinterpret_cast<threadgroup const float4*>(&A[b * 64 + q0 + m * 4])
            + param4<true>(packed, op.weights.z, 64 * 64 + q0 + m * 4);
        gf2_store_fp32_4(fp32_buf, dst + m * 4, gf2_gelu4(v));
    }
}

// ============================================================================
// Gate: plain + RMSNorm30(fourier) + 3x3 / 1x11 / 11x1 DW branches
// ============================================================================
template <typename T>
static void gf2_gate_impl(
    device T* data, device const uint* packed, device const float* fp32_buf,
    constant Push& op, uint3 tg, uint3 lid,
    threadgroup vec<T, 4> s_sq[180][2],
    threadgroup vec<T, 4> s_row[208][2],
    threadgroup vec<T, 4> s_col[288][2],
    threadgroup float4 s_dw[128][5],
    threadgroup float s_inv[128]
) {
    int lx = int(lid.x), ly = int(lid.y), tid = ly * 16 + lx;
    int H = op.h, W = op.w;
    int tiles_x = (W + 15) / 16;
    int per_img = tiles_x * ((H + 7) / 8);
    int n = int(tg.x) / per_img;
    if (n >= op.batch) return;
    int rem = int(tg.x) % per_img;
    int y0 = (rem / tiles_x) * 8;
    int x0 = (rem % tiles_x) * 16;
    int stride = op.channels.x;
    int dw = op.channel_offset;
    int exp_n = op.offsets.x + n * H * W * stride;

    for (int i = tid; i < 180; i += 128) {
        int gy = y0 + i / 18 - 1, gx = x0 + i % 18 - 1;
        bool inside = (gy >= 0 && gy < H && gx >= 0 && gx < W);
        int p = exp_n + (gy * W + gx) * stride + dw - 2;
        s_sq[i][0] = inside ? vec<T, 4>(gf2_load4(data, p)) : vec<T, 4>(0);
        s_sq[i][1] = inside ? vec<T, 4>(gf2_load4(data, p + 4)) : vec<T, 4>(0);
    }
    for (int i = tid; i < 208; i += 128) {
        int gy = y0 + i / 26, gx = x0 + i % 26 - 5;
        bool inside = (gy < H && gx >= 0 && gx < W);
        int p = exp_n + (gy * W + gx) * stride + dw + 6;
        s_row[i][0] = inside ? vec<T, 4>(gf2_load4(data, p)) : vec<T, 4>(0);
        s_row[i][1] = inside ? vec<T, 4>(gf2_load4(data, p + 4)) : vec<T, 4>(0);
    }
    for (int i = tid; i < 288; i += 128) {
        int gy = y0 + i / 16 - 5, gx = x0 + i % 16;
        bool inside = (gy >= 0 && gy < H && gx < W);
        int p = exp_n + (gy * W + gx) * stride + dw + 10;
        s_col[i][0] = inside ? vec<T, 4>(gf2_load4(data, p)) : vec<T, 4>(0);
        s_col[i][1] = inside ? vec<T, 4>(gf2_load4(data, p + 4)) : vec<T, 4>(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int x = x0 + lx, y = y0 + ly;
    if (x < W && y < H) {
        int wq = op.weights.x;
        float4 sq_a = param4<true>(packed, wq, 31 * 8 + 0), sq_b = param4<true>(packed, wq, 31 * 8 + 4);
        float4 rw_a = param4<true>(packed, wq, 31 * 8 + 8), rw_b = param4<true>(packed, wq, 31 * 8 + 12);
        float4 cl_a = param4<true>(packed, wq, 31 * 8 + 16), cl_b = param4<true>(packed, wq, 31 * 8 + 20);
        #pragma clang loop unroll(full)
        for (int t = 0; t < 9; ++t) {
            int s = (ly + t / 3) * 18 + lx + t % 3;
            sq_a = fma(float4(s_sq[s][0]), param4<true>(packed, wq, t * 8), sq_a);
            sq_b = fma(float4(s_sq[s][1]), param4<true>(packed, wq, t * 8 + 4), sq_b);
        }
        #pragma clang loop unroll(full)
        for (int t = 0; t < 11; ++t) {
            int s = ly * 26 + lx + t;
            rw_a = fma(float4(s_row[s][0]), param4<true>(packed, wq, (9 + t) * 8), rw_a);
            rw_b = fma(float4(s_row[s][1]), param4<true>(packed, wq, (9 + t) * 8 + 4), rw_b);
            s = (ly + t) * 16 + lx;
            cl_a = fma(float4(s_col[s][0]), param4<true>(packed, wq, (20 + t) * 8), cl_a);
            cl_b = fma(float4(s_col[s][1]), param4<true>(packed, wq, (20 + t) * 8 + 4), cl_b);
        }
        s_dw[tid][0] = sq_a;
        s_dw[tid][1] = sq_b;
        s_dw[tid][2] = rw_a;
        s_dw[tid][3] = float4(rw_b.xy, cl_a.zw);
        s_dw[tid][4] = cl_b;

        int f = op.offsets.y + ((n * H + y) * W + x) * 32;
        float sum = 0.0f;
        for (int q = 0; q < 8; ++q) {
            float4 v = gf2_load_fp32_4(fp32_buf, f + 4 * q);
            sum += dot(v, v);
        }
        s_inv[tid] = 1.0f / (sqrt(sum) * rsqrt(30.0f) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int quads = op.kind == 0 ? 32 : 12;
    for (int i = tid; i < 128 * quads; i += 128) {
        int p = i / quads;
        int q = i % quads + 32 - quads;
        int px = x0 + (p & 15), py = y0 + (p >> 4);
        if (px >= W || py >= H) continue;
        int pixel = (n * H + py) * W + px;
        int e = op.offsets.x + pixel * stride;
        float4 gv, v;
        if (q < 20) {
            gv = gf2_load4(data, e + 8 * q);
            v = gf2_load4(data, e + 8 * q + 4);
        } else {
            gv = gf2_load4(data, e + op.scratch + 4 * (q - 20));
            if (q < 28) {
                int fq = min(q - 20, 7);
                float4 fv = gf2_load_fp32_4(fp32_buf, op.offsets.y + pixel * 32 + 4 * fq) * s_inv[p];
                fv = fma(fv, param4<true>(packed, op.weights.y, 4 * fq), param4<true>(packed, op.weights.y, 32 + 4 * fq));
                v = q < 27 ? fv : float4(fv.xy, s_dw[p][0].zw);
            } else {
                v = s_dw[p][q - 27];
            }
        }
        int dst = op.kind == 0 ? (op.output_offset + pixel * 128 + 4 * q) : (e + op.scratch + 4 * (q - 20));
        store4(data, dst, gf2_silu4(gv) * v, op.mixed);
    }
}

kernel void gfisrv2_gate_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]
) {
    (void)rgb_in;
    threadgroup half4 s_sq[180][2];
    threadgroup half4 s_row[208][2];
    threadgroup half4 s_col[288][2];
    threadgroup float4 s_dw[128][5];
    threadgroup float s_inv[128];
    gf2_gate_impl<half>(data, packed, fp32_buf, op, tg, lid, s_sq, s_row, s_col, s_dw, s_inv);
}

kernel void gfisrv2_gate_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]
) {
    (void)rgb_in;
    threadgroup float4 s_sq[180][2];
    threadgroup float4 s_row[208][2];
    threadgroup float4 s_col[288][2];
    threadgroup float4 s_dw[128][5];
    threadgroup float s_inv[128];
    gf2_gate_impl<float>(data, packed, fp32_buf, op, tg, lid, s_sq, s_row, s_col, s_dw, s_inv);
}
