#include "../common/math.h"
#include "../common/tiling_helpers.h"

// GateRV2 Metal kernels (exact port of shaders/gaterv2/*.comp):
// - gaterv2_input_conv{,_tiled}_{f16,f32}      (3x3 reflect-pad + optional RMSNorm)
// - gaterv2_output_conv{,_copy_tiled,_planar_tiled}_{f16,f32} (3x3 crop + RGB residual)
// - gaterv2_shuffle_concat_{f16,f32}           (PixelShuffle(2) + skip concat)
// - gaterv2_norm_{f16,f32}                     (RMSNorm kinds 0..6, pool_res reads buffer(3)=fp32)
// - gaterv2_local_gate_{f16,f32}               (paired 3x3 + mul halves + partial sum to buffer(3)=fp32)
// - gaterv2_pool_project                       (avg pool + 1x1 sca * gamma0 in buffer(3)=fp32)
// - gaterv2_inception_{f16,f32}                (MishInception 3x3 / 1x11 / 11x1)
// - gaterv2_conv_slice_f32_out_{f16,f32}       (1x1 slice -> FP32 buffer(3) for QKV)
// - gaterv2_attn_prepare / gaterv2_attn_reduce (linear attention state in buffer(3)=fp32)
// - gaterv2_attn_gate_{f16,f32}                (linear attention apply fused with MishGate)

template <typename T>
static inline float4 gv2_load4(device const T* data, int idx) {
    if constexpr (is_same_v<T, half>) {
        device const half2* p = reinterpret_cast<device const half2*>(data + idx);
        return float4(float2(p[0]), float2(p[1]));
    } else {
        return *reinterpret_cast<device const float4*>(data + idx);
    }
}

static inline int gv2_reflect_edge(int value, int size, int padded) {
    if (value < size) return value;
    return padded - size < size ? 2 * size - 2 - value : size - 1;
}

// ============================================================================
// InputConv: [N, 3, h0, w0] -> [N, ph, pw, base] + optional RMSNorm (offsets.w)
// ============================================================================
template <typename T, bool Tiled>
static void gv2_input_conv_impl(
    device T* data, device const uint* packed,
    device const float* rgb_in, device const uchar* page_bytes, device const uint* args_raw,
    constant Push& op, uint3 tg, uint lane,
    threadgroup float* s_w, threadgroup float* lut
) {
    int cout = op.output_channels;
    for (int i = int(lane); i < cout * 27; i += 64) s_w[i] = param_f32(packed, op.weights.x, i);
    if constexpr (Tiled) {
        device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
        for (uint i = lane; i < 256u; i += 64u) lut[i] = hdr->table[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int p = int(tg.x) * 64 + int(lane);
    int ph = op.h, pw = op.w;
    int h0 = op.input_h, w0 = op.input_w;
    if (p >= op.batch * ph * pw) return;
    int x = p % pw;
    int y = (p / pw) % ph;
    int n = p / (ph * pw);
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
                bool y_ok = (py >= 0 && py < ph);
                int ry = y_ok ? gv2_reflect_edge(py, h0, ph) : 0;
                int sy_in = top - grid.context + ry;
                int sy = y_ok ? page_coordinate(sy_in, grid.height, grid.flush_edges != 0) : 0;
                for (int kx = 0; kx < 3; ++kx) {
                    int px = x + kx - 1;
                    float v = 0.0f;
                    if (y_ok && px >= 0 && px < pw) {
                        int rx = gv2_reflect_edge(px, w0, pw);
                        int sx_in = left - grid.context + rx;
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
        int plane = h0 * w0;
        for (int c = 0; c < 3; ++c) {
            int cb = op.offsets.x + (n * 3 + c) * plane;
            for (int ky = 0; ky < 3; ++ky) {
                int py = y + ky - 1;
                int ry = (py >= 0 && py < ph) ? gv2_reflect_edge(py, h0, ph) * w0 : -1;
                for (int kx = 0; kx < 3; ++kx) {
                    int px = x + kx - 1;
                    float v = 0.0f;
                    if (ry >= 0 && px >= 0 && px < pw) v = rgb_in[cb + ry + gv2_reflect_edge(px, w0, pw)];
                    taps[(c * 3 + ky) * 3 + kx] = v;
                }
            }
        }
    }

    float values[64];
    float sum = 0.0f;
    for (int c = 0; c < cout; ++c) {
        float acc = 0.0f;
        int wb = c * 27;
        for (int t = 0; t < 27; ++t) acc = fma(s_w[wb + t], taps[t], acc);
        float v = acc + param_f32(packed, op.weights.y, c);
        values[c] = v;
        sum = fma(v, v, sum);
    }
    int dst = op.output_offset + p * cout;
    for (int c = 0; c < cout; c += 4) {
        store4(data, dst + c, float4(values[c], values[c + 1], values[c + 2], values[c + 3]), op.mixed);
    }
    if (op.offsets.w >= 0) {
        float inv = 1.0f / (sqrt(sum) * rsqrt(float(cout)) + 1e-6f);
        int nd = op.offsets.w + p * cout;
        for (int c = 0; c < cout; c += 4) {
            float4 val = float4(values[c], values[c + 1], values[c + 2], values[c + 3]);
            store4(data, nd + c, fma(val * inv, param4<true>(packed, op.weights.z, c), param4<true>(packed, op.weights.w, c)), op.mixed);
        }
    }
}

kernel void gaterv2_input_conv_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_out;
    threadgroup float s_w[64 * 27];
    threadgroup float lut[1];
    gv2_input_conv_impl<half, false>(data, packed, rgb_in, nullptr, nullptr, op, tg, lane, s_w, lut);
}

kernel void gaterv2_input_conv_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_out;
    threadgroup float s_w[64 * 27];
    threadgroup float lut[1];
    gv2_input_conv_impl<float, false>(data, packed, rgb_in, nullptr, nullptr, op, tg, lane, s_w, lut);
}

kernel void gaterv2_input_conv_tiled_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[64 * 27];
    threadgroup float lut[256];
    gv2_input_conv_impl<half, true>(data, packed, nullptr, page_bytes, args_raw, op, tg, lane, s_w, lut);
}

kernel void gaterv2_input_conv_tiled_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[64 * 27];
    threadgroup float lut[256];
    gv2_input_conv_impl<float, true>(data, packed, nullptr, page_bytes, args_raw, op, tg, lane, s_w, lut);
}

// ============================================================================
// OutputConv: [N, ph, pw, cin] -> [N, 3, h0, w0] + input RGB residual
// Mode: 0 = planar run_host, 1 = fused tiled copy, 2 = fused tiled planar
// ============================================================================
template <typename T, int Mode>
static void gv2_output_conv_impl(
    device const T* data, device const uint* packed,
    device const float* rgb_in, device float* rgb_out,
    device uchar* page_bytes, device const uint* args_raw,
    constant Push& op, uint3 tg, uint lane,
    threadgroup float* s_w, threadgroup float* lut
) {
    int cin = op.channels.x;
    for (int i = int(lane); i < 3 * cin * 9; i += 64) s_w[i] = param_f32(packed, op.weights.x, i);
    if constexpr (Mode != 0) {
        device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
        for (uint i = lane; i < 256u; i += 64u) lut[i] = hdr->table[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int p = int(tg.x) * 64 + int(lane);
    int h0 = op.h, w0 = op.w;
    int ph = op.input_h, pw = op.input_w;
    int plane = h0 * w0;
    int limit = op.batch * plane;
    if constexpr (Mode != 0) {
        const Record rec = get_record(args_raw, op.more[0].x);
        limit = min(op.batch, rec.a[2]) * plane;
    }
    if (p >= limit) return;
    int x = p % w0;
    int y = (p / w0) % h0;
    int n = p / plane;

    float3 acc = float3(0.0f);
    for (int ky = 0; ky < 3; ++ky) {
        int py = y + ky - 1;
        if (py < 0 || py >= ph) continue;
        for (int kx = 0; kx < 3; ++kx) {
            int px = x + kx - 1;
            if (px < 0 || px >= pw) continue;
            int src = op.offsets.x + ((n * ph + py) * pw + px) * cin;
            int tap = ky * 3 + kx;
            for (int c = 0; c < cin; c += 4) {
                float4 v = gv2_load4(data, src + c);
                for (int o = 0; o < 3; ++o) {
                    int wi = (o * cin + c) * 9 + tap;
                    float4 w = float4(s_w[wi], s_w[wi + 9], s_w[wi + 18], s_w[wi + 27]);
                    acc[o] += dot(v, w);
                }
            }
        }
    }

    float res[3];
    if constexpr (Mode != 0) {
        device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
        const Record rec = get_record(args_raw, op.more[0].x);
        const TileGrid grid = rec.grid;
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
            res[0] = lut[uint(page_bytes[src + 0u])];
            res[1] = lut[uint(page_bytes[src + 1u])];
            res[2] = lut[uint(page_bytes[src + 2u])];
        } else {
            res[0] = res[1] = res[2] = lut[uint(grid.background)];
        }
    } else {
        int rb = op.offsets.y + n * 3 * plane + y * w0 + x;
        res[0] = rgb_in[rb];
        res[1] = rgb_in[rb + plane];
        res[2] = rgb_in[rb + 2 * plane];
    }

    float r = acc.x + param_f32(packed, op.weights.y, 0) + res[0];
    float g = acc.y + param_f32(packed, op.weights.y, 1) + res[1];
    float b = acc.z + param_f32(packed, op.weights.y, 2) + res[2];
    if constexpr (Mode == 1) {
        device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
        const Record rec = get_record(args_raw, op.more[0].x);
        const TileGrid grid = rec.grid;
        uint tile = uint(rec.a[0]) + uint(n);
        int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, grid.width,
                               grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even);
        int top = tile_origin(grid.row + rec.a[1] + int(tile / uint(grid.columns)), grid.page_rows, grid.height,
                              grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even);
        if (left + x >= grid.width || top + y >= grid.height) return;
        uint ob = uint(hdr->header[3]) + (uint(top + y) * uint(grid.width) + uint(left + x)) * 3u;
        page_bytes[ob + 0u] = uchar(uint(rint(clamp(r, 0.0f, 1.0f) * 255.0f)));
        page_bytes[ob + 1u] = uchar(uint(rint(clamp(g, 0.0f, 1.0f) * 255.0f)));
        page_bytes[ob + 2u] = uchar(uint(rint(clamp(b, 0.0f, 1.0f) * 255.0f)));
    } else {
        int ob = op.output_offset + n * 3 * plane + y * w0 + x;
        rgb_out[ob] = r;
        rgb_out[ob + plane] = g;
        rgb_out[ob + 2 * plane] = b;
    }
}

kernel void gaterv2_output_conv_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[64 * 27];
    threadgroup float lut[1];
    gv2_output_conv_impl<half, 0>(data, packed, rgb_in, rgb_out, nullptr, nullptr, op, tg, lane, s_w, lut);
}

kernel void gaterv2_output_conv_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[64 * 27];
    threadgroup float lut[1];
    gv2_output_conv_impl<float, 0>(data, packed, rgb_in, rgb_out, nullptr, nullptr, op, tg, lane, s_w, lut);
}

kernel void gaterv2_output_conv_copy_tiled_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[64 * 27];
    threadgroup float lut[256];
    gv2_output_conv_impl<half, 1>(data, packed, nullptr, nullptr, page_bytes, args_raw, op, tg, lane, s_w, lut);
}

kernel void gaterv2_output_conv_copy_tiled_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[64 * 27];
    threadgroup float lut[256];
    gv2_output_conv_impl<float, 1>(data, packed, nullptr, nullptr, page_bytes, args_raw, op, tg, lane, s_w, lut);
}

kernel void gaterv2_output_conv_planar_tiled_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[64 * 27];
    threadgroup float lut[256];
    gv2_output_conv_impl<half, 2>(data, packed, nullptr, planar_out, page_bytes, args_raw, op, tg, lane, s_w, lut);
}

kernel void gaterv2_output_conv_planar_tiled_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]], device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[64 * 27];
    threadgroup float lut[256];
    gv2_output_conv_impl<float, 2>(data, packed, nullptr, planar_out, page_bytes, args_raw, op, tg, lane, s_w, lut);
}

// ============================================================================
// ShuffleConcat: cat(PixelShuffle(2)(up), skip)
// ============================================================================
template <typename T>
static void gv2_shuffle_concat_impl(device T* data, constant Push& op, uint gid) {
    int q = int(gid);
    int per_px = op.output_channels / 4;
    int p = q / per_px;
    if (p >= op.batch * op.h * op.w) return;
    int c = 4 * (q % per_px);
    int half_c = op.channels.y;
    int src;
    if (c < half_c) {
        int hw = op.h * op.w;
        int n = p / hw;
        int rem = p % hw;
        int y = rem / op.w;
        int x = rem % op.w;
        int s = (y & 1) * 2 + (x & 1);
        src = op.offsets.x + (((n * (op.h / 2) + (y >> 1)) * (op.w / 2) + (x >> 1)) * 4 + s) * half_c + c;
    } else {
        src = op.offsets.y + p * half_c + (c - half_c);
    }
    store4(data, op.output_offset + p * op.output_channels + c, gv2_load4(data, src), op.mixed);
}

kernel void gaterv2_shuffle_concat_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) { (void)packed; (void)rgb_in; (void)rgb_out; gv2_shuffle_concat_impl<half>(data, op, gid); }

kernel void gaterv2_shuffle_concat_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) { (void)packed; (void)rgb_in; (void)rgb_out; gv2_shuffle_concat_impl<float>(data, op, gid); }

// ============================================================================
// Norm: RMSNorm and fused residual/unshuffle/Mish ops (buffer(3) = fp32_buf)
// ============================================================================
template <typename T>
static inline float4 gv2_norm_value(
    device const T* data, device const uint* packed, device const float* fp32_buf,
    constant Push& op, int pixel, int c
) {
    int C = op.output_channels;
    int idx = pixel * C + c;
    if (op.kind == 0) return gv2_load4(data, op.offsets.x + idx);
    if (op.kind == 1) {
        int n = pixel / (op.h * op.w);
        int mb = op.offsets.y + n * C + c;
        float4 mul = *reinterpret_cast<device const float4*>(fp32_buf + mb);
        return stored4<T>(fma(gv2_load4(data, op.offsets.x + idx), mul, gv2_load4(data, op.offsets.z + idx)), op.mixed);
    }
    if (op.kind == 2 || op.kind == 4) {
        float4 m = mish4(gv2_load4(data, op.offsets.x + idx));
        float4 g = param4<true>(packed, op.weights.z, c);
        return stored4<T>(fma(m, g, gv2_load4(data, op.offsets.y + idx)), op.mixed);
    }
    if (op.kind == 3 || op.kind == 5) {
        return stored4<T>(mish4(gv2_load4(data, op.offsets.x + idx)), op.mixed);
    }
    // kind == 6: PixelUnshuffle(2)
    int hw = op.h * op.w;
    int n = pixel / hw;
    int rem = pixel % hw;
    int y = rem / op.w;
    int x = rem % op.w;
    int src_c = C / 4;
    int stride = 2 * op.w * src_c;
    int pos = op.offsets.x + ((n * 2 * op.h + 2 * y) * 2 * op.w + 2 * x) * src_c + (c / 4);
    return float4(float(data[pos]), float(data[pos + src_c]), float(data[pos + stride]), float(data[pos + stride + src_c]));
}

template <typename T>
static void gv2_norm_impl(
    device T* data, device const uint* packed, device const float* fp32_buf,
    constant Push& op, uint3 tg, uint lane, threadgroup float partial[64]
) {
    if (op.kind == 4 || op.kind == 5) {
        int per_px = op.output_channels / 4;
        int q = int(tg.x) * 64 + int(lane);
        int p = q / per_px;
        if (p >= op.batch * op.h * op.w) return;
        int c = 4 * (q % per_px);
        store4(data, op.output_offset + p * op.output_channels + c, gv2_norm_value(data, packed, fp32_buf, op, p, c), op.mixed);
        return;
    }

    int qpp = op.output_channels / 4;
    int threads = 64;
    while (threads > qpp || qpp % threads != 0) threads >>= 1;
    int count = qpp / threads;
    int slot = int(lane) / threads;
    int pixel = int(tg.x) * (64 / threads) + slot;
    bool inside = pixel < op.batch * op.h * op.w;
    bool write_x = op.kind != 0 && op.offsets.w >= 0;

    float4 vals[8];
    float sum = 0.0f;
    if (inside) {
        int base = pixel * op.output_channels;
        for (int i = 0; i < count; ++i) {
            int c = 4 * (int(lane) % threads + i * threads);
            float4 v = gv2_norm_value(data, packed, fp32_buf, op, pixel, c);
            if (write_x) store4(data, op.offsets.w + base + c, v, op.mixed);
            vals[i] = v;
            sum = fma(v.x, v.x, sum);
            sum = fma(v.y, v.y, sum);
            sum = fma(v.z, v.z, sum);
            sum = fma(v.w, v.w, sum);
        }
    }
    partial[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!inside) return;

    float total = 0.0f;
    int s0 = slot * threads;
    for (int i = 0; i < threads; ++i) total += partial[s0 + i];
    float inv = 1.0f / (sqrt(total) * rsqrt(float(op.output_channels)) + 1e-6f);
    int base = pixel * op.output_channels;
    for (int i = 0; i < count; ++i) {
        int c = 4 * (int(lane) % threads + i * threads);
        store4(data, op.output_offset + base + c,
               fma(vals[i] * inv, param4<true>(packed, op.weights.x, c), param4<true>(packed, op.weights.y, c)), op.mixed);
    }
}

kernel void gaterv2_norm_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in;
    threadgroup float partial[64];
    gv2_norm_impl<half>(data, packed, fp32_buf, op, tg, lane, partial);
}

kernel void gaterv2_norm_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in;
    threadgroup float partial[64];
    gv2_norm_impl<float>(data, packed, fp32_buf, op, tg, lane, partial);
}

// ============================================================================
// LocalGate: paired 3x3 + MultiplyHalves + spatial partial sum -> fp32_buf
// ============================================================================
template <typename T>
static void gv2_local_gate_impl(
    device T* data, device const uint* packed, device float* fp32_buf,
    constant Push& op, uint3 tg, uint lane, threadgroup float2 sums[128]
) {
    constexpr int GATE_ROWS = 4;
    int channels = op.output_channels;
    int pairs = channels / 2;
    int columns = 128 / pairs;
    int tiles_x = (op.w + columns - 1) / columns;
    int tiles_y = (op.h + GATE_ROWS - 1) / GATE_ROWS;
    int tiles_per_img = tiles_x * tiles_y;
    int group = int(tg.x);
    int n = group / tiles_per_img;
    if (n >= op.batch) return;
    int tile = group % tiles_per_img;
    int ty = tile / tiles_x;
    int tx = tile % tiles_x;

    int p = int(lane) % pairs;
    int col = int(lane) / pairs;
    int x = tx * columns + col;
    int y0 = ty * GATE_ROWS;
    int stride = 2 * channels;

    float2 a1[GATE_ROWS], a2[GATE_ROWS];
    #pragma clang loop unroll(full)
    for (int r = 0; r < GATE_ROWS; ++r) { a1[r] = float2(0.0f); a2[r] = float2(0.0f); }

    // Load weights per tap (uniform across rows & columns) instead of holding 18 float4s in regs.
    int img_b = op.offsets.x + n * op.h * op.w * stride + 2 * p;
    if (x < op.w) {
        for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
                int xx = x + kx - 1;
                if (xx < 0 || xx >= op.w) continue;
                int tap = ky * 3 + kx;
                float4 w0 = param4<true>(packed, op.weights.x, tap * 2 * channels + 4 * p);
                float4 w1 = param4<true>(packed, op.weights.x, (9 + tap) * 2 * channels + 4 * p);
                #pragma clang loop unroll(full)
                for (int r = 0; r < GATE_ROWS; ++r) {
                    int yy = y0 + r + ky - 1;
                    if (yy >= 0 && yy < op.h) {
                        int at = img_b + (yy * op.w + xx) * stride;
                        float2 a, b;
                        if constexpr (is_same_v<T, half>) {
                            a = float2(*reinterpret_cast<device const half2*>(data + at));
                            b = float2(*reinterpret_cast<device const half2*>(data + at + channels));
                        } else {
                            a = float2(data[at], data[at + 1]);
                            b = float2(data[at + channels], data[at + channels + 1]);
                        }
                        a1[r] = fma(w1.xy, float2(a.y), fma(w0.xy, float2(a.x), a1[r]));
                        a2[r] = fma(w1.zw, float2(b.y), fma(w0.zw, float2(b.x), a2[r]));
                    }
                }
            }
        }
    }

    float2 b1 = float2(param_f32(packed, op.weights.y, 2 * p), param_f32(packed, op.weights.y, 2 * p + 1));
    float2 b2 = float2(param_f32(packed, op.weights.y, channels + 2 * p), param_f32(packed, op.weights.y, channels + 2 * p + 1));
    float2 total = float2(0.0f);
    int out_img = op.output_offset + n * op.h * op.w * channels + 2 * p;
    #pragma clang loop unroll(full)
    for (int r = 0; r < GATE_ROWS; ++r) {
        int y = y0 + r;
        if (x < op.w && y < op.h) {
            float2 g = (a1[r] + b1) * (a2[r] + b2);
            float2 rnd;
            if constexpr (is_same_v<T, half>) {
                half2 h = half2(half(g.x), half(g.y));
                *reinterpret_cast<device half2*>(data + out_img + (y * op.w + x) * channels) = h;
                rnd = float2(h);
            } else {
                rnd = float2(rounded_if_mixed(g.x, op.mixed), rounded_if_mixed(g.y, op.mixed));
                data[out_img + (y * op.w + x) * channels] = rnd.x;
                data[out_img + (y * op.w + x) * channels + 1] = rnd.y;
            }
            total += rnd;
        }
    }

    sums[lane] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(lane) < pairs) {
        float2 s = float2(0.0f);
        for (int c = 0; c < columns; ++c) s += sums[c * pairs + int(lane)];
        int dst = op.offsets.w + (n * tiles_per_img + tile) * channels + 2 * int(lane);
        fp32_buf[dst] = s.x;
        fp32_buf[dst + 1] = s.y;
    }
}

kernel void gaterv2_local_gate_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in;
    threadgroup float2 sums[128];
    gv2_local_gate_impl<half>(data, packed, fp32_buf, op, tg, lane, sums);
}

kernel void gaterv2_local_gate_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in;
    threadgroup float2 sums[128];
    gv2_local_gate_impl<float>(data, packed, fp32_buf, op, tg, lane, sums);
}

// ============================================================================
// PoolProject: average pool reduction + 1x1 sca * gamma0 in fp32_buf
// ============================================================================
kernel void gaterv2_pool_project(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)data; (void)rgb_in;
    constexpr int NSG = 8; // 256 threads
    threadgroup float s_part[NSG][256];
    threadgroup float s_mean[256];
    threadgroup float red[4][32];
    int channels = op.output_channels;
    int bpi = (channels + 3) / 4;
    int n = int(tg.x) / bpi;
    if (n >= op.batch) return;
    int o_base = (int(tg.x) % bpi) * 4;
    int tiles = op.scratch;
    int pixels = op.input_h * op.input_w;
    int part_b = op.offsets.x + n * tiles * channels;

    // Coalesced channel-major partial reduction across 8 simdgroups.
    for (int c = int(lane); c < channels; c += 32) {
        float s = 0.0f;
        for (int t = int(sg_id); t < tiles; t += NSG) {
            s += fp32_buf[part_b + t * channels + c];
        }
        s_part[sg_id][c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_px = 1.0f / float(pixels);
    for (int c = int(tid); c < channels; c += 256) {
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (int g = 0; g < NSG; ++g) s += s_part[g][c];
        s_mean[c] = s * inv_px;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < 128) {
        int q = int(tid) / 32;
        int sub = int(tid) % 32;
        int o = o_base + q;
        float acc = 0.0f;
        if (o < channels) {
            int wr = o * channels;
            for (int i = sub; i < channels; i += 32) acc = fma(param_f32(packed, op.weights.x, wr + i), s_mean[i], acc);
        }
        red[q][sub] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < 128) {
        int q = int(tid) / 32;
        int sub = int(tid) % 32;
        int o = o_base + q;
        if (sub == 0 && o < channels) {
            float sum = 0.0f;
            for (int i = 0; i < 32; ++i) sum += red[q][i];
            float b = param_f32(packed, op.weights.y, o);
            float g0 = param_f32(packed, op.weights.z, o);
            fp32_buf[op.output_offset + n * channels + o] = (sum + b) * g0;
        }
    }
}

// ============================================================================
// MishInception gate (3x3 / 1x11 / 11x1)
// ============================================================================
template <typename T>
static void gv2_inception_impl(
    device T* data, device const uint* packed, constant Push& op, uint3 tg, uint lane,
    threadgroup vec<T, 4> staged[26 * 16], threadgroup float4 branch_w[11]
) {
    constexpr int TILE = 16;
    int pixels = op.batch * op.h * op.w;
    int hidden = op.output_channels;
    int band = hidden / 12;
    int g = int(tg.x);

    if (band % 4 != 0) {
        int i = g * 256 + int(lane);
        if (i >= pixels * hidden) return;
        int p = i / hidden;
        int c = i % hidden;
        int x = p % op.w;
        int y = (p / op.w) % op.h;
        int stride = op.channels.x;
        int identity = hidden - 3 * band;
        int sb = op.offsets.x + p * stride;
        float gate = float(data[sb + c]);
        float val;
        if (c < identity) {
            val = float(data[sb + hidden + c]);
        } else {
            int z = c - identity;
            int part = z / band;
            int b = z % band;
            int kw = part == 1 ? 11 : (part == 0 ? 3 : 1);
            int kh = part == 2 ? 11 : (part == 0 ? 3 : 1);
            int tap_off = part == 0 ? 0 : (part == 1 ? 9 : 20);
            int hx = kw / 2, hy = kh / 2;
            val = param_f32(packed, op.weights.y, part * band + b);
            for (int dy = -hy; dy <= hy; ++dy) {
                if (y + dy < 0 || y + dy >= op.h) continue;
                for (int dx = -hx; dx <= hx; ++dx) {
                    if (x + dx < 0 || x + dx >= op.w) continue;
                    int tap = (dy + hy) * kw + dx + hx;
                    float s = float(data[op.offsets.x + (p + dy * op.w + dx) * stride + hidden + c]);
                    val = fma(s, param_f32(packed, op.weights.x, (tap_off + tap) * band + b), val);
                }
            }
        }
        store_act(data, op.output_offset + p * hidden + c, mish_f(gate) * val, op.mixed);
        return;
    }

    int identity = (hidden - 3 * band) / 4;
    int id_groups = (pixels * identity + 255) / 256;
    if (g < id_groups) {
        int i = g * 256 + int(lane);
        if (i >= pixels * identity) return;
        int p = i / identity;
        int c = 4 * (i % identity);
        int base = op.offsets.x + p * op.channels.x + c;
        store4(data, op.output_offset + p * hidden + c, mish4(gv2_load4(data, base)) * gv2_load4(data, base + hidden), op.mixed);
        return;
    }

    g -= id_groups;
    int bq = band / 4;
    int tiles_x = (op.w + TILE - 1) / TILE;
    int tiles_y = (op.h + TILE - 1) / TILE;
    int tiles = op.batch * tiles_y * tiles_x;
    int part = g / (bq * tiles);
    int quartet = (g / tiles) % bq;
    int tile = g % tiles;
    int n = tile / (tiles_y * tiles_x);
    int x0 = (tile % tiles_x) * TILE;
    int y0 = ((tile / tiles_x) % tiles_y) * TILE;

    int kw = part == 1 ? 11 : (part == 0 ? 3 : 1);
    int kh = part == 2 ? 11 : (part == 0 ? 3 : 1);
    int tap_off = part == 0 ? 0 : (part == 1 ? 9 : 20);
    int hx = kw / 2, hy = kh / 2;
    int span_x = TILE + 2 * hx;
    int c = hidden - 3 * band + part * band + 4 * quartet;
    int src = op.offsets.x + hidden + c;
    int image = n * op.h * op.w;
    int b = c % band;
    int taps = kw * kh;
    int tap_b = tap_off * band + b;
    if (int(lane) < taps) branch_w[lane] = param4<true>(packed, op.weights.x, tap_b + int(lane) * band);
    for (int i = int(lane); i < span_x * (TILE + 2 * hy); i += 256) {
        int x = x0 - hx + i % span_x;
        int y = y0 - hy + i / span_x;
        bool inside = (x >= 0 && x < op.w && y >= 0 && y < op.h);
        staged[i] = inside ? vec<T, 4>(gv2_load4(data, src + (image + y * op.w + x) * op.channels.x)) : vec<T, 4>(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int tx = int(lane) % TILE;
    int ty = int(lane) / TILE;
    int x = x0 + tx, y = y0 + ty;
    if (x >= op.w || y >= op.h) return;
    int p = image + y * op.w + x;
    // `staged` is already zero-padded outside [0, h) x [0, w), so inner loops are branchless.
    float4 val = param4<true>(packed, op.weights.y, part * band + b);
    if (part == 0) {
        #pragma clang loop unroll(full)
        for (int dy = 0; dy < 3; ++dy) {
            #pragma clang loop unroll(full)
            for (int dx = 0; dx < 3; ++dx) {
                val = fma(float4(staged[(ty + dy) * 18 + tx + dx]), branch_w[dy * 3 + dx], val);
            }
        }
    } else if (part == 1) {
        #pragma clang loop unroll(full)
        for (int dx = 0; dx < 11; ++dx) {
            val = fma(float4(staged[ty * 26 + tx + dx]), branch_w[dx], val);
        }
    } else {
        #pragma clang loop unroll(full)
        for (int dy = 0; dy < 11; ++dy) {
            val = fma(float4(staged[(ty + dy) * 16 + tx]), branch_w[dy], val);
        }
    }
    float4 gate = gv2_load4(data, op.offsets.x + p * op.channels.x + c);
    store4(data, op.output_offset + p * hidden + c, mish4(gate) * val, op.mixed);
}

kernel void gaterv2_inception_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)fp32_buf;
    threadgroup half4 staged[26 * 16];
    threadgroup float4 branch_w[11];
    gv2_inception_impl<half>(data, packed, op, tg, lane, staged, branch_w);
}

kernel void gaterv2_inception_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)fp32_buf;
    threadgroup float4 staged[26 * 16];
    threadgroup float4 branch_w[11];
    gv2_inception_impl<float>(data, packed, op, tg, lane, staged, branch_w);
}

// ============================================================================
// 1x1 conv slice reading T* data[offsets.x + px*channels.x + channel_offset]
// and writing FP32 to fp32_buf[output_offset + px*output_channels].
// ============================================================================
template <typename T, bool FloatWeights>
static void gv2_conv_slice_f32_out_impl(
    device const T* data, device const uint* packed, device float* fp32_buf,
    constant Push& op, uint3 tg, uint2 lid, uint tid,
    threadgroup float inputs[32][16], threadgroup float filters[16][32]
) {
    constexpr int TILE = 32;
    constexpr int DEPTH = 16;
    int output_blocks = (op.output_channels + TILE - 1) / TILE;
    int base_pixel = int(tg.x) / output_blocks * TILE;
    int base_channel = int(tg.x) % output_blocks * TILE;
    int total_pixels = op.batch * op.h * op.w;
    if (base_pixel >= total_pixels) return;
    int lx = int(lid.x), ly = int(lid.y);
    int cin = op.channels.x - op.channel_offset;
    float4 sum[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    for (int start = 0; start < cin; start += DEPTH) {
        for (int i = 0; i < 8; ++i) {
            int linear = int(tid) + 64 * i;
            int spatial = linear / DEPTH;
            int k = linear % DEPTH;
            int coord = start + k;
            int pixel = base_pixel + spatial;
            int channel = base_channel + spatial;
            inputs[spatial][k] = (pixel < total_pixels && coord < cin)
                ? load_act(data, op.offsets.x + pixel * op.channels.x + op.channel_offset + coord) : 0.0f;
            filters[k][spatial] = (channel < op.output_channels && coord < cin)
                ? param<FloatWeights>(packed, op.weights.x, channel * cin + coord) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < DEPTH; ++k) {
            float4 b = float4(filters[k][lx], filters[k][lx + 8], filters[k][lx + 16], filters[k][lx + 24]);
            for (int r = 0; r < 4; ++r) sum[r] = fma(float4(inputs[ly + 8 * r][k]), b, sum[r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = 0; r < 4; ++r) {
        int pixel = base_pixel + ly + 8 * r;
        if (pixel >= total_pixels) break;
        for (int j = 0; j < 4; ++j) {
            int channel = base_channel + lx + 8 * j;
            if (channel < op.output_channels) {
                float bias = op.weights.y >= 0 ? param_f32(packed, op.weights.y, channel) : 0.0f;
                fp32_buf[op.output_offset + pixel * op.output_channels + channel] = sum[r][j] + bias;
            }
        }
    }
}

kernel void gaterv2_conv_slice_f32_out_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in;
    threadgroup float inputs[32][16];
    threadgroup float filters[16][32];
    gv2_conv_slice_f32_out_impl<half, false>(data, packed, fp32_buf, op, tg, lid.xy, tid, inputs, filters);
}

kernel void gaterv2_conv_slice_f32_out_f32(
    device const float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in;
    threadgroup float inputs[32][16];
    threadgroup float filters[16][32];
    gv2_conv_slice_f32_out_impl<float, true>(data, packed, fp32_buf, op, tg, lid.xy, tid, inputs, filters);
}

// Fast zero-barrier direct-from-device 1x1 GEMM reading half slice (stride = op.channels.x,
// start = op.channel_offset) and writing FP32 to fp32_buf. Requires M % 64 == 0, N % 64 == 0, K % 8 == 0.
kernel void gaterv2_gemm_slice_f32_out_f16(
    device const half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in;
    constexpr int BM = 64, BN = 64, SG_COLS = 2;
    threadgroup float sg_out[4][64];

    int out_blocks = op.output_channels / BN;
    int base_m = (int(tg.x) / out_blocks) * BM;
    int base_n = (int(tg.x) % out_blocks) * BN;
    int a_stride = op.channels.x;
    int cin = a_stride - op.channel_offset;
    int cout = op.output_channels;
    int sg_m = int(sg_id / SG_COLS) * 32;
    int sg_n = int(sg_id % SG_COLS) * 32;

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (int mi = 0; mi < 4; ++mi) {
        #pragma clang loop unroll(full)
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    device const half* A = data + op.offsets.x + (base_m + sg_m) * a_stride + op.channel_offset;
    device const half* B = reinterpret_cast<device const half*>(packed + (op.weights.x >> 2)) + (base_n + sg_n) * cin;
    for (int k = 0; k < cin; k += 8, A += 8, B += 8) {
        simdgroup_half8x8 a[4], b[4];
        #pragma clang loop unroll(full)
        for (int mi = 0; mi < 4; ++mi) simdgroup_load(a[mi], A + mi * 8 * a_stride, ulong(a_stride), ulong2(0, 0), false);
        #pragma clang loop unroll(full)
        for (int ni = 0; ni < 4; ++ni) simdgroup_load(b[ni], B + ni * 8 * cin, ulong(cin), ulong2(0, 0), true);
        #pragma clang loop unroll(full)
        for (int mi = 0; mi < 4; ++mi) {
            #pragma clang loop unroll(full)
            for (int ni = 0; ni < 4; ++ni) simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b[ni], acc[mi][ni]);
        }
    }

    threadgroup float* st = sg_out[sg_id];
    int lr = int(lane) / 4;
    int lc = int(lane % 4) * 2;
    int si = lr * 8 + lc;
    for (int ni = 0; ni < 4; ++ni) {
        int col = base_n + sg_n + ni * 8 + lc;
        float b0 = op.weights.y >= 0 ? param_f32(packed, op.weights.y, col) : 0.0f;
        float b1 = op.weights.y >= 0 ? param_f32(packed, op.weights.y, col + 1) : 0.0f;
        for (int mi = 0; mi < 4; ++mi) {
            simdgroup_store(acc[mi][ni], st, 8, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            int row = base_m + sg_m + mi * 8 + lr;
            *reinterpret_cast<device float2*>(fp32_buf + op.output_offset + row * cout + col) =
                float2(st[si] + b0, st[si + 1] + b1);
            if (!(ni == 3 && mi == 3)) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// Linear attention (FP32 state in fp32_buf) + fused MishGate output
// ============================================================================
kernel void gaterv2_attn_prepare(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)data; (void)packed; (void)rgb_in;
    threadgroup float normalized[64][65];
    threadgroup float value_tile[64][33];
    threadgroup float red[256];

    int keys = op.channels.x;
    int values = op.output_channels;
    int tokens = op.h * op.w;
    int chunks = (tokens + 63) / 64;
    int slices = (values + 31) / 32;
    int g = int(tg.x);
    int slice = g % slices;
    int rest = g / slices;
    int chunk = rest % chunks;
    int n = rest / chunks;
    if (n >= op.batch) return;

    int t0 = chunk * 64;
    int count = min(64, tokens - t0);
    int stride = 2 * keys + values;
    int base = op.offsets.x + (n * tokens + t0) * stride;

    int grp = int(lane) / 32;
    int sub = int(lane) % 32;
    for (int t = grp; t < 64; t += 8) {
        bool in_r = (t < count);
        int row = base + t * stride;
        float ka = (in_r && sub < keys) ? fp32_buf[row + keys + sub] : 0.0f;
        float kb = (in_r && sub + 32 < keys) ? fp32_buf[row + keys + sub + 32] : 0.0f;
        red[lane] = fma(kb, kb, ka * ka);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int step = 16; step >= 1; step >>= 1) {
            if (sub < step) red[lane] += red[lane + step];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (in_r) {
            float k_inv = rsqrt(red[grp * 32]);
            normalized[t][sub] = ka * k_inv;
            normalized[t][sub + 32] = kb * k_inv;
        } else {
            normalized[t][sub] = 0.0f;
            normalized[t][sub + 32] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (slice == 0) {
            float qa = (in_r && sub < keys) ? fp32_buf[row + sub] : 0.0f;
            float qb = (in_r && sub + 32 < keys) ? fp32_buf[row + sub + 32] : 0.0f;
            red[lane] = fma(qb, qb, qa * qa);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int step = 16; step >= 1; step >>= 1) {
                if (sub < step) red[lane] += red[lane + step];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (in_r) {
                float q_inv = rsqrt(red[grp * 32]);
                if (sub < keys) fp32_buf[row + sub] = qa * q_inv;
                if (sub + 32 < keys) fp32_buf[row + sub + 32] = qb * q_inv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    int c0 = slice * 32;
    for (int i = int(lane); i < 64 * 32; i += 256) {
        int t = i / 32;
        int c = i % 32;
        value_tile[t][c] = (t < count && c0 + c < values) ? fp32_buf[base + t * stride + 2 * keys + c0 + c] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int slot_size = keys + values + keys * values;
    bool final_sums = (chunks == 1);
    int slot = final_sums ? n : (n * chunks + chunk);
    int state_b = op.output_offset + slot * slot_size;
    if (slice == 0 && int(lane) < keys) {
        float s = 0.0f;
        for (int t = 0; t < count; ++t) s += normalized[t][lane];
        fp32_buf[state_b + int(lane)] = final_sums ? (s + as_type<float>(op.scratch)) : s;
    }

    int c = int(lane) % 32;
    int eighth = int(lane) / 32;
    if (c0 + c >= values) return;
    if (eighth == 0) {
        float total = 0.0f;
        for (int t = 0; t < count; ++t) total += value_tile[t][c];
        fp32_buf[state_b + keys + c0 + c] = total;
    }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int t = 0; t < count; ++t) {
        float v = value_tile[t][c];
        #pragma clang loop unroll(full)
        for (int m = 0; m < 8; ++m) acc[m] = fma(normalized[t][eighth * 8 + m], v, acc[m]);
    }
    int mat_b = state_b + keys + values;
    #pragma clang loop unroll(full)
    for (int m = 0; m < 8; ++m) {
        int key = eighth * 8 + m;
        if (key < keys) fp32_buf[mat_b + key * values + c0 + c] = acc[m];
    }
}

kernel void gaterv2_attn_reduce(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    (void)data; (void)packed; (void)rgb_in;
    int n = int(tg.x);
    if (n >= op.batch) return;
    int keys = op.channels.x;
    int values = op.output_channels;
    int chunks = (op.h * op.w + 63) / 64;
    int slot_size = keys + values + keys * values;
    int sb = op.offsets.x + n * chunks * slot_size;
    int db = op.output_offset + n * slot_size;
    float eps = as_type<float>(op.scratch);
    for (int i = int(lane); i < slot_size; i += 256) {
        float s = 0.0f;
        for (int c = 0; c < chunks; ++c) s += fp32_buf[sb + c * slot_size + i];
        if (i < keys) s += eps;
        fp32_buf[db + i] = s;
    }
}

template <typename T>
static void gv2_attn_gate_impl(
    device T* data, device const float* fp32_buf, constant Push& op, uint gid
) {
    int q = int(gid);
    int keys = op.channels.x;
    int values = op.output_channels;
    int hidden = 3 * values / 2;
    int vectors = hidden / 4;
    int token = q / vectors;
    int tokens = op.h * op.w;
    if (token >= op.batch * tokens) return;
    int ch = 4 * (q % vectors);
    int exp_b = op.offsets.x + token * 2 * hidden;
    float4 gate = gv2_load4(data, exp_b + ch);
    int identity = hidden - values;
    float4 val;
    if (ch < identity) {
        val = gv2_load4(data, exp_b + hidden + ch);
    } else {
        int c0 = ch - identity;
        int n = token / tokens;
        int qb = op.offsets.y + token * (2 * keys + values);
        int slot_size = keys + values + keys * values;
        int sb = op.offsets.z + n * slot_size;
        int mb = sb + keys + values + c0;
        float contraction = 0.0f;
        float4 prod = float4(0.0f);
        for (int i = 0; i < keys; ++i) {
            float qv = fp32_buf[qb + i];
            contraction = fma(qv, fp32_buf[sb + i], contraction);
            prod = fma(float4(qv), *reinterpret_cast<device const float4*>(fp32_buf + mb + i * values), prod);
        }
        float inv = 1.0f / (float(tokens) + contraction);
        float4 vsum = *reinterpret_cast<device const float4*>(fp32_buf + sb + keys + c0);
        val = (vsum + prod) * inv;
    }
    store4(data, op.output_offset + token * hidden + ch, mish4(gate) * val, op.mixed);
}

kernel void gaterv2_attn_gate_f16(
    device half* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) { (void)packed; (void)rgb_in; gv2_attn_gate_impl<half>(data, fp32_buf, op, gid); }

kernel void gaterv2_attn_gate_f32(
    device float* data [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]], device float* fp32_buf [[buffer(3)]],
    constant Push& op [[buffer(4)]], uint gid [[thread_position_in_grid]]
) { (void)packed; (void)rgb_in; gv2_attn_gate_impl<float>(data, fp32_buf, op, gid); }
