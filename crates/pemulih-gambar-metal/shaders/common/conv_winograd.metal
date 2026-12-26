#include "math.h"

// Winograd F(2x2, 3x3) convolution for 32 -> 32 channel, stride-1 3x3 layers.
// Exact MSL port of shaders/common/conv_winograd_reuse.comp:
// 1 simdgroup (32 threads) processes 4 adjacent 2x2 output tiles (8x2 strip).
// Filter layout (transformed on host): [row=4, cin=32, cout=32, col=4] half4.
// Accumulates 16-term half4 partials into float4 for accuracy + 2x FP16 ALU rate.
// op.scratch != 0 fuses SiLU.

static inline float4 transform_input_row(float4 v) {
    return float4(v.x - v.z, v.y + v.z, v.z - v.y, v.y - v.w);
}

static inline float read_image_wino(device const half* data, constant Push& op, int image, int y, int x, int c) {
    if (y < 0 || y >= op.h || x < 0 || x >= op.w) return 0.0f;
    return float(data[op.offsets.x + ((image * op.h + y) * op.w + x) * 32 + c]);
}

static inline void transform_single_tile(
    device const half* data,
    constant Push& op,
    threadgroup half4 image_tile[4][4][32],
    int image,
    int py,
    int px,
    int c,
    int slot
) {
    float4 d0 = float4(0.0f), d1 = float4(0.0f), d2 = float4(0.0f), d3 = float4(0.0f);
    if (image < op.batch) {
        if (px > 0 && px + 2 < op.w && py > 0 && py + 2 < op.h) {
            int r = op.offsets.x + ((image * op.h + py - 1) * op.w + px - 1) * 32 + c;
            int stride = op.w * 32;
            d0 = transform_input_row(float4(float(data[r]), float(data[r + 32]), float(data[r + 64]), float(data[r + 96])));
            r += stride;
            d1 = transform_input_row(float4(float(data[r]), float(data[r + 32]), float(data[r + 64]), float(data[r + 96])));
            r += stride;
            d2 = transform_input_row(float4(float(data[r]), float(data[r + 32]), float(data[r + 64]), float(data[r + 96])));
            r += stride;
            d3 = transform_input_row(float4(float(data[r]), float(data[r + 32]), float(data[r + 64]), float(data[r + 96])));
        } else {
            d0 = transform_input_row(float4(
                read_image_wino(data, op, image, py - 1, px - 1, c),
                read_image_wino(data, op, image, py - 1, px, c),
                read_image_wino(data, op, image, py - 1, px + 1, c),
                read_image_wino(data, op, image, py - 1, px + 2, c)
            ));
            d1 = transform_input_row(float4(
                read_image_wino(data, op, image, py, px - 1, c),
                read_image_wino(data, op, image, py, px, c),
                read_image_wino(data, op, image, py, px + 1, c),
                read_image_wino(data, op, image, py, px + 2, c)
            ));
            d2 = transform_input_row(float4(
                read_image_wino(data, op, image, py + 1, px - 1, c),
                read_image_wino(data, op, image, py + 1, px, c),
                read_image_wino(data, op, image, py + 1, px + 1, c),
                read_image_wino(data, op, image, py + 1, px + 2, c)
            ));
            d3 = transform_input_row(float4(
                read_image_wino(data, op, image, py + 2, px - 1, c),
                read_image_wino(data, op, image, py + 2, px, c),
                read_image_wino(data, op, image, py + 2, px + 1, c),
                read_image_wino(data, op, image, py + 2, px + 2, c)
            ));
        }
    }
    image_tile[slot][0][c] = half4(d0 - d2);
    image_tile[slot][1][c] = half4(d1 + d2);
    image_tile[slot][2][c] = half4(d2 - d1);
    image_tile[slot][3][c] = half4(d1 - d3);
}

static inline half finish_wino(float value, bool apply_silu) {
    if (apply_silu) {
        value = round_binary16(value);
        value *= sigmoid_f(value);
    }
    return half(value);
}

static inline half finish_wino_span(float value, float b_val) {
    float x = round_binary16(value);
    return half((x + b_val) * (sigmoid_f(x) - 0.5f));
}

static inline void write_out_wino(
    device half* data,
    constant Push& op,
    int image,
    int py,
    int px,
    int ch,
    float4 first,
    float4 second,
    float bias,
    int fuse_mode
) {
    if (image >= op.batch) return;
    if (fuse_mode == 2) {
        int b_off = op.more[0].x;
        if (py + 1 < op.h && px + 1 < op.w) {
            int rel0 = ((image * op.h + py) * op.w + px) * 32 + ch;
            int rel1 = rel0 + op.w * 32;
            data[op.output_offset + rel0]      = finish_wino_span((first.x + first.y + first.z) + bias, float(data[b_off + rel0]));
            data[op.output_offset + rel0 + 32] = finish_wino_span((first.y - first.z - first.w) + bias, float(data[b_off + rel0 + 32]));
            data[op.output_offset + rel1]      = finish_wino_span((second.x + second.y + second.z) + bias, float(data[b_off + rel1]));
            data[op.output_offset + rel1 + 32] = finish_wino_span((second.y - second.z - second.w) + bias, float(data[b_off + rel1 + 32]));
        } else {
            for (int dy = 0; dy < 2 && py + dy < op.h; ++dy) {
                float4 row = dy == 0 ? first : second;
                int rel = ((image * op.h + py + dy) * op.w + px) * 32 + ch;
                for (int dx = 0; dx < 2 && px + dx < op.w; ++dx) {
                    float value = (dx == 0 ? row.x + row.y + row.z : row.y - row.z - row.w) + bias;
                    data[op.output_offset + rel + dx * 32] = finish_wino_span(value, float(data[b_off + rel + dx * 32]));
                }
            }
        }
        return;
    }
    bool apply_silu = fuse_mode == 1;
    if (py + 1 < op.h && px + 1 < op.w) {
        int base0 = op.output_offset + ((image * op.h + py) * op.w + px) * 32 + ch;
        int base1 = base0 + op.w * 32;
        data[base0] = finish_wino((first.x + first.y + first.z) + bias, apply_silu);
        data[base0 + 32] = finish_wino((first.y - first.z - first.w) + bias, apply_silu);
        data[base1] = finish_wino((second.x + second.y + second.z) + bias, apply_silu);
        data[base1 + 32] = finish_wino((second.y - second.z - second.w) + bias, apply_silu);
    } else {
        for (int dy = 0; dy < 2 && py + dy < op.h; ++dy) {
            float4 row = dy == 0 ? first : second;
            int base = op.output_offset + ((image * op.h + py + dy) * op.w + px) * 32 + ch;
            for (int dx = 0; dx < 2 && px + dx < op.w; ++dx) {
                float value = (dx == 0 ? row.x + row.y + row.z : row.y - row.z - row.w) + bias;
                data[base + dx * 32] = finish_wino(value, apply_silu);
            }
        }
    }
}

template <bool FloatBias>
static void winograd_32x32_impl(
    device half* data,
    device const uint* packed,
    constant Push& op,
    uint group,
    uint ch_u,
    threadgroup half4 image_tile[4][4][32]
) {
    constexpr int TILES = 4;
    int tiles_wide = (op.w + 1) / 2;
    int tiles_high = (op.h + 1) / 2;
    int tile_count = tiles_wide * tiles_high;
    int tile0 = int(group) * TILES;
    if (tile0 >= op.batch * tile_count) return;

    int ch = int(ch_u);
    int img0 = tile0 / tile_count;
    int rem0 = tile0 - img0 * tile_count;
    int tx0 = rem0 % tiles_wide;
    int ty0 = rem0 / tiles_wide;
    int px0 = 2 * tx0;
    int py0 = 2 * ty0;
    int fuse_mode = op.scratch;

    bool full_input = img0 < op.batch && tx0 + 3 < tiles_wide && px0 > 0 && px0 + 8 < op.w && py0 > 0 && py0 + 2 < op.h;
    if (full_input) {
        // Stream one row at a time (10 floats instead of 40) to keep register pressure low.
        int r0 = op.offsets.x + ((img0 * op.h + py0 - 1) * op.w + px0 - 1) * 32 + ch;
        int stride = op.w * 32;
        half4 d_prev0[4], d_prev1[4];
        {
            float rb[10];
            for (int rx = 0; rx < 10; ++rx) rb[rx] = float(data[r0 + rx * 32]);
            for (int t = 0; t < 4; ++t) {
                int sx = t * 2;
                d_prev0[t] = half4(transform_input_row(float4(rb[sx], rb[sx + 1], rb[sx + 2], rb[sx + 3])));
            }
        }
        {
            float rb[10];
            int rr = r0 + stride;
            for (int rx = 0; rx < 10; ++rx) rb[rx] = float(data[rr + rx * 32]);
            for (int t = 0; t < 4; ++t) {
                int sx = t * 2;
                d_prev1[t] = half4(transform_input_row(float4(rb[sx], rb[sx + 1], rb[sx + 2], rb[sx + 3])));
            }
        }
        half4 d_row2[4];
        {
            float rb[10];
            int rr = r0 + 2 * stride;
            for (int rx = 0; rx < 10; ++rx) rb[rx] = float(data[rr + rx * 32]);
            for (int t = 0; t < 4; ++t) {
                int sx = t * 2;
                d_row2[t] = half4(transform_input_row(float4(rb[sx], rb[sx + 1], rb[sx + 2], rb[sx + 3])));
                image_tile[t][0][ch] = d_prev0[t] - d_row2[t];
                image_tile[t][1][ch] = d_prev1[t] + d_row2[t];
                image_tile[t][2][ch] = d_row2[t] - d_prev1[t];
            }
        }
        {
            float rb[10];
            int rr = r0 + 3 * stride;
            for (int rx = 0; rx < 10; ++rx) rb[rx] = float(data[rr + rx * 32]);
            for (int t = 0; t < 4; ++t) {
                int sx = t * 2;
                half4 d3 = half4(transform_input_row(float4(rb[sx], rb[sx + 1], rb[sx + 2], rb[sx + 3])));
                image_tile[t][3][ch] = d_prev1[t] - d3;
            }
        }
    } else {
        for (int t = 0; t < TILES; ++t) {
            int tile = tile0 + t;
            int img = tile / tile_count;
            int rem = tile - img * tile_count;
            transform_single_tile(data, op, image_tile, img, 2 * (rem / tiles_wide), 2 * (rem % tiles_wide), ch, t);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const half4* filters = reinterpret_cast<device const half4*>(packed + (op.weights.x >> 2));
    half4 sum0[4], sum1[4], sum2[4], sum3[4];
    for (int row = 0; row < 4; ++row) {
        int row_base = row * 1024 + ch;
        half4 pa0 = half4(0.0h), pa1 = half4(0.0h), pa2 = half4(0.0h), pa3 = half4(0.0h);
        for (int c = 0; c < 16; ++c) {
            half4 w = filters[row_base + c * 32];
            pa0 = fma(image_tile[0][row][c], w, pa0);
            pa1 = fma(image_tile[1][row][c], w, pa1);
            pa2 = fma(image_tile[2][row][c], w, pa2);
            pa3 = fma(image_tile[3][row][c], w, pa3);
        }
        half4 pb0 = half4(0.0h), pb1 = half4(0.0h), pb2 = half4(0.0h), pb3 = half4(0.0h);
        for (int c = 16; c < 32; ++c) {
            half4 w = filters[row_base + c * 32];
            pb0 = fma(image_tile[0][row][c], w, pb0);
            pb1 = fma(image_tile[1][row][c], w, pb1);
            pb2 = fma(image_tile[2][row][c], w, pb2);
            pb3 = fma(image_tile[3][row][c], w, pb3);
        }
        sum0[row] = pa0 + pb0;
        sum1[row] = pa1 + pb1;
        sum2[row] = pa2 + pb2;
        sum3[row] = pa3 + pb3;
    }

    float4 f0 = float4(sum0[0]) + float4(sum0[1]) + float4(sum0[2]);
    float4 s0 = float4(sum0[1]) - float4(sum0[2]) - float4(sum0[3]);
    float4 f1 = float4(sum1[0]) + float4(sum1[1]) + float4(sum1[2]);
    float4 s1 = float4(sum1[1]) - float4(sum1[2]) - float4(sum1[3]);
    float4 f2 = float4(sum2[0]) + float4(sum2[1]) + float4(sum2[2]);
    float4 s2 = float4(sum2[1]) - float4(sum2[2]) - float4(sum2[3]);
    float4 f3 = float4(sum3[0]) + float4(sum3[1]) + float4(sum3[2]);
    float4 s3 = float4(sum3[1]) - float4(sum3[2]) - float4(sum3[3]);

    float bias = op.weights.y >= 0 ? param<FloatBias>(packed, op.weights.y, ch) : 0.0f;
    bool full_strip = img0 < op.batch && tx0 + 3 < tiles_wide && px0 + 7 < op.w && py0 + 1 < op.h;
    if (full_strip) {
        write_out_wino(data, op, img0, py0, px0, ch, f0, s0, bias, fuse_mode);
        write_out_wino(data, op, img0, py0, px0 + 2, ch, f1, s1, bias, fuse_mode);
        write_out_wino(data, op, img0, py0, px0 + 4, ch, f2, s2, bias, fuse_mode);
        write_out_wino(data, op, img0, py0, px0 + 6, ch, f3, s3, bias, fuse_mode);
    } else {
        for (int t = 0; t < TILES; ++t) {
            int tile = tile0 + t;
            int img = tile / tile_count;
            int rem = tile - img * tile_count;
            float4 ff = t == 0 ? f0 : (t == 1 ? f1 : (t == 2 ? f2 : f3));
            float4 ss = t == 0 ? s0 : (t == 1 ? s1 : (t == 2 ? s2 : s3));
            write_out_wino(data, op, img, 2 * (rem / tiles_wide), 2 * (rem % tiles_wide), ch, ff, ss, bias, fuse_mode);
        }
    }
}

kernel void gaterv3_winograd_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half4 image_tile[4][4][32];
    winograd_32x32_impl<false>(data, packed, op, tg.x, lane, image_tile);
}

kernel void gaterv3_winograd_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half4 image_tile[4][4][32];
    winograd_32x32_impl<true>(data, packed, op, tg.x, lane, image_tile);
}

static inline float read_image_wino_f32(device const float* data, constant Push& op, int image, int y, int x, int c) {
    if (y < 0 || y >= op.h || x < 0 || x >= op.w) return 0.0f;
    return data[op.offsets.x + ((image * op.h + y) * op.w + x) * 32 + c];
}

static inline float finish_wino_f32(float value, bool apply_silu) {
    return apply_silu ? value * sigmoid_f(value) : value;
}

static inline float finish_wino_span_f32(float value, float b_val) {
    return (value + b_val) * (sigmoid_f(value) - 0.5f);
}

static inline void write_out_wino_f32(
    device float* data,
    constant Push& op,
    int image,
    int py,
    int px,
    int ch,
    float4 first,
    float4 second,
    float bias,
    int fuse_mode
) {
    if (image >= op.batch) return;
    if (fuse_mode == 2) {
        int b_off = op.more[0].x;
        if (py + 1 < op.h && px + 1 < op.w) {
            int rel0 = ((image * op.h + py) * op.w + px) * 32 + ch;
            int rel1 = rel0 + op.w * 32;
            data[op.output_offset + rel0]      = finish_wino_span_f32((first.x + first.y + first.z) + bias, data[b_off + rel0]);
            data[op.output_offset + rel0 + 32] = finish_wino_span_f32((first.y - first.z - first.w) + bias, data[b_off + rel0 + 32]);
            data[op.output_offset + rel1]      = finish_wino_span_f32((second.x + second.y + second.z) + bias, data[b_off + rel1]);
            data[op.output_offset + rel1 + 32] = finish_wino_span_f32((second.y - second.z - second.w) + bias, data[b_off + rel1 + 32]);
        } else {
            for (int dy = 0; dy < 2 && py + dy < op.h; ++dy) {
                float4 row = dy == 0 ? first : second;
                int rel = ((image * op.h + py + dy) * op.w + px) * 32 + ch;
                for (int dx = 0; dx < 2 && px + dx < op.w; ++dx) {
                    float value = (dx == 0 ? row.x + row.y + row.z : row.y - row.z - row.w) + bias;
                    data[op.output_offset + rel + dx * 32] = finish_wino_span_f32(value, data[b_off + rel + dx * 32]);
                }
            }
        }
        return;
    }
    bool apply_silu = fuse_mode == 1;
    if (py + 1 < op.h && px + 1 < op.w) {
        int base0 = op.output_offset + ((image * op.h + py) * op.w + px) * 32 + ch;
        int base1 = base0 + op.w * 32;
        data[base0] = finish_wino_f32((first.x + first.y + first.z) + bias, apply_silu);
        data[base0 + 32] = finish_wino_f32((first.y - first.z - first.w) + bias, apply_silu);
        data[base1] = finish_wino_f32((second.x + second.y + second.z) + bias, apply_silu);
        data[base1 + 32] = finish_wino_f32((second.y - second.z - second.w) + bias, apply_silu);
    } else {
        for (int dy = 0; dy < 2 && py + dy < op.h; ++dy) {
            float4 row = dy == 0 ? first : second;
            int base = op.output_offset + ((image * op.h + py + dy) * op.w + px) * 32 + ch;
            for (int dx = 0; dx < 2 && px + dx < op.w; ++dx) {
                float value = (dx == 0 ? row.x + row.y + row.z : row.y - row.z - row.w) + bias;
                data[base + dx * 32] = finish_wino_f32(value, apply_silu);
            }
        }
    }
}

// Full-precision Winograd F(2x2, 3x3) for 32 -> 32 stride-1 3x3 FP32 layers.
// 1 simdgroup (32 threads) processes 4 adjacent 2x2 output tiles (8x2 strip).
// Filter layout: [row=4, cin=32, cout=32, col=4] float4.
kernel void gaterv3_winograd_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float4 image_tile[4][4][32];
    constexpr int TILES = 4;
    int tiles_wide = (op.w + 1) / 2;
    int tiles_high = (op.h + 1) / 2;
    int tile_count = tiles_wide * tiles_high;
    int tile0 = int(tg.x) * TILES;
    if (tile0 >= op.batch * tile_count) return;

    int ch = int(lane);
    int img0 = tile0 / tile_count;
    int rem0 = tile0 - img0 * tile_count;
    int tx0 = rem0 % tiles_wide;
    int ty0 = rem0 / tiles_wide;
    int px0 = 2 * tx0;
    int py0 = 2 * ty0;
    int fuse_mode = op.scratch;

    bool full_input = img0 < op.batch && tx0 + 3 < tiles_wide && px0 > 0 && px0 + 8 < op.w && py0 > 0 && py0 + 2 < op.h;
    if (full_input) {
        int r0 = op.offsets.x + ((img0 * op.h + py0 - 1) * op.w + px0 - 1) * 32 + ch;
        int stride = op.w * 32;
        float4 d_prev0[4], d_prev1[4], d_row2[4];
        {
            float rb[10];
            for (int rx = 0; rx < 10; ++rx) rb[rx] = data[r0 + rx * 32];
            for (int t = 0; t < 4; ++t) {
                int sx = t * 2;
                d_prev0[t] = transform_input_row(float4(rb[sx], rb[sx + 1], rb[sx + 2], rb[sx + 3]));
            }
        }
        {
            float rb[10];
            int rr = r0 + stride;
            for (int rx = 0; rx < 10; ++rx) rb[rx] = data[rr + rx * 32];
            for (int t = 0; t < 4; ++t) {
                int sx = t * 2;
                d_prev1[t] = transform_input_row(float4(rb[sx], rb[sx + 1], rb[sx + 2], rb[sx + 3]));
            }
        }
        {
            float rb[10];
            int rr = r0 + 2 * stride;
            for (int rx = 0; rx < 10; ++rx) rb[rx] = data[rr + rx * 32];
            for (int t = 0; t < 4; ++t) {
                int sx = t * 2;
                d_row2[t] = transform_input_row(float4(rb[sx], rb[sx + 1], rb[sx + 2], rb[sx + 3]));
                image_tile[t][0][ch] = d_prev0[t] - d_row2[t];
                image_tile[t][1][ch] = d_prev1[t] + d_row2[t];
                image_tile[t][2][ch] = d_row2[t] - d_prev1[t];
            }
        }
        {
            float rb[10];
            int rr = r0 + 3 * stride;
            for (int rx = 0; rx < 10; ++rx) rb[rx] = data[rr + rx * 32];
            for (int t = 0; t < 4; ++t) {
                int sx = t * 2;
                float4 d3 = transform_input_row(float4(rb[sx], rb[sx + 1], rb[sx + 2], rb[sx + 3]));
                image_tile[t][3][ch] = d_prev1[t] - d3;
            }
        }
    } else {
        for (int t = 0; t < TILES; ++t) {
            int tile = tile0 + t;
            int img = tile / tile_count;
            int rem = tile - img * tile_count;
            int py = 2 * (rem / tiles_wide);
            int px = 2 * (rem % tiles_wide);
            float4 d0 = float4(0.0f), d1 = float4(0.0f), d2 = float4(0.0f), d3 = float4(0.0f);
            if (img < op.batch) {
                d0 = transform_input_row(float4(
                    read_image_wino_f32(data, op, img, py - 1, px - 1, ch),
                    read_image_wino_f32(data, op, img, py - 1, px, ch),
                    read_image_wino_f32(data, op, img, py - 1, px + 1, ch),
                    read_image_wino_f32(data, op, img, py - 1, px + 2, ch)
                ));
                d1 = transform_input_row(float4(
                    read_image_wino_f32(data, op, img, py, px - 1, ch),
                    read_image_wino_f32(data, op, img, py, px, ch),
                    read_image_wino_f32(data, op, img, py, px + 1, ch),
                    read_image_wino_f32(data, op, img, py, px + 2, ch)
                ));
                d2 = transform_input_row(float4(
                    read_image_wino_f32(data, op, img, py + 1, px - 1, ch),
                    read_image_wino_f32(data, op, img, py + 1, px, ch),
                    read_image_wino_f32(data, op, img, py + 1, px + 1, ch),
                    read_image_wino_f32(data, op, img, py + 1, px + 2, ch)
                ));
                d3 = transform_input_row(float4(
                    read_image_wino_f32(data, op, img, py + 2, px - 1, ch),
                    read_image_wino_f32(data, op, img, py + 2, px, ch),
                    read_image_wino_f32(data, op, img, py + 2, px + 1, ch),
                    read_image_wino_f32(data, op, img, py + 2, px + 2, ch)
                ));
            }
            image_tile[t][0][ch] = d0 - d2;
            image_tile[t][1][ch] = d1 + d2;
            image_tile[t][2][ch] = d2 - d1;
            image_tile[t][3][ch] = d1 - d3;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const float4* filters = reinterpret_cast<device const float4*>(packed + (op.weights.x >> 2));
    float4 sum0[4], sum1[4], sum2[4], sum3[4];
    for (int row = 0; row < 4; ++row) {
        int row_base = row * 1024 + ch;
        float4 p0 = float4(0.0f), p1 = float4(0.0f), p2 = float4(0.0f), p3 = float4(0.0f);
        for (int c = 0; c < 32; ++c) {
            float4 w = filters[row_base + c * 32];
            p0 = fma(image_tile[0][row][c], w, p0);
            p1 = fma(image_tile[1][row][c], w, p1);
            p2 = fma(image_tile[2][row][c], w, p2);
            p3 = fma(image_tile[3][row][c], w, p3);
        }
        sum0[row] = p0;
        sum1[row] = p1;
        sum2[row] = p2;
        sum3[row] = p3;
    }

    float4 f0 = sum0[0] + sum0[1] + sum0[2];
    float4 s0 = sum0[1] - sum0[2] - sum0[3];
    float4 f1 = sum1[0] + sum1[1] + sum1[2];
    float4 s1 = sum1[1] - sum1[2] - sum1[3];
    float4 f2 = sum2[0] + sum2[1] + sum2[2];
    float4 s2 = sum2[1] - sum2[2] - sum2[3];
    float4 f3 = sum3[0] + sum3[1] + sum3[2];
    float4 s3 = sum3[1] - sum3[2] - sum3[3];

    float bias = op.weights.y >= 0 ? param_f32(packed, op.weights.y, ch) : 0.0f;
    bool full_strip = img0 < op.batch && tx0 + 3 < tiles_wide && px0 + 7 < op.w && py0 + 1 < op.h;
    if (full_strip) {
        write_out_wino_f32(data, op, img0, py0, px0, ch, f0, s0, bias, fuse_mode);
        write_out_wino_f32(data, op, img0, py0, px0 + 2, ch, f1, s1, bias, fuse_mode);
        write_out_wino_f32(data, op, img0, py0, px0 + 4, ch, f2, s2, bias, fuse_mode);
        write_out_wino_f32(data, op, img0, py0, px0 + 6, ch, f3, s3, bias, fuse_mode);
    } else {
        for (int t = 0; t < TILES; ++t) {
            int tile = tile0 + t;
            int img = tile / tile_count;
            int rem = tile - img * tile_count;
            float4 ff = t == 0 ? f0 : (t == 1 ? f1 : (t == 2 ? f2 : f3));
            float4 ss = t == 0 ? s0 : (t == 1 ? s1 : (t == 2 ? s2 : s3));
            write_out_wino_f32(data, op, img, 2 * (rem / tiles_wide), 2 * (rem % tiles_wide), ch, ff, ss, bias, fuse_mode);
        }
    }
}
