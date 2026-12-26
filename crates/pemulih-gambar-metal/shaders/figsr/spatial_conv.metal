#include "../common/math.h"

// FiGSR large-kernel spatial convolutions on 8-channel slices:
// - kind 0: square 13x13 on 16x16 tile (halo 28x28 = 784, 2 pixels/thread)
// - kind 1: row 1x17 on 32x4 tile (halo 48x4 = 192)
// - kind 2: column 17x1 on 16x8 tile (halo 16x24 = 384)
// Always accumulates in FP32 (same throughput as FP16 on M4, cleaner accuracy).

static inline void accum_outer_f32(
    threadgroup const float4 s_in[784][2],
    threadgroup const float4 s_w[272],
    int idx,
    int w_base,
    thread float4& acc0,
    thread float4& acc1
) {
    float4 p0 = s_in[idx][0];
    float4 p1 = s_in[idx][1];
    #pragma clang loop unroll(full)
    for (int ic = 0; ic < 4; ++ic) {
        float4 s = float4(p0[ic]);
        acc0 = fma(s, s_w[w_base + ic * 2], acc0);
        acc1 = fma(s, s_w[w_base + ic * 2 + 1], acc1);
    }
    #pragma clang loop unroll(full)
    for (int ic = 0; ic < 4; ++ic) {
        float4 s = float4(p1[ic]);
        acc0 = fma(s, s_w[w_base + 8 + ic * 2], acc0);
        acc1 = fma(s, s_w[w_base + 8 + ic * 2 + 1], acc1);
    }
}

static inline void accum_outer_h16(
    threadgroup const half4 s_in[784][2],
    threadgroup const half4 s_w[272],
    int idx,
    int w_base,
    thread float4& acc0,
    thread float4& acc1
) {
    float4 p0 = float4(s_in[idx][0]);
    float4 p1 = float4(s_in[idx][1]);
    #pragma clang loop unroll(full)
    for (int ic = 0; ic < 4; ++ic) {
        float4 s = float4(p0[ic]);
        acc0 = fma(s, float4(s_w[w_base + ic * 2]), acc0);
        acc1 = fma(s, float4(s_w[w_base + ic * 2 + 1]), acc1);
    }
    #pragma clang loop unroll(full)
    for (int ic = 0; ic < 4; ++ic) {
        float4 s = float4(p1[ic]);
        acc0 = fma(s, float4(s_w[w_base + 8 + ic * 2]), acc0);
        acc1 = fma(s, float4(s_w[w_base + 8 + ic * 2 + 1]), acc1);
    }
}

template <typename T, bool FloatWeights>
static void figsr_spatial_conv_impl(
    device T* data,
    device const uint* packed,
    constant Push& op,
    uint g,
    uint2 lid,
    threadgroup vec<T, 4> s_in[784][2],
    threadgroup vec<T, 4> s_w[272]
) {
    int lx = int(lid.x);
    int ly = int(lid.y);
    int tid = ly * 16 + lx;

    int H = op.h;
    int W = op.w;
    int cin_total = op.channels.x;
    int ch_off = op.channel_offset;

    if (op.kind == 0) { // Square 13x13 on 16x16 tile
        int chunks_x = (W + 15) / 16;
        int chunks_y = (H + 15) / 16;
        int per_image = chunks_x * chunks_y;
        int n = int(g) / per_image;
        if (n >= op.batch) return;
        int rem = int(g) % per_image;
        int y_base = (rem / chunks_x) * 16;
        int x_base = (rem % chunks_x) * 16;
        int src_n = op.offsets.x + n * H * W * cin_total + ch_off;

        for (int idx = tid; idx < 784; idx += 128) {
            int ty = idx / 28;
            int tx = idx % 28;
            int gy = y_base + ty - 6;
            int gx = x_base + tx - 6;
            if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
                int p = src_n + (gy * W + gx) * cin_total;
                s_in[idx][0] = vec<T, 4>(load4(data, p));
                s_in[idx][1] = vec<T, 4>(load4(data, p + 4));
            } else {
                s_in[idx][0] = vec<T, 4>(0);
                s_in[idx][1] = vec<T, 4>(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 acc0A = param4<true>(packed, op.weights.y, 0);
        float4 acc1A = param4<true>(packed, op.weights.y, 4);
        float4 acc0B = acc0A, acc1B = acc1A;
        int x = x_base + lx;
        int yA = y_base + ly;
        int yB = y_base + ly + 8;
        bool validA = (x < W) && (yA < H);
        bool validB = (x < W) && (yB < H);

        for (int ky = 0; ky < 13; ++ky) {
            int row_w = ky * 208;
            for (int wi = tid; wi < 208; wi += 128) {
                s_w[wi] = vec<T, 4>(param4<FloatWeights>(packed, op.weights.x, (row_w + wi) * 4));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int row_in_a = (ly + ky) * 28 + lx;
            int row_in_b = (ly + 8 + ky) * 28 + lx;
            if (validA) {
                for (int kx = 0; kx < 13; ++kx) {
                    if constexpr (is_same_v<T, float>) accum_outer_f32(s_in, s_w, row_in_a + kx, kx * 16, acc0A, acc1A);
                    else accum_outer_h16(s_in, s_w, row_in_a + kx, kx * 16, acc0A, acc1A);
                }
            }
            if (validB) {
                for (int kx = 0; kx < 13; ++kx) {
                    if constexpr (is_same_v<T, float>) accum_outer_f32(s_in, s_w, row_in_b + kx, kx * 16, acc0B, acc1B);
                    else accum_outer_h16(s_in, s_w, row_in_b + kx, kx * 16, acc0B, acc1B);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (validA) {
            int dst_a = op.output_offset + ((n * H + yA) * W + x) * 8;
            store4(data, dst_a, acc0A, op.mixed);
            store4(data, dst_a + 4, acc1A, op.mixed);
        }
        if (validB) {
            int dst_b = op.output_offset + ((n * H + yB) * W + x) * 8;
            store4(data, dst_b, acc0B, op.mixed);
            store4(data, dst_b + 4, acc1B, op.mixed);
        }
        return;
    }

    if (op.kind == 1) { // Row 1x17 on 32x4 tile
        int chunks_x = (W + 31) / 32;
        int chunks_y = (H + 3) / 4;
        int per_image = chunks_x * chunks_y;
        int n = int(g) / per_image;
        if (n >= op.batch) return;
        int rem = int(g) % per_image;
        int y_base = (rem / chunks_x) * 4;
        int x_base = (rem % chunks_x) * 32;
        int tx = tid & 31;
        int ty = tid >> 5;
        int src_n = op.offsets.x + n * H * W * cin_total + ch_off;

        for (int idx = tid; idx < 192; idx += 128) {
            int in_y = y_base + (idx / 48);
            int in_x = x_base + (idx % 48) - 8;
            if (in_y >= 0 && in_y < H && in_x >= 0 && in_x < W) {
                int p = src_n + (in_y * W + in_x) * cin_total;
                s_in[idx][0] = vec<T, 4>(load4(data, p));
                s_in[idx][1] = vec<T, 4>(load4(data, p + 4));
            } else {
                s_in[idx][0] = vec<T, 4>(0);
                s_in[idx][1] = vec<T, 4>(0);
            }
        }
        for (int wi = tid; wi < 272; wi += 128) {
            s_w[wi] = vec<T, 4>(param4<FloatWeights>(packed, op.weights.x, wi * 4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int x = x_base + tx;
        int y = y_base + ty;
        if (x >= W || y >= H) return;

        float4 acc0 = param4<true>(packed, op.weights.y, 0);
        float4 acc1 = param4<true>(packed, op.weights.y, 4);
        int row_in = ty * 48 + tx;
        for (int kx = 0; kx < 17; ++kx) {
            if constexpr (is_same_v<T, float>) accum_outer_f32(s_in, s_w, row_in + kx, kx * 16, acc0, acc1);
            else accum_outer_h16(s_in, s_w, row_in + kx, kx * 16, acc0, acc1);
        }
        int dst = op.output_offset + ((n * H + y) * W + x) * 8;
        store4(data, dst, acc0, op.mixed);
        store4(data, dst + 4, acc1, op.mixed);
        return;
    }

    // Column 17x1 on 16x8 tile
    int chunks_x = (W + 15) / 16;
    int chunks_y = (H + 7) / 8;
    int per_image = chunks_x * chunks_y;
    int n = int(g) / per_image;
    if (n >= op.batch) return;
    int rem = int(g) % per_image;
    int y_base = (rem / chunks_x) * 8;
    int x_base = (rem % chunks_x) * 16;
    int src_n = op.offsets.x + n * H * W * cin_total + ch_off;

    for (int idx = tid; idx < 384; idx += 128) {
        int in_y = y_base + (idx / 16) - 8;
        int in_x = x_base + (idx % 16);
        if (in_y >= 0 && in_y < H && in_x >= 0 && in_x < W) {
            int p = src_n + (in_y * W + in_x) * cin_total;
            s_in[idx][0] = vec<T, 4>(load4(data, p));
            s_in[idx][1] = vec<T, 4>(load4(data, p + 4));
        } else {
            s_in[idx][0] = vec<T, 4>(0);
            s_in[idx][1] = vec<T, 4>(0);
        }
    }
    for (int wi = tid; wi < 272; wi += 128) {
        s_w[wi] = vec<T, 4>(param4<FloatWeights>(packed, op.weights.x, wi * 4));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int x = x_base + lx;
    int y = y_base + ly;
    if (x >= W || y >= H) return;

    float4 acc0 = param4<true>(packed, op.weights.y, 0);
    float4 acc1 = param4<true>(packed, op.weights.y, 4);
    for (int ky = 0; ky < 17; ++ky) {
        if constexpr (is_same_v<T, float>) accum_outer_f32(s_in, s_w, (ly + ky) * 16 + lx, ky * 16, acc0, acc1);
        else accum_outer_h16(s_in, s_w, (ly + ky) * 16 + lx, ky * 16, acc0, acc1);
    }
    int dst = op.output_offset + ((n * H + y) * W + x) * 8;
    store4(data, dst, acc0, op.mixed);
    store4(data, dst + 4, acc1, op.mixed);
}

kernel void figsr_spatial_conv_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float4 s_in[784][2];
    threadgroup float4 s_w[272];
    figsr_spatial_conv_impl<float, true>(data, packed, op, tg.x, lid.xy, s_in, s_w);
}

kernel void figsr_spatial_conv_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half4 s_in[784][2];
    threadgroup half4 s_w[272];
    figsr_spatial_conv_impl<half, false>(data, packed, op, tg.x, lid.xy, s_in, s_w);
}
