#include "../common/math.h"

// FiGSR large-kernel spatial convolutions on 8-channel slices:
// - kind 0: square 13x13 on 16x16 tile (halo 28x28 = 784)
//     FP16: simdgroup_half8x8 -> simdgroup_float8x8 (8 SGs, 256 th, 14.6 KB < 16 KB, 1 barrier).
//           Weights stay in device memory (uniform L1 broadcast), zero s_w, 4x reuse per SG.
//     FP32: 128 th, horizontal 2-px sliding window (reuses weights 2x and TG loads ~2x),
//           weights read directly from device memory (uniform L1 broadcast, zero ky barriers).
// - kind 1: row 1x17 on 32x4 tile (halo 48x4 = 192), uniform device weights.
// - kind 2: column 17x1 on 16x8 tile (halo 16x24 = 384), uniform device weights.

static inline void accum_dev_f32(
    threadgroup const float4 s_in[784][2],
    device const float4* w_dev,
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
        acc0 = fma(s, w_dev[w_base + ic * 2], acc0);
        acc1 = fma(s, w_dev[w_base + ic * 2 + 1], acc1);
    }
    #pragma clang loop unroll(full)
    for (int ic = 0; ic < 4; ++ic) {
        float4 s = float4(p1[ic]);
        acc0 = fma(s, w_dev[w_base + 8 + ic * 2], acc0);
        acc1 = fma(s, w_dev[w_base + 8 + ic * 2 + 1], acc1);
    }
}

static inline void accum_dev_h16(
    threadgroup const half4 s_in[784][2],
    device const half4* w_dev,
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
        acc0 = fma(s, float4(w_dev[w_base + ic * 2]), acc0);
        acc1 = fma(s, float4(w_dev[w_base + ic * 2 + 1]), acc1);
    }
    #pragma clang loop unroll(full)
    for (int ic = 0; ic < 4; ++ic) {
        float4 s = float4(p1[ic]);
        acc0 = fma(s, float4(w_dev[w_base + 8 + ic * 2]), acc0);
        acc1 = fma(s, float4(w_dev[w_base + 8 + ic * 2 + 1]), acc1);
    }
}

// Fast simdgroup 13x13 kernel for FP16/Mixed with FP32 accumulation.
// s_in is [28][28][8] half so 8 horizontal pixels form a contiguous 8x8 matrix (stride=8).
// w_dev is already [ky=13, kx=13, ic=8, oc=8] half (stride=8).
kernel void figsr_spatial_sq13_sg_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup half s_in[784 * 8];
    threadgroup float sg_stage[8 * 64];

    int H = op.h;
    int W = op.w;
    int chunks_x = (W + 15) / 16;
    int chunks_y = (H + 15) / 16;
    int per_image = chunks_x * chunks_y;
    int n = int(tg.x) / per_image;
    if (n >= op.batch) return;
    int rem = int(tg.x) % per_image;
    int y_base = (rem / chunks_x) * 16;
    int x_base = (rem % chunks_x) * 16;
    int cin_total = op.channels.x;
    int src_n = op.offsets.x + n * H * W * cin_total + op.channel_offset;

    for (int idx = int(tid); idx < 784; idx += 256) {
        int ty = idx / 28;
        int tx = idx % 28;
        int gy = y_base + ty - 6;
        int gx = x_base + tx - 6;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(s_in + idx * 8);
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            device const half4* src = reinterpret_cast<device const half4*>(data + src_n + (gy * W + gx) * cin_total);
            dst[0] = src[0];
            dst[1] = src[1];
        } else {
            dst[0] = half4(0.0h);
            dst[1] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half* w_dev = reinterpret_cast<device const half*>(packed + (op.weights.x >> 2));
    int ly_base = int(sg_id) * 2; // 2 rows x 16 px = 4 x 8x8 tiles per SG

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int ky = 0; ky < 13; ++ky) {
        int r0 = (ly_base + ky) * 28;
        int r1 = r0 + 28;
        device const half* w_row = w_dev + ky * 13 * 64;
        for (int kx = 0; kx < 13; ++kx) {
            simdgroup_half8x8 b, a00, a01, a10, a11;
            simdgroup_load(b, w_row + kx * 64, 8, ulong2(0, 0), false);
            simdgroup_load(a00, s_in + (r0 + kx) * 8, 8, ulong2(0, 0), false);
            simdgroup_load(a01, s_in + (r0 + kx + 8) * 8, 8, ulong2(0, 0), false);
            simdgroup_load(a10, s_in + (r1 + kx) * 8, 8, ulong2(0, 0), false);
            simdgroup_load(a11, s_in + (r1 + kx + 8) * 8, 8, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(acc00, a00, b, acc00);
            simdgroup_multiply_accumulate(acc01, a01, b, acc01);
            simdgroup_multiply_accumulate(acc10, a10, b, acc10);
            simdgroup_multiply_accumulate(acc11, a11, b, acc11);
        }
    }

    threadgroup float* stage = sg_stage + sg_id * 64;
    int lr = int(lane) / 4; // 0..7 (pixel offset inside 8-px chunk)
    int lc = int(lane % 4) * 2; // 0, 2, 4, 6 (channel pair)
    int st_idx = lr * 8 + lc;
    float b0 = param_f32(packed, op.weights.y, lc);
    float b1 = param_f32(packed, op.weights.y, lc + 1);
    int out_n = op.output_offset + n * H * W * 8;

    simdgroup_float8x8 tiles[4] = {acc00, acc01, acc10, acc11};
    for (int t = 0; t < 4; ++t) {
        simdgroup_store(tiles[t], stage, 8, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        int py = y_base + ly_base + (t >> 1);
        int px = x_base + (t & 1) * 8 + lr;
        if (py < H && px < W) {
            float v0 = stage[st_idx] + b0;
            float v1 = stage[st_idx + 1] + b1;
            int dst = out_n + (py * W + px) * 8 + lc;
            *reinterpret_cast<device half2*>(data + dst) = half2(half(v0), half(v1));
        }
        if (t < 3) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <typename T, bool FloatWeights>
static void figsr_spatial_conv_impl(
    device T* data,
    device const uint* packed,
    constant Push& op,
    uint g,
    uint2 lid,
    threadgroup vec<T, 4> s_in[784][2]
) {
    int lx = int(lid.x);
    int ly = int(lid.y);
    int tid = ly * 16 + lx;

    int H = op.h;
    int W = op.w;
    int cin_total = op.channels.x;
    int ch_off = op.channel_offset;
    device const vec<T, 4>* w_dev =
        reinterpret_cast<device const vec<T, 4>*>(packed + (op.weights.x >> 2));

    if (op.kind == 0) { // Square 13x13 on 16x16 tile (horizontal 2-px sliding window, zero ky barriers)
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
        // 128 threads = 16 rows (tid / 8) x 8 horizontal pixel pairs (tid % 8).
        int ry = tid >> 3;
        int rx = (tid & 7) * 2;
        int y = y_base + ry;
        int xA = x_base + rx;
        int xB = xA + 1;
        bool validA = (y < H) && (xA < W);
        bool validB = (y < H) && (xB < W);

        for (int ky = 0; ky < 13; ++ky) {
            int row_w = ky * 208;
            int row_in = (ry + ky) * 28 + rx;
            for (int kx = 0; kx < 13; ++kx) {
                int wb = row_w + kx * 16;
                if constexpr (is_same_v<T, float>) {
                    accum_dev_f32(s_in, w_dev, row_in + kx, wb, acc0A, acc1A);
                    accum_dev_f32(s_in, w_dev, row_in + kx + 1, wb, acc0B, acc1B);
                } else {
                    accum_dev_h16(s_in, w_dev, row_in + kx, wb, acc0A, acc1A);
                    accum_dev_h16(s_in, w_dev, row_in + kx + 1, wb, acc0B, acc1B);
                }
            }
        }

        if (validA) {
            int dst_a = op.output_offset + ((n * H + y) * W + xA) * 8;
            store4(data, dst_a, acc0A, op.mixed);
            store4(data, dst_a + 4, acc1A, op.mixed);
        }
        if (validB) {
            int dst_b = op.output_offset + ((n * H + y) * W + xB) * 8;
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
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int x = x_base + tx;
        int y = y_base + ty;
        if (x >= W || y >= H) return;

        float4 acc0 = param4<true>(packed, op.weights.y, 0);
        float4 acc1 = param4<true>(packed, op.weights.y, 4);
        int row_in = ty * 48 + tx;
        for (int kx = 0; kx < 17; ++kx) {
            if constexpr (is_same_v<T, float>) accum_dev_f32(s_in, w_dev, row_in + kx, kx * 16, acc0, acc1);
            else accum_dev_h16(s_in, w_dev, row_in + kx, kx * 16, acc0, acc1);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int x = x_base + lx;
    int y = y_base + ly;
    if (x >= W || y >= H) return;

    float4 acc0 = param4<true>(packed, op.weights.y, 0);
    float4 acc1 = param4<true>(packed, op.weights.y, 4);
    for (int ky = 0; ky < 17; ++ky) {
        if constexpr (is_same_v<T, float>) accum_dev_f32(s_in, w_dev, (ly + ky) * 16 + lx, ky * 16, acc0, acc1);
        else accum_dev_h16(s_in, w_dev, (ly + ky) * 16 + lx, ky * 16, acc0, acc1);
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
    figsr_spatial_conv_impl<float, true>(data, packed, op, tg.x, lid.xy, s_in);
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
    figsr_spatial_conv_impl<half, false>(data, packed, op, tg.x, lid.xy, s_in);
}
