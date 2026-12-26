#include "../common/fft_stockham.h"

// FiGSR spectral stages:
// - buffer(0): spatial arena (half for FP16/Mixed, float for FP32)
// - buffer(1): packed weights
// - buffer(2): spectral FP32 buffer (ping-pong inside one buffer via op.offsets / op.output_offset)
// Note: all spectral tensors stay FP32 for numerical stability, matching Vulkan.

static inline float4 load_spec4(device const float* spec, int idx) {
    return float4(spec[idx], spec[idx + 1], spec[idx + 2], spec[idx + 3]);
}

static inline void store_spec4(device float* spec, int idx, float4 v) {
    spec[idx] = v.x;
    spec[idx + 1] = v.y;
    spec[idx + 2] = v.z;
    spec[idx + 3] = v.w;
}

template <typename T>
static void figsr_fft_stockham_impl(
    device T* data,
    device const uint* packed,
    device float* spec,
    constant Push& op,
    uint g,
    uint tid,
    threadgroup float4 s_fft[2][528]
) {
    if (op.kind == 0) { // StockhamDftRows packed: 8 real ch -> 4 complex ch (W <= 264, cols=2)
        int row = int(g);
        if (row >= op.batch * op.h) return;
        int W = op.input_w;
        int bins = op.w;
        int src_row = op.offsets.x + row * W * op.channels.x + op.channel_offset;

        for (int x = int(tid); x < W; x += 128) {
            int p = src_row + x * op.channels.x;
            float4 v0 = load4(data, p);
            float4 v1 = load4(data, p + 4);
            s_fft[0][x * 2 + 0] = float4(v0.x, v0.z, v0.y, v0.w);
            s_fft[0][x * 2 + 1] = float4(v1.x, v1.z, v1.y, v1.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int buf = fft_run_stockham(s_fft, int(tid), W, 2, op.scratch, -1.0f);
        float half_ortho = 0.5f * rsqrt(float(W));
        int dst_row = op.output_offset + row * bins * 16;

        for (int k = int(tid); k < bins; k += 128) {
            int mirror = k == 0 ? 0 : W - k;
            float4 zA = s_fft[buf][k * 2 + 0];
            float4 mA = s_fft[buf][mirror * 2 + 0];
            float4 zB = s_fft[buf][k * 2 + 1];
            float4 mB = s_fft[buf][mirror * 2 + 1];

            float4 re0 = float4(zA.x + mA.x, zA.z + mA.z, zA.y + mA.y, zA.w + mA.w) * half_ortho;
            float4 im0 = float4(zA.z - mA.z, mA.x - zA.x, zA.w - mA.w, mA.y - zA.y) * half_ortho;
            float4 re1 = float4(zB.x + mB.x, zB.z + mB.z, zB.y + mB.y, zB.w + mB.w) * half_ortho;
            float4 im1 = float4(zB.z - mB.z, mB.x - zB.x, zB.w - mB.w, mB.y - zB.y) * half_ortho;

            int d = dst_row + k * 16;
            store_spec4(spec, d, re0);
            store_spec4(spec, d + 4, re1);
            store_spec4(spec, d + 8, im0);
            store_spec4(spec, d + 12, im1);
        }
        return;
    }

    if (op.kind == 1 || op.kind == 2) { // StockhamDftCols (dir=-1) / StockhamIDftCols (dir=+1)
        int H = op.h;
        int bins = op.w;
        int max_cols = op.input_w;
        int pair_groups_x = (bins + max_cols - 1) / max_cols;
        int per_image = pair_groups_x * 4;
        int n = int(g) / per_image;
        if (n >= op.batch) return;
        int rem = int(g) % per_image;
        int cp = rem & 3;
        int x_base = (rem >> 2) * max_cols;
        int cols = min(max_cols, bins - x_base);
        float dir = (op.kind == 1) ? -1.0f : 1.0f;

        int img_elems = H * bins * 16;
        int src_n = op.offsets.x + n * img_elems + x_base * 16 + 2 * cp;
        int dst_n = op.output_offset + n * img_elems + x_base * 16 + 2 * cp;

        for (int idx = int(tid); idx < H * cols; idx += 128) {
            int z = idx / cols;
            int c = idx % cols;
            int b = src_n + z * bins * 16 + c * 16;
            s_fft[0][idx] = float4(spec[b], spec[b + 1], spec[b + 8], spec[b + 9]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int buf = fft_run_stockham(s_fft, int(tid), H, cols, op.scratch, dir);
        float ortho = rsqrt(float(H));
        for (int idx = int(tid); idx < H * cols; idx += 128) {
            int y = idx / cols;
            int c = idx % cols;
            float4 v = s_fft[buf][idx] * ortho;
            int d = dst_n + y * bins * 16 + c * 16;
            spec[d] = v.x;
            spec[d + 1] = v.y;
            spec[d + 8] = v.z;
            spec[d + 9] = v.w;
        }
        return;
    }

    // StockhamIDftRowsInverseNorm packed: 4 complex slots (W <= 264, cols=2) -> inv_norm [N, H, W, 8]
    int row = int(g);
    if (row >= op.batch * op.h) return;
    int W = op.w;
    int bins = op.input_w;
    int src_row = op.offsets.x + row * bins * 16;
    float ortho = rsqrt(float(W));

    for (int k = int(tid); k < W; k += 128) {
        int mirror = k < bins ? k : W - k;
        float imag_sign = (k == 0 || k == bins - 1) ? 0.0f : (k < bins ? 1.0f : -1.0f);
        int b = src_row + mirror * 16;
        float4 r0 = load_spec4(spec, b);
        float4 r1 = load_spec4(spec, b + 4);
        float4 i0 = load_spec4(spec, b + 8) * imag_sign;
        float4 i1 = load_spec4(spec, b + 12) * imag_sign;
        s_fft[0][k * 2 + 0] = float4(r0.x - i0.y, r0.z - i0.w, i0.x + r0.y, i0.z + r0.w);
        s_fft[0][k * 2 + 1] = float4(r1.x - i1.y, r1.z - i1.w, i1.x + r1.y, i1.z + r1.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = fft_run_stockham(s_fft, int(tid), W, 2, op.scratch, 1.0f);
    int dst_row = op.output_offset + row * W * 8;
    for (int x = int(tid); x < W; x += 128) {
        float4 z0 = s_fft[buf][x * 2 + 0] * ortho;
        float4 z1 = s_fft[buf][x * 2 + 1] * ortho;
        float4 v0 = float4(z0.x, z0.z, z0.y, z0.w);
        float4 v1 = float4(z1.x, z1.z, z1.y, z1.w);
        float sum = dot(v0, v0) + dot(v1, v1);
        float den = sqrt(sum) * param_f32(packed, op.weights.x, 17) + param_f32(packed, op.weights.x, 16);
        v0 = fma(v0 / den, param4<true>(packed, op.weights.x, 0), param4<true>(packed, op.weights.x, 8));
        v1 = fma(v1 / den, param4<true>(packed, op.weights.x, 4), param4<true>(packed, op.weights.x, 12));
        int dst = dst_row + x * 8;
        store4(data, dst, v0, op.mixed);
        store4(data, dst + 4, v1, op.mixed);
    }
}

kernel void figsr_fft_stockham_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device float* spec [[buffer(2)]],
    device float* unused [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)unused;
    threadgroup float4 s_fft[2][528];
    figsr_fft_stockham_impl<float>(data, packed, spec, op, tg.x, tid, s_fft);
}

kernel void figsr_fft_stockham_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device float* spec [[buffer(2)]],
    device float* unused [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)unused;
    threadgroup float4 s_fft[2][528];
    figsr_fft_stockham_impl<half>(data, packed, spec, op, tg.x, tid, s_fft);
}

kernel void figsr_spectral_norm(
    device const uint* unused0 [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device float* spec [[buffer(2)]],
    device const uint* unused3 [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)unused0; (void)unused3;
    threadgroup float s_sum[64];
    int pixels = op.batch * op.h * op.w;
    int q = int(lane) & 3;
    int row = int(lane) >> 2;
    int p = int(tg.x) * 16 + row;
    bool valid = p < pixels;
    int off = p * 16 + q * 4;
    float4 v = valid ? load_spec4(spec, op.offsets.x + off) : float4(0.0f);

    s_sum[lane] = valid ? dot(v, v) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid) {
        int base = row * 4;
        float sum = s_sum[base] + s_sum[base + 1] + s_sum[base + 2] + s_sum[base + 3];
        float den = sqrt(sum) * param_f32(packed, op.weights.x, 33) + param_f32(packed, op.weights.x, 32);
        float4 res = fma(v / den, param4<true>(packed, op.weights.x, q * 4), param4<true>(packed, op.weights.x, 16 + q * 4));
        store_spec4(spec, op.output_offset + off, res);
    }
}

static inline float gelu_scalar(float u) {
    float z = abs(u) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float erf_v = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) *
                             t * exp(-z * z);
    return u * 0.5f * (1.0f + (u >= 0.0f ? erf_v : -erf_v));
}

template <bool FloatWeights>
static void figsr_spectral_fpe_impl(
    device const uint* packed,
    device float* spec,
    constant Push& op,
    uint g,
    uint2 lid,
    threadgroup float4 s_tile[180][4],
    threadgroup float4 s_w[100]
) {
    int lx = int(lid.x);
    int ly = int(lid.y);
    int tid = ly * 16 + lx;

    int H = op.h;
    int bins = op.w;
    int chunks_x = (bins + 15) / 16;
    int chunks_y = (H + 7) / 8;
    int per_image = chunks_x * chunks_y;
    int n = int(g) / per_image;
    if (n >= op.batch) return;
    int rem = int(g) % per_image;
    int y_base = (rem / chunks_x) * 8;
    int x_base = (rem % chunks_x) * 16;
    int x = x_base + lx;
    int y = y_base + ly;
    bool valid = (x < bins) && (y < H);

    int img_elems = H * bins * 16;
    int src_n = op.offsets.x + n * img_elems;
    int dst_n = op.output_offset + n * img_elems;

    for (int idx = tid; idx < 180; idx += 128) {
        int ty = idx / 18;
        int tx = idx % 18;
        int gy = y_base + ty - 1;
        int gx = x_base + tx - 1;
        if (gy >= 0 && gy < H && gx >= 0 && gx < bins) {
            int b = src_n + (gy * bins + gx) * 16;
            s_tile[idx][0] = load_spec4(spec, b);
            s_tile[idx][1] = load_spec4(spec, b + 4);
            s_tile[idx][2] = load_spec4(spec, b + 8);
            s_tile[idx][3] = load_spec4(spec, b + 12);
        } else {
            s_tile[idx][0] = float4(0.0f);
            s_tile[idx][1] = float4(0.0f);
            s_tile[idx][2] = float4(0.0f);
            s_tile[idx][3] = float4(0.0f);
        }
    }
    if (tid < 100) {
        s_w[tid] = tid < 36
            ? param4<FloatWeights>(packed, op.weights.x, tid * 4)
            : param4<FloatWeights>(packed, op.weights.z, (tid - 36) * 4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!valid) return;
    int center = (ly + 1) * 18 + (lx + 1);
    float4 a0 = s_tile[center][0] + param4<true>(packed, op.weights.y, 0);
    float4 a1 = s_tile[center][1] + param4<true>(packed, op.weights.y, 4);
    float4 a2 = s_tile[center][2] + param4<true>(packed, op.weights.y, 8);
    float4 a3 = s_tile[center][3] + param4<true>(packed, op.weights.y, 12);
    for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
            int t = (ly + ky) * 18 + (lx + kx);
            int w_base = (ky * 3 + kx) * 4;
            a0 = fma(s_tile[t][0], s_w[w_base + 0], a0);
            a1 = fma(s_tile[t][1], s_w[w_base + 1], a1);
            a2 = fma(s_tile[t][2], s_w[w_base + 2], a2);
            a3 = fma(s_tile[t][3], s_w[w_base + 3], a3);
        }
    }

    float out_re[8];
    float out_im[8];
    for (int c = 0; c < 8; ++c) {
        int w_r = 36 + (2 * c) * 4;
        int w_i = 36 + (2 * c + 1) * 4;
        float r = param_f32(packed, op.weights.w, 2 * c) + dot(a0, s_w[w_r]) + dot(a1, s_w[w_r + 1]) +
                  dot(a2, s_w[w_r + 2]) + dot(a3, s_w[w_r + 3]);
        float im = param_f32(packed, op.weights.w, 2 * c + 1) + dot(a0, s_w[w_i]) + dot(a1, s_w[w_i + 1]) +
                   dot(a2, s_w[w_i + 2]) + dot(a3, s_w[w_i + 3]);
        out_re[c] = gelu_scalar(r);
        out_im[c] = gelu_scalar(im);
    }

    int dst = dst_n + (y * bins + x) * 16;
    store_spec4(spec, dst, float4(out_re[0], out_re[1], out_re[2], out_re[3]));
    store_spec4(spec, dst + 4, float4(out_re[4], out_re[5], out_re[6], out_re[7]));
    store_spec4(spec, dst + 8, float4(out_im[0], out_im[1], out_im[2], out_im[3]));
    store_spec4(spec, dst + 12, float4(out_im[4], out_im[5], out_im[6], out_im[7]));
}

kernel void figsr_spectral_fpe_f32(
    device const uint* unused0 [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device float* spec [[buffer(2)]],
    device const uint* unused3 [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    (void)unused0; (void)unused3;
    threadgroup float4 s_tile[180][4];
    threadgroup float4 s_w[100];
    figsr_spectral_fpe_impl<true>(packed, spec, op, tg.x, lid.xy, s_tile, s_w);
}

kernel void figsr_spectral_fpe_f16(
    device const uint* unused0 [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device float* spec [[buffer(2)]],
    device const uint* unused3 [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    (void)unused0; (void)unused3;
    threadgroup float4 s_tile[180][4];
    threadgroup float4 s_w[100];
    figsr_spectral_fpe_impl<false>(packed, spec, op, tg.x, lid.xy, s_tile, s_w);
}
