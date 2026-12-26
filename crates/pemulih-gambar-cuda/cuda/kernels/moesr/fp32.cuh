// Strict FP32 MoESR kernels: NHWC FP32 activations, FP32 weights, no half rounding.
// Convolutions run on cuDNN (CUDNN_DATA_FLOAT with strict numerical-note filtering, no TF32).
// Included by moesr/kernels.cu (compiled without --use_fast_math).

__device__ __forceinline__ float mish_f32(float x) {
    return x * tanhf(x > 20.f ? x : log1pf(expf(x)));
}

extern "C" __global__ void fill_noise_fp32(float* out, int total) {
    const int index = thread_index();
    if (index < total) out[index] = hash_noise_float(index);
}

// Packs NCHW RGB into unpadded NHWC RGB (3 channels/pixel) with alignment-2 reflection pad.
extern "C" __global__ void pack_rgb_fp32(
    float* out, const float* in, int h, int w, int ph, int pw, int total
) {
    const int index = thread_index();
    if (index >= total) return;
    const int pixel = index / 3, c = index % 3, n = pixel / (ph * pw);
    int y = pixel / pw % ph, x = pixel % pw;
    if (y >= h) y = h - 2;
    if (x >= w) x = w - 2;
    out[index] = in[((size_t(n) * 3 + c) * h + y) * w + x];
}

// First conv bias + copy to initial & state + LayerNorm over 64 channels (one warp per pixel).
extern "C" __global__ void input_bias_norm_fp32(
    float* state, float* initial, float* normalized, const float* projected,
    const float* bias, const float* weight, const float* norm_bias, int pixels
) {
    const int index = thread_index(), pixel = index / 32, c = 2 * (index % 32);
    if (pixel >= pixels) return;
    const size_t at = size_t(pixel) * features + c;
    const float x0 = projected[at] + bias[c];
    const float x1 = projected[at + 1] + bias[c + 1];
    initial[at] = state[at] = x0;
    initial[at + 1] = state[at + 1] = x1;
    const float mean = warp_sum(x0 + x1) / float(features);
    const float lo = x0 - mean, hi = x1 - mean;
    const float inverse = 1.f / sqrtf(warp_sum(fmaf(lo, lo, hi * hi)) / float(features) + 1e-6f);
    normalized[at] = fmaf(lo * inverse, weight[c], norm_bias[c]);
    normalized[at + 1] = fmaf(hi * inverse, weight[c + 1], norm_bias[c + 1]);
}

// Natural checkpoint layout: `in` is NHWC [pixels, 2 * hidden] =
// [gate (hidden) | identity (hidden - 24) | square (8) | row (8) | column (8)].
// `bias` is expand's bias (2 * hidden). Writes NHWC [pixels, hidden].
extern "C" __global__ void mish_gate_fp32(
    float* out, const float* in, const float* bias,
    const float* square, const float* square_bias,
    const float* row, const float* row_bias,
    const float* column, const float* column_bias,
    int hidden, int h, int w, int pixels
) {
    const int index = thread_index();
    const int total = pixels * hidden;
    if (index >= total) return;
    const int c = index % hidden, pixel = index / hidden;
    const int stride = 2 * hidden;
    const size_t base = size_t(pixel) * stride;
    const float gate = in[base + c] + bias[c];
    const int convolved = c - (hidden - 3 * branch_channels);
    float value;
    if (convolved < 0) {
        value = in[base + hidden + c] + bias[hidden + c];
    } else {
        const int type = convolved / branch_channels;
        const int k = convolved % branch_channels;
        const int x = pixel % w, y = pixel / w % h;
        const int radius_x = type == 0 ? 1 : type == 1 ? 5 : 0;
        const int radius_y = type == 0 ? 1 : type == 2 ? 5 : 0;
        const int width = 2 * radius_x + 1, taps = width * (2 * radius_y + 1);
        const float* filter = (type == 0 ? square : type == 1 ? row : column) + k * taps;
        const float* offset = (type == 0 ? square_bias : type == 1 ? row_bias : column_bias) + k;
        const float in_bias = bias[hidden + c];
        const float* ch_ptr = in + base + hidden + c;
        float accum = 0.f;
        for (int ky = -radius_y; ky <= radius_y; ++ky) {
            if (unsigned(y + ky) >= unsigned(h)) continue;
            for (int kx = -radius_x; kx <= radius_x; ++kx) {
                if (unsigned(x + kx) >= unsigned(w)) continue;
                const int tap = (ky + radius_y) * width + kx + radius_x;
                accum = fmaf(filter[tap], ch_ptr[size_t(ky * w + kx) * stride] + in_bias, accum);
            }
        }
        value = accum + offset[0];
    }
    out[index] = mish_f32(gate) * value;
}

extern "C" __global__ void residual_fp32(
    float* state, const float* projected, const float* bias, const float* gamma, int total
) {
    const int index = thread_index();
    if (index >= total) return;
    const int c = index % features;
    state[index] = fmaf(mish_f32(projected[index] + bias[c]), gamma[c], state[index]);
}

extern "C" __global__ void residual_norm_fp32(
    float* state, float* normalized, const float* projected,
    const float* bias, const float* gamma, const float* weight,
    const float* norm_bias, int pixels
) {
    const int index = thread_index(), pixel = index / 32, c = 2 * (index % 32);
    if (pixel >= pixels) return;
    const size_t at = size_t(pixel) * features + c;
    const float x0 = fmaf(mish_f32(projected[at] + bias[c]), gamma[c], state[at]);
    const float x1 = fmaf(mish_f32(projected[at + 1] + bias[c + 1]), gamma[c + 1], state[at + 1]);
    state[at] = x0;
    state[at + 1] = x1;
    const float mean = warp_sum(x0 + x1) / float(features);
    const float lo = x0 - mean, hi = x1 - mean;
    const float inverse = 1.f / sqrtf(warp_sum(fmaf(lo, lo, hi * hi)) / float(features) + 1e-6f);
    normalized[at] = fmaf(lo * inverse, weight[c], norm_bias[c]);
    normalized[at + 1] = fmaf(hi * inverse, weight[c + 1], norm_bias[c + 1]);
}

extern "C" __global__ void reduce_norm_fp32(
    float* out, float* normalized, const float* in, const float* bias,
    const float* weight, const float* norm_bias, int h, int w, int pixels
) {
    const int index = thread_index(), pixel = index / 32, c = 2 * (index % 32);
    if (pixel >= pixels) return;
    const int n = pixel / (h * w), x0 = 2 * (pixel % w), y = 2 * (pixel / w % h) + (c / 2) % 2;
    const int channel = c / 4;
    const size_t source0 = ((size_t(n) * (2 * h) + y) * (2 * w) + x0) * (features / 4) + channel;
    const size_t source1 = source0 + (features / 4);
    const float u0 = leaky(in[source0] + bias[channel]);
    const float u1 = leaky(in[source1] + bias[channel]);
    const size_t at = size_t(pixel) * features + c;
    out[at] = u0;
    out[at + 1] = u1;
    const float mean = warp_sum(u0 + u1) / float(features);
    const float lo = u0 - mean, hi = u1 - mean;
    const float inverse = 1.f / sqrtf(warp_sum(fmaf(lo, lo, hi * hi)) / float(features) + 1e-6f);
    normalized[at] = fmaf(lo * inverse, weight[c], norm_bias[c]);
    normalized[at + 1] = fmaf(hi * inverse, weight[c + 1], norm_bias[c + 1]);
}

extern "C" __global__ void expand_residual_norm_fp32(
    float* state, float* normalized, const float* in, const float* bias,
    const float* weight, const float* norm_bias, int h, int w, int pixels
) {
    const int index = thread_index(), pixel = index / 32, c = 2 * (index % 32);
    if (pixel >= pixels) return;
    const int n = pixel / (h * w), x = pixel % w, y = pixel / w % h;
    const int sub = 2 * (y % 2) + (x % 2);
    const size_t base = ((size_t(n) * (h / 2) + y / 2) * (w / 2) + x / 2) * (4 * features);
    const int ch0 = 4 * c + sub, ch1 = 4 * (c + 1) + sub;
    const size_t at = size_t(pixel) * features + c;
    const float u0 = leaky(in[base + ch0] + bias[ch0]) + state[at];
    const float u1 = leaky(in[base + ch1] + bias[ch1]) + state[at + 1];
    state[at] = u0;
    state[at + 1] = u1;
    const float mean = warp_sum(u0 + u1) / float(features);
    const float lo = u0 - mean, hi = u1 - mean;
    const float inverse = 1.f / sqrtf(warp_sum(fmaf(lo, lo, hi * hi)) / float(features) + 1e-6f);
    normalized[at] = fmaf(lo * inverse, weight[c], norm_bias[c]);
    normalized[at + 1] = fmaf(hi * inverse, weight[c + 1], norm_bias[c + 1]);
}

extern "C" __global__ void expand_residual_add_fp32(
    float* state, const float* initial, const float* in,
    const float* bias, int h, int w, int total
) {
    const int index = thread_index();
    if (index >= total) return;
    const int c = index % features, pixel = index / features, n = pixel / (h * w);
    const int x = pixel % w, y = pixel / w % h;
    const int channel = 4 * c + 2 * (y % 2) + x % 2;
    const size_t source = ((size_t(n) * (h / 2) + y / 2) * (w / 2) + x / 2) * (4 * features) + channel;
    state[index] = (leaky(in[source] + bias[channel]) + state[index]) + initial[index];
}

extern "C" __global__ void output_fp32(
    float* out, const float* in, const float* bias, int h, int w, int ph, int pw, int total
) {
    const int index = thread_index();
    if (index >= total) return;
    const int plane = index / (h * w), y = index / w % h, x = index % w;
    const int c = 16 * (plane % 3) + 4 * (y % 4) + x % 4;
    const size_t source = (((size_t(plane) / 3) * ph + y / 4) * pw + x / 4) * 48 + c;
    out[index] = in[source] + bias[c];
}

// ---------------------------------------------------------------------------
// Fused strict-FP32 Winograd F(2x2, 3x3) expansion + Mish gate and projection +
// residual (+ LayerNorm).
//
// F(2x2, 3x3) transform matrices contain only {0, +-1, +-0.5}, which are exact
// in IEEE FP32 (no mantissa rounding). This cuts 3x3 convolution FLOPs by 2.25x
// vs direct 3x3, eliminates the 340-channel `projected` buffer, drops cuDNN
// plans/workspaces for 64->340, 170->64, 64->192, and 96->64, and transforms
// filters on the fly in shared memory (zero extra weight-matrix VRAM bloat).

__device__ __forceinline__ void wino_filter_4x4(const float g[9], float u[16]) {
    float t[12];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const float g0 = g[j], g1 = g[3 + j], g2 = g[6 + j];
        t[j] = g0;
        t[3 + j] = 0.5f * (g0 + g1 + g2);
        t[6 + j] = 0.5f * (g0 - g1 + g2);
        t[9 + j] = g2;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float t0 = t[3 * i], t1 = t[3 * i + 1], t2 = t[3 * i + 2];
        u[4 * i] = t0;
        u[4 * i + 1] = 0.5f * (t0 + t1 + t2);
        u[4 * i + 2] = 0.5f * (t0 - t1 + t2);
        u[4 * i + 3] = t2;
    }
}

__device__ __forceinline__ void wino_input_4x4(const float d[16], float v[16]) {
    float t[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float d0 = d[j], d1 = d[4 + j], d2 = d[8 + j], d3 = d[12 + j];
        t[j] = d0 - d2;
        t[4 + j] = d1 + d2;
        t[8 + j] = d2 - d1;
        t[12 + j] = d1 - d3;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float t0 = t[4 * i], t1 = t[4 * i + 1], t2 = t[4 * i + 2], t3 = t[4 * i + 3];
        v[4 * i] = t0 - t2;
        v[4 * i + 1] = t1 + t2;
        v[4 * i + 2] = t2 - t1;
        v[4 * i + 3] = t1 - t3;
    }
}

__device__ __forceinline__ void wino_output_2x2(const float m[16], float y[4]) {
    float t[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float m0 = m[j], m1 = m[4 + j], m2 = m[8 + j], m3 = m[12 + j];
        t[j] = m0 + m1 + m2;
        t[4 + j] = m1 - m2 - m3;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float t0 = t[4 * i], t1 = t[4 * i + 1], t2 = t[4 * i + 2], t3 = t[4 * i + 3];
        y[2 * i] = t0 + t1 + t2;
        y[2 * i + 1] = t1 - t2 - t3;
    }
}

// Tile geometry: 8x8 output pixels per block = 4x4 = 16 Winograd 2x2 tiles.
// Packed expand weight layout: [pass (16 pairs), tap (0..9), ki (0..64), g(0..16)|v(16..32)].
// Dynamic SMEM: 24 KiB = V[16][8][16] (8 KiB) + U[16][8][32] (16 KiB).
// During epilogue, out_m[16][256] (16 KiB) reuses the same SMEM.
extern "C" __global__ void __launch_bounds__(256, 2) expand_gate_fp32(
    float* gated, float* branch, const float* in, const float* weight, const float* bias,
    int hidden, int h, int w, int tiles_x, int tiles_y
) {
    constexpr int k_step = 8;
    constexpr int v_elems = 16 * k_step * 16; // 2048 floats = 8 KiB
    extern __shared__ float expand_smem[];
    float* V = expand_smem;
    float* U = expand_smem + v_elems;
    float* out_m = expand_smem; // 16 * 256 = 4096 floats = 16 KiB

    const int tile_blk = blockIdx.x;
    const int image = tile_blk / (tiles_x * tiles_y);
    const int rem = tile_blk % (tiles_x * tiles_y);
    const int y0 = (rem / tiles_x) * 8;
    const int x0 = (rem % tiles_x) * 8;

    const int tid = threadIdx.x;
    const int pos = tid >> 4;        // 0..15 Winograd position
    const int sub = tid & 15;        // 0..15
    const int t0 = (sub >> 2) * 4;   // 4 tiles
    const int p0 = (sub & 3) * 4;    // 4 pairs (4 gate + 4 value)

    const int passes = (hidden + 15) / 16;
    const int plain = hidden - 3 * branch_channels;
    const float* img_in = in + size_t(image) * h * w * features;

    // Precompute input-patch coordinates for tid < 128 (16 tiles * 8 kc).
    const int vt = tid & 15;
    const int vkc = tid >> 4;
    const int vy_base = y0 + (vt >> 2) * 2 - 1;
    const int vx_base = x0 + (vt & 3) * 2 - 1;

    // Filter slot coordinates for all 256 threads (8 kc * 32 outputs).
    const int ukc = tid >> 5;
    const int uslot = tid & 31;

    for (int pass = 0; pass < passes; ++pass) {
        float acc_g[4][4];
        float acc_v[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc_g[r][j] = acc_v[r][j] = 0.f;
        }
        const float* w_pass = weight + size_t(pass) * (9 * features * 32);

        for (int k0 = 0; k0 < features; k0 += k_step) {
            __syncthreads();
            if (tid < 128) {
                float d[16], v[16];
                const int ki = k0 + vkc;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int py = vy_base + r;
                    const bool valid_y = unsigned(py) < unsigned(h);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int px = vx_base + c;
                        const bool inside = valid_y && unsigned(px) < unsigned(w);
                        d[4 * r + c] =
                            inside ? img_in[(size_t(py) * w + px) * features + ki] : 0.f;
                    }
                }
                wino_input_4x4(d, v);
#pragma unroll
                for (int p = 0; p < 16; ++p) V[(p * k_step + vkc) * 16 + vt] = v[p];
            }
            {
                float g[9], u[16];
                const int ki = k0 + ukc;
#pragma unroll
                for (int tap = 0; tap < 9; ++tap) {
                    g[tap] = w_pass[(tap * features + ki) * 32 + uslot];
                }
                wino_filter_4x4(g, u);
#pragma unroll
                for (int p = 0; p < 16; ++p) U[(p * k_step + ukc) * 32 + uslot] = u[p];
            }
            __syncthreads();

#pragma unroll
            for (int kc = 0; kc < k_step; ++kc) {
                const float4 vt4 = *reinterpret_cast<const float4*>(V + (pos * k_step + kc) * 16 + t0);
                const float4 ug4 = *reinterpret_cast<const float4*>(U + (pos * k_step + kc) * 32 + p0);
                const float4 uv4 =
                    *reinterpret_cast<const float4*>(U + (pos * k_step + kc) * 32 + 16 + p0);
                acc_g[0][0] = fmaf(vt4.x, ug4.x, acc_g[0][0]);
                acc_g[0][1] = fmaf(vt4.x, ug4.y, acc_g[0][1]);
                acc_g[0][2] = fmaf(vt4.x, ug4.z, acc_g[0][2]);
                acc_g[0][3] = fmaf(vt4.x, ug4.w, acc_g[0][3]);
                acc_g[1][0] = fmaf(vt4.y, ug4.x, acc_g[1][0]);
                acc_g[1][1] = fmaf(vt4.y, ug4.y, acc_g[1][1]);
                acc_g[1][2] = fmaf(vt4.y, ug4.z, acc_g[1][2]);
                acc_g[1][3] = fmaf(vt4.y, ug4.w, acc_g[1][3]);
                acc_g[2][0] = fmaf(vt4.z, ug4.x, acc_g[2][0]);
                acc_g[2][1] = fmaf(vt4.z, ug4.y, acc_g[2][1]);
                acc_g[2][2] = fmaf(vt4.z, ug4.z, acc_g[2][2]);
                acc_g[2][3] = fmaf(vt4.z, ug4.w, acc_g[2][3]);
                acc_g[3][0] = fmaf(vt4.w, ug4.x, acc_g[3][0]);
                acc_g[3][1] = fmaf(vt4.w, ug4.y, acc_g[3][1]);
                acc_g[3][2] = fmaf(vt4.w, ug4.z, acc_g[3][2]);
                acc_g[3][3] = fmaf(vt4.w, ug4.w, acc_g[3][3]);

                acc_v[0][0] = fmaf(vt4.x, uv4.x, acc_v[0][0]);
                acc_v[0][1] = fmaf(vt4.x, uv4.y, acc_v[0][1]);
                acc_v[0][2] = fmaf(vt4.x, uv4.z, acc_v[0][2]);
                acc_v[0][3] = fmaf(vt4.x, uv4.w, acc_v[0][3]);
                acc_v[1][0] = fmaf(vt4.y, uv4.x, acc_v[1][0]);
                acc_v[1][1] = fmaf(vt4.y, uv4.y, acc_v[1][1]);
                acc_v[1][2] = fmaf(vt4.y, uv4.z, acc_v[1][2]);
                acc_v[1][3] = fmaf(vt4.y, uv4.w, acc_v[1][3]);
                acc_v[2][0] = fmaf(vt4.z, uv4.x, acc_v[2][0]);
                acc_v[2][1] = fmaf(vt4.z, uv4.y, acc_v[2][1]);
                acc_v[2][2] = fmaf(vt4.z, uv4.z, acc_v[2][2]);
                acc_v[2][3] = fmaf(vt4.z, uv4.w, acc_v[2][3]);
                acc_v[3][0] = fmaf(vt4.w, uv4.x, acc_v[3][0]);
                acc_v[3][1] = fmaf(vt4.w, uv4.y, acc_v[3][1]);
                acc_v[3][2] = fmaf(vt4.w, uv4.z, acc_v[3][2]);
                acc_v[3][3] = fmaf(vt4.w, uv4.w, acc_v[3][3]);
            }
        }

        // Epilogue: output transform gates then values via shared memory.
        const int ep_t = tid >> 4;
        const int ep_p = tid & 15;
        const int pair = pass * 16 + ep_p;

        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            *reinterpret_cast<float4*>(out_m + pos * 256 + (t0 + r) * 16 + p0) =
                make_float4(acc_g[r][0], acc_g[r][1], acc_g[r][2], acc_g[r][3]);
        }
        __syncthreads();
        float yg[4];
        {
            float m[16];
#pragma unroll
            for (int p = 0; p < 16; ++p) m[p] = out_m[p * 256 + ep_t * 16 + ep_p];
            wino_output_2x2(m, yg);
        }

        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            *reinterpret_cast<float4*>(out_m + pos * 256 + (t0 + r) * 16 + p0) =
                make_float4(acc_v[r][0], acc_v[r][1], acc_v[r][2], acc_v[r][3]);
        }
        __syncthreads();
        float yv[4];
        {
            float m[16];
#pragma unroll
            for (int p = 0; p < 16; ++p) m[p] = out_m[p * 256 + ep_t * 16 + ep_p];
            wino_output_2x2(m, yv);
        }

        if (pair < hidden) {
            const float bg = bias[pair];
            const float bv = bias[hidden + pair];
            const int oy0 = y0 + (ep_t >> 2) * 2;
            const int ox0 = x0 + (ep_t & 3) * 2;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int py = oy0 + (q >> 1);
                const int px = ox0 + (q & 1);
                if (py >= h || px >= w) continue;
                const size_t pix = (size_t(image) * h + py) * w + px;
                const float g_val = yg[q] + bg;
                const float v_val = yv[q] + bv;
                if (pair < plain) {
                    gated[pix * hidden + pair] = mish_f32(g_val) * v_val;
                } else {
                    const int b = pair - plain;
                    branch[pix * 48 + b] = g_val;
                    branch[pix * 48 + 24 + b] = v_val;
                }
            }
        }
    }
}

// Depthwise 3x3 / 1x11 / 11x1 on the 24 branch channels written by expand_gate_fp32.
// `branch` is NHWC [pixels, 48] = [gate (24) | value (24)].
extern "C" __global__ void gate_branch_fp32(
    float* gated, const float* branch,
    const float* square, const float* square_bias,
    const float* row, const float* row_bias,
    const float* column, const float* column_bias,
    int hidden, int h, int w, int pixels
) {
    const int index = thread_index();
    const int total = pixels * (3 * branch_channels);
    if (index >= total) return;
    const int b = index % (3 * branch_channels);
    const int pixel = index / (3 * branch_channels);
    const int type = b / branch_channels;
    const int k = b % branch_channels;
    const int x = pixel % w, y = pixel / w % h;
    const int radius_x = type == 0 ? 1 : type == 1 ? 5 : 0;
    const int radius_y = type == 0 ? 1 : type == 2 ? 5 : 0;
    const int width = 2 * radius_x + 1, taps = width * (2 * radius_y + 1);
    const float* filter = (type == 0 ? square : type == 1 ? row : column) + k * taps;
    const float offset = (type == 0 ? square_bias : type == 1 ? row_bias : column_bias)[k];
    const float* val_ptr = branch + size_t(pixel) * 48 + 24 + b;
    float accum = 0.f;
    for (int ky = -radius_y; ky <= radius_y; ++ky) {
        if (unsigned(y + ky) >= unsigned(h)) continue;
        for (int kx = -radius_x; kx <= radius_x; ++kx) {
            if (unsigned(x + kx) >= unsigned(w)) continue;
            const int tap = (ky + radius_y) * width + kx + radius_x;
            accum = fmaf(filter[tap], val_ptr[(long long)(ky * w + kx) * 48], accum);
        }
    }
    const float g = branch[size_t(pixel) * 48 + b];
    const int plain = hidden - 3 * branch_channels;
    gated[size_t(pixel) * hidden + plain + b] = mish_f32(g) * (accum + offset);
}

// Fused Winograd F(2x2, 3x3) projection (hidden -> 64) + bias + Mish * gamma + residual (+ LayerNorm).
// Packed weight layout: [pass (0..2), tap (0..9), ki (0..hidden), co_in_pass (0..32)].
// Dynamic SMEM: V[16][8][16] + U[16][8][32] = 24 KiB (+ state_tile[64][64] = 16 KiB when DoNorm).
template<bool DoNorm>
__device__ void project_fp32_impl(
    float* state, float* normalized, const float* gated,
    const float* weight, const float* bias, const float* gamma,
    const float* norm_w, const float* norm_b,
    int hidden, int h, int w, int tiles_x, int tiles_y
) {
    constexpr int k_step = 8;
    constexpr int v_elems = 16 * k_step * 16; // 2048 floats = 8 KiB
    extern __shared__ float proj_smem[];
    float* V = proj_smem;
    float* U = proj_smem + v_elems;
    float* out_m = proj_smem; // 16 * 256 = 4096 floats = 16 KiB
    // state_tile lives past V+U (offset 24 KiB) so it persists across both 32-ch passes.
    float* state_tile = proj_smem + 6144;

    const int tile_blk = blockIdx.x;
    const int image = tile_blk / (tiles_x * tiles_y);
    const int rem = tile_blk % (tiles_x * tiles_y);
    const int y0 = (rem / tiles_x) * 8;
    const int x0 = (rem % tiles_x) * 8;

    const int tid = threadIdx.x;
    const int pos = tid >> 4;
    const int sub = tid & 15;
    const int t0 = (sub >> 2) * 4;
    const int c0 = (sub & 3) * 4;

    const float* img_in = gated + size_t(image) * h * w * hidden;

    const int vt = tid & 15;
    const int vkc = tid >> 4;
    const int vy_base = y0 + (vt >> 2) * 2 - 1;
    const int vx_base = x0 + (vt & 3) * 2 - 1;

    const int ukc = tid >> 5;
    const int uslot = tid & 31;

    const int ep_t = tid >> 4;
    const int ep_c = tid & 15;
    const int oy0 = y0 + (ep_t >> 2) * 2;
    const int ox0 = x0 + (ep_t & 3) * 2;

    for (int pass = 0; pass < 2; ++pass) {
        float acc0[4][4];
        float acc1[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc0[r][j] = acc1[r][j] = 0.f;
        }
        const float* w_pass = weight + size_t(pass) * (9 * size_t(hidden) * 32);

        for (int k0 = 0; k0 < hidden; k0 += k_step) {
            const int k_count = min(k_step, hidden - k0);
            __syncthreads();
            if (tid < 128) {
                float d[16], v[16];
                const int ki = k0 + vkc;
                const bool valid_k = vkc < k_count;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int py = vy_base + r;
                    const bool valid_y = valid_k && unsigned(py) < unsigned(h);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int px = vx_base + c;
                        const bool inside = valid_y && unsigned(px) < unsigned(w);
                        d[4 * r + c] =
                            inside ? img_in[(size_t(py) * w + px) * hidden + ki] : 0.f;
                    }
                }
                wino_input_4x4(d, v);
#pragma unroll
                for (int p = 0; p < 16; ++p) V[(p * k_step + vkc) * 16 + vt] = v[p];
            }
            {
                float g[9], u[16];
                const int ki = k0 + ukc;
                if (ukc < k_count) {
#pragma unroll
                    for (int tap = 0; tap < 9; ++tap) {
                        g[tap] = w_pass[(size_t(tap) * hidden + ki) * 32 + uslot];
                    }
                    wino_filter_4x4(g, u);
                } else {
#pragma unroll
                    for (int p = 0; p < 16; ++p) u[p] = 0.f;
                }
#pragma unroll
                for (int p = 0; p < 16; ++p) U[(p * k_step + ukc) * 32 + uslot] = u[p];
            }
            __syncthreads();

            for (int kc = 0; kc < k_count; ++kc) {
                const float4 vt4 = *reinterpret_cast<const float4*>(V + (pos * k_step + kc) * 16 + t0);
                const float4 u0 = *reinterpret_cast<const float4*>(U + (pos * k_step + kc) * 32 + c0);
                const float4 u1 =
                    *reinterpret_cast<const float4*>(U + (pos * k_step + kc) * 32 + 16 + c0);
                acc0[0][0] = fmaf(vt4.x, u0.x, acc0[0][0]);
                acc0[0][1] = fmaf(vt4.x, u0.y, acc0[0][1]);
                acc0[0][2] = fmaf(vt4.x, u0.z, acc0[0][2]);
                acc0[0][3] = fmaf(vt4.x, u0.w, acc0[0][3]);
                acc0[1][0] = fmaf(vt4.y, u0.x, acc0[1][0]);
                acc0[1][1] = fmaf(vt4.y, u0.y, acc0[1][1]);
                acc0[1][2] = fmaf(vt4.y, u0.z, acc0[1][2]);
                acc0[1][3] = fmaf(vt4.y, u0.w, acc0[1][3]);
                acc0[2][0] = fmaf(vt4.z, u0.x, acc0[2][0]);
                acc0[2][1] = fmaf(vt4.z, u0.y, acc0[2][1]);
                acc0[2][2] = fmaf(vt4.z, u0.z, acc0[2][2]);
                acc0[2][3] = fmaf(vt4.z, u0.w, acc0[2][3]);
                acc0[3][0] = fmaf(vt4.w, u0.x, acc0[3][0]);
                acc0[3][1] = fmaf(vt4.w, u0.y, acc0[3][1]);
                acc0[3][2] = fmaf(vt4.w, u0.z, acc0[3][2]);
                acc0[3][3] = fmaf(vt4.w, u0.w, acc0[3][3]);

                acc1[0][0] = fmaf(vt4.x, u1.x, acc1[0][0]);
                acc1[0][1] = fmaf(vt4.x, u1.y, acc1[0][1]);
                acc1[0][2] = fmaf(vt4.x, u1.z, acc1[0][2]);
                acc1[0][3] = fmaf(vt4.x, u1.w, acc1[0][3]);
                acc1[1][0] = fmaf(vt4.y, u1.x, acc1[1][0]);
                acc1[1][1] = fmaf(vt4.y, u1.y, acc1[1][1]);
                acc1[1][2] = fmaf(vt4.y, u1.z, acc1[1][2]);
                acc1[1][3] = fmaf(vt4.y, u1.w, acc1[1][3]);
                acc1[2][0] = fmaf(vt4.z, u1.x, acc1[2][0]);
                acc1[2][1] = fmaf(vt4.z, u1.y, acc1[2][1]);
                acc1[2][2] = fmaf(vt4.z, u1.z, acc1[2][2]);
                acc1[2][3] = fmaf(vt4.z, u1.w, acc1[2][3]);
                acc1[3][0] = fmaf(vt4.w, u1.x, acc1[3][0]);
                acc1[3][1] = fmaf(vt4.w, u1.y, acc1[3][1]);
                acc1[3][2] = fmaf(vt4.w, u1.z, acc1[3][2]);
                acc1[3][3] = fmaf(vt4.w, u1.w, acc1[3][3]);
            }
        }

        // Epilogue for both 16-channel halves of this pass.
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            *reinterpret_cast<float4*>(out_m + pos * 256 + (t0 + r) * 16 + c0) =
                make_float4(acc0[r][0], acc0[r][1], acc0[r][2], acc0[r][3]);
        }
        __syncthreads();
        float y0_vals[4];
        {
            float m[16];
#pragma unroll
            for (int p = 0; p < 16; ++p) m[p] = out_m[p * 256 + ep_t * 16 + ep_c];
            wino_output_2x2(m, y0_vals);
        }

        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            *reinterpret_cast<float4*>(out_m + pos * 256 + (t0 + r) * 16 + c0) =
                make_float4(acc1[r][0], acc1[r][1], acc1[r][2], acc1[r][3]);
        }
        __syncthreads();
        float y1_vals[4];
        {
            float m[16];
#pragma unroll
            for (int p = 0; p < 16; ++p) m[p] = out_m[p * 256 + ep_t * 16 + ep_c];
            wino_output_2x2(m, y1_vals);
        }

        const int ch0 = pass * 32 + ep_c;
        const int ch1 = ch0 + 16;
        const float b0 = bias[ch0], b1 = bias[ch1];
        const float g0 = gamma[ch0], g1 = gamma[ch1];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int py = oy0 + (q >> 1);
            const int px = ox0 + (q & 1);
            if (py >= h || px >= w) continue;
            const size_t at = ((size_t(image) * h + py) * w + px) * features;
            const float u0 = fmaf(mish_f32(y0_vals[q] + b0), g0, state[at + ch0]);
            const float u1 = fmaf(mish_f32(y1_vals[q] + b1), g1, state[at + ch1]);
            state[at + ch0] = u0;
            state[at + ch1] = u1;
            if constexpr (DoNorm) {
                const int lp = ((py - y0) * 8) + (px - x0);
                state_tile[lp * features + ch0] = u0;
                state_tile[lp * features + ch1] = u1;
            }
        }
    }

    if constexpr (DoNorm) {
        __syncthreads();
        // 4 threads per pixel across the 64 pixels in the 8x8 tile (16 ch/thread).
        const int lp = tid >> 2;
        const int cg = tid & 3;
        const int py = y0 + (lp >> 3);
        const int px = x0 + (lp & 7);
        const bool inside = py < h && px < w;
        const int ch_base = cg * 16;
        float vals[16];
        float sum = 0.f;
        const float* sp = state_tile + lp * features + ch_base;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = inside ? sp[i] : 0.f;
            sum += vals[i];
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        const float mean = sum / float(features);
        float var = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float d = vals[i] - mean;
            var = fmaf(d, d, var);
        }
        var += __shfl_xor_sync(0xffffffff, var, 2);
        var += __shfl_xor_sync(0xffffffff, var, 1);
        const float inv = 1.f / sqrtf(var / float(features) + 1e-6f);
        if (inside) {
            float* out_ptr = normalized + ((size_t(image) * h + py) * w + px) * features + ch_base;
#pragma unroll
            for (int i = 0; i < 16; i += 4) {
                const float4 nw = *reinterpret_cast<const float4*>(norm_w + ch_base + i);
                const float4 nb = *reinterpret_cast<const float4*>(norm_b + ch_base + i);
                *reinterpret_cast<float4*>(out_ptr + i) = make_float4(
                    fmaf((vals[i] - mean) * inv, nw.x, nb.x),
                    fmaf((vals[i + 1] - mean) * inv, nw.y, nb.y),
                    fmaf((vals[i + 2] - mean) * inv, nw.z, nb.z),
                    fmaf((vals[i + 3] - mean) * inv, nw.w, nb.w));
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) project_norm_fp32(
    float* state, float* normalized, const float* gated,
    const float* weight, const float* bias, const float* gamma,
    const float* norm_w, const float* norm_b,
    int hidden, int h, int w, int tiles_x, int tiles_y
) {
    project_fp32_impl<true>(
        state, normalized, gated, weight, bias, gamma, norm_w, norm_b,
        hidden, h, w, tiles_x, tiles_y
    );
}

extern "C" __global__ void __launch_bounds__(256, 2) project_res_fp32(
    float* state, float* normalized, const float* gated,
    const float* weight, const float* bias, const float* gamma,
    const float* norm_w, const float* norm_b,
    int hidden, int h, int w, int tiles_x, int tiles_y
) {
    project_fp32_impl<false>(
        state, normalized, gated, weight, bias, gamma, norm_w, norm_b,
        hidden, h, w, tiles_x, tiles_y
    );
}
