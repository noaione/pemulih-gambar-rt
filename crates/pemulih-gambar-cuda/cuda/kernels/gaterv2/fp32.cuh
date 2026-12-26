// Strict FP32 GateRV2 kernels: NHWC FP32 activations, FP32 weights, no half rounding.
// Convolutions (3x3) and projections (1x1) run on cuDNN (strict IEEE, no TF32) and cuBLASLt.
// Included by gaterv2/kernels.cu (compiled without --use_fast_math).

__device__ __forceinline__ float mish_f32(float x) {
    return x * tanhf(x > 20.f ? x : log1pf(expf(x)));
}

__device__ __forceinline__ void load_f32_8(const float* p, float* out) {
    const float4 lo = *reinterpret_cast<const float4*>(p);
    const float4 hi = *reinterpret_cast<const float4*>(p + 4);
    out[0] = lo.x;
    out[1] = lo.y;
    out[2] = lo.z;
    out[3] = lo.w;
    out[4] = hi.x;
    out[5] = hi.y;
    out[6] = hi.z;
    out[7] = hi.w;
}

__device__ __forceinline__ void store_f32_8(float* p, const float* in) {
    *reinterpret_cast<float4*>(p) = make_float4(in[0], in[1], in[2], in[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(in[4], in[5], in[6], in[7]);
}

// The 3x3 input convolution on reflection-padded FP32 RGB input, bias, and first RMSNorm.
extern "C" __global__ void input_conv_fp32(
    float* out_x, float* out_norm, const float* in, const float* weight, const float* bias,
    const float* scale, const float* offset, int channels, int h, int w, int ph, int pw,
    float inverse_root, int total
) {
    __shared__ float kernel[64 * 27];
    for (int i = threadIdx.x; i < channels * 27; i += blockDim.x) kernel[i] = weight[i];
    __syncthreads();
    const int index = grid_index();
    if (index >= total) return;
    const int x = index % pw, y = index / pw % ph, n = index / (pw * ph);
    float taps[27];
#pragma unroll
    for (int c = 0; c < 3; ++c)
#pragma unroll
        for (int ky = 0; ky < 3; ++ky)
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int py = y + ky - 1, px = x + kx - 1;
                float value = 0.f;
                if (py >= 0 && py < ph && px >= 0 && px < pw)
                    value = in[((size_t(n) * 3 + c) * h + reflect(py, h, ph)) * w + reflect(px, w, pw)];
                taps[(c * 3 + ky) * 3 + kx] = value;
            }
    float values[64];
    float sum = 0.f;
#pragma unroll
    for (int c = 0; c < 64; ++c) {
        if (c < channels) {
            float acc = 0.f;
#pragma unroll
            for (int t = 0; t < 27; ++t) acc = fmaf(kernel[c * 27 + t], taps[t], acc);
            values[c] = acc + bias[c];
            sum = fmaf(values[c], values[c], sum);
        }
    }
    const float inverse = 1.f / (sqrtf(sum) * inverse_root + 1e-6f);
    const size_t at = size_t(index) * channels;
#pragma unroll
    for (int c = 0; c < 64; c += 8) {
        if (c < channels) {
            float normalized[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) normalized[k] = fmaf(scale[c + k], values[c + k] * inverse, offset[c + k]);
            store_f32_8(out_x + at + c, values + c);
            if (out_norm) store_f32_8(out_norm + at + c, normalized);
        }
    }
}

// The 3x3 output convolution to FP32 RGB, bias, and RGB residual, written cropped in NCHW.
extern "C" __global__ void output_conv_fp32(
    float* out, const float* features, const float* weight, const float* bias, const float* in,
    int channels, int h, int w, int ph, int pw, int total
) {
    __shared__ float kernel[3 * 64 * 9];
    for (int i = threadIdx.x; i < 3 * channels * 9; i += blockDim.x) kernel[i] = weight[i];
    __syncthreads();
    const int index = grid_index();
    if (index >= total) return;
    const int x = index % w, y = index / w % h, n = index / (w * h);
    float acc[3] = {0.f, 0.f, 0.f};
    for (int ky = 0; ky < 3; ++ky) {
        const int py = y + ky - 1;
        if (py < 0 || py >= ph) continue;
        for (int kx = 0; kx < 3; ++kx) {
            const int px = x + kx - 1;
            if (px < 0 || px >= pw) continue;
            const float* source = features + ((size_t(n) * ph + py) * pw + px) * channels;
            for (int c0 = 0; c0 < channels; c0 += 8) {
                float v[8];
                load_f32_8(source + c0, v);
#pragma unroll
                for (int k = 0; k < 8; ++k)
#pragma unroll
                    for (int o = 0; o < 3; ++o)
                        acc[o] = fmaf(kernel[(o * channels + c0 + k) * 9 + ky * 3 + kx], v[k], acc[o]);
            }
        }
    }
#pragma unroll
    for (int o = 0; o < 3; ++o) {
        const size_t at = ((size_t(n) * 3 + o) * h + y) * w + x;
        out[at] = acc[o] + bias[o] + in[at];
    }
}

// Per-pixel channel work in FP32 NHWC, with an optional RMSNorm of the result.
//   Mode 0: a (+ vec as a channel bias)
//   Mode 1: PixelUnshuffle(2) of a
//   Mode 2: mish(a), or mish(a) * vec + b
//   Mode 3: a * vec[image, channel] + b
template<int Mode>
__device__ void pixel_norm_fp32(
    float* out_x, float* out_norm, const float* a, const float* b, const float* vec,
    const float* scale, const float* offset, int channels, int lanes, int pixels, int width,
    float inverse_root, int total
) {
    const int lane = threadIdx.x & (lanes - 1);
    const int pixel = grid_index() / lanes;
    const bool active = pixel < total;
    const int vectors = channels / (8 * lanes);
    float x[32];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < vectors && active) {
            const int c = 8 * (lane + j * lanes);
            float* v = x + 8 * j;
            const size_t at = size_t(pixel) * channels + c;
            if (Mode == 0) {
                load_f32_8(a + at, v);
                if (vec)
#pragma unroll
                    for (int k = 0; k < 8; ++k) v[k] += vec[c + k];
            } else if (Mode == 1) {
                const int n = pixel / pixels, rest = pixel % pixels, y = rest / width, xx = rest % width;
                const int source_channels = channels / 4;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const size_t hi = (size_t(n) * 4 * pixels + size_t(2 * y + s / 2) * 2 * width + 2 * xx + s % 2)
                        * source_channels + c / 4;
                    const float2 pair = *reinterpret_cast<const float2*>(a + hi);
                    v[s] = pair.x;
                    v[4 + s] = pair.y;
                }
            } else if (Mode == 2) {
                load_f32_8(a + at, v);
                if (vec) {
                    float shortcut[8];
                    load_f32_8(b + at, shortcut);
#pragma unroll
                    for (int k = 0; k < 8; ++k) v[k] = fmaf(mish_f32(v[k]), vec[c + k], shortcut[k]);
                } else {
#pragma unroll
                    for (int k = 0; k < 8; ++k) v[k] = mish_f32(v[k]);
                }
            } else {
                float shortcut[8];
                load_f32_8(a + at, v);
                load_f32_8(b + at, shortcut);
                const float* multiplier = vec + size_t(pixel / pixels) * channels + c;
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = fmaf(v[k], multiplier[k], shortcut[k]);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) sum = fmaf(v[k], v[k], sum);
        }
    }
    sum = group_sum(sum, lanes);
    if (!active) return;
    const float inverse = 1.f / (sqrtf(sum) * inverse_root + 1e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < vectors) {
            const int c = 8 * (lane + j * lanes);
            const size_t at = size_t(pixel) * channels + c;
            if (out_x) store_f32_8(out_x + at, x + 8 * j);
            if (out_norm) {
                float normalized[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) normalized[k] = fmaf(scale[c + k], x[8 * j + k] * inverse, offset[c + k]);
                store_f32_8(out_norm + at, normalized);
            }
        }
    }
}

#define PIXEL_NORM_FP32(M) \
extern "C" __global__ void pixel_norm_fp32_##M(float* x, float* norm, const float* a, const float* b, \
    const float* v, const float* s, const float* o, int c, int lanes, int p, int w, float r, int t) \
    { pixel_norm_fp32<M>(x, norm, a, b, v, s, o, c, lanes, p, w, r, t); }
PIXEL_NORM_FP32(0)
PIXEL_NORM_FP32(1)
PIXEL_NORM_FP32(2)
PIXEL_NORM_FP32(3)

// Grouped 3x3 convolution (two inputs and two outputs per group) on the 2C FP32 expansion,
// then SimpleGate, accumulating FP32 per-channel tile sums for pool_project.
extern "C" __global__ void local_gate_fp32(
    float* out, float* partial, const float* in, const float* weight,
    const float* bias, int channels, int height, int width
) {
    __shared__ float2 sums[256];
    const int pairs = channels / 2, columns = 256 / pairs;
    const int p = threadIdx.x % pairs, column = threadIdx.x / pairs;
    const int x = blockIdx.x * columns + column, y0 = blockIdx.y * gate_rows, n = blockIdx.z;
    const int stride = 2 * channels;
    float w1[2][18], w2[2][18];
#pragma unroll
    for (int t = 0; t < 18; ++t) {
        const float4 pair = reinterpret_cast<const float4*>(weight)[t * pairs + p];
        w1[0][t] = pair.x;
        w1[1][t] = pair.y;
        w2[0][t] = pair.z;
        w2[1][t] = pair.w;
    }
    float a1[gate_rows][2], a2[gate_rows][2];
#pragma unroll
    for (int r = 0; r < gate_rows; ++r) a1[r][0] = a1[r][1] = a2[r][0] = a2[r][1] = 0.f;
    const float* image = in + size_t(n) * height * width * stride;
    if (x < width) {
#pragma unroll
        for (int i = 0; i < gate_rows + 2; ++i) {
            const int yy = y0 + i - 1;
            if (yy < 0 || yy >= height) continue;
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int xx = x + kx - 1;
                if (xx < 0 || xx >= width) continue;
                const float* at = image + (size_t(yy) * width + xx) * stride;
                const float2 a = *reinterpret_cast<const float2*>(at + 2 * p);
                const float2 b = *reinterpret_cast<const float2*>(at + channels + 2 * p);
#pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                    const int r = i - ky;
                    if (r < 0 || r >= gate_rows) continue;
                    const int tap = ky * 3 + kx;
#pragma unroll
                    for (int o = 0; o < 2; ++o) {
                        a1[r][o] = fmaf(w1[o][9 + tap], a.y, fmaf(w1[o][tap], a.x, a1[r][o]));
                        a2[r][o] = fmaf(w2[o][9 + tap], b.y, fmaf(w2[o][tap], b.x, a2[r][o]));
                    }
                }
            }
        }
    }
    const float b10 = bias[2 * p], b11 = bias[2 * p + 1];
    const float b20 = bias[channels + 2 * p], b21 = bias[channels + 2 * p + 1];
    float2 total = make_float2(0.f, 0.f);
#pragma unroll
    for (int r = 0; r < gate_rows; ++r) {
        const int y = y0 + r;
        if (x >= width || y >= height) continue;
        const float g0 = (a1[r][0] + b10) * (a2[r][0] + b20);
        const float g1 = (a1[r][1] + b11) * (a2[r][1] + b21);
        *reinterpret_cast<float2*>(out + ((size_t(n) * height + y) * width + x) * channels + 2 * p) = make_float2(g0, g1);
        total.x += g0;
        total.y += g1;
    }
    sums[threadIdx.x] = total;
    __syncthreads();
    if (threadIdx.x < pairs) {
        float2 s = make_float2(0.f, 0.f);
        for (int c = 0; c < columns; ++c) {
            s.x += sums[c * pairs + threadIdx.x].x;
            s.y += sums[c * pairs + threadIdx.x].y;
        }
        const size_t tile = size_t(blockIdx.y) * gridDim.x + blockIdx.x;
        const size_t tiles = size_t(gridDim.x) * gridDim.y;
        *reinterpret_cast<float2*>(partial + ((size_t(n) * tiles + tile) * channels + 2 * threadIdx.x)) = s;
    }
}

// e = mish(g) * cat(identity, mixed) in FP32 from the 3C fc1 output [g (1.5C) | identity (0.5C) | conv (C)].
// One thread per output element (pixel, ch).
extern "C" __global__ void inception_gate_fp32(
    float* out, const float* projected, const float* square, const float* square_bias,
    const float* row, const float* row_bias, const float* column, const float* column_bias,
    int channels, int height, int width, int total
) {
    const int index = grid_index();
    if (index >= total) return;
    const int hidden = 3 * channels / 2, stride = 2 * hidden;
    const int ch = index % hidden, pixel = index / hidden;
    const float* here = projected + size_t(pixel) * stride;
    const float gate = here[ch];
    const int branch = channels / 8;
    const int d = ch - (hidden - 3 * branch);
    float value;
    if (d < 0) {
        value = here[hidden + ch];
    } else {
        const int kind = d / branch, k = d % branch;
        const int pixels = height * width, rest = pixel % pixels;
        const int y = rest / width, x = rest % width;
        const float* image = projected + size_t(pixel - rest) * stride + hidden + ch;
        if (kind == 0) {
            value = square_bias[k];
            for (int ky = 0; ky < 3; ++ky) {
                const int yy = y + ky - 1;
                if (unsigned(yy) >= unsigned(height)) continue;
                for (int kx = 0; kx < 3; ++kx) {
                    const int xx = x + kx - 1;
                    if (unsigned(xx) >= unsigned(width)) continue;
                    value = fmaf(square[k * 9 + ky * 3 + kx], image[(size_t(yy) * width + xx) * stride], value);
                }
            }
        } else {
            const float* kernel = kind == 1 ? row : column;
            value = kind == 1 ? row_bias[k] : column_bias[k];
            for (int s = -5; s <= 5; ++s) {
                const int yy = kind == 1 ? y : y + s, xx = kind == 1 ? x + s : x;
                if (unsigned(yy) >= unsigned(height) || unsigned(xx) >= unsigned(width)) continue;
                value = fmaf(kernel[k * 11 + s + 5], image[(size_t(yy) * width + xx) * stride], value);
            }
        }
    }
    out[index] = mish_f32(gate) * value;
}

// Linear attention gate in FP32: e = mish(g) * cat(identity, (vsum + Q M) / (tokens + Q ksum)).
extern "C" __global__ void attention_gate_fp32(
    float* out, const float* projected, const float* qkv, const float* key_sum,
    const float* value_sum, const float* matrix, int keys, int values, int tokens,
    int proj_stride, int total
) {
    const int index = grid_index();
    if (index >= total) return;
    const int hidden = 3 * values / 2, vectors = hidden / 8;
    const int ch = 8 * (index % vectors);
    const int token = index / vectors;
    const float* here = projected + size_t(token) * proj_stride;
    float g[8], value[8];
    load_f32_8(here + ch, g);
    const int identity = hidden - values;
    if (ch < identity) {
        load_f32_8(here + hidden + ch, value);
    } else {
        const int c0 = ch - identity, n = token / tokens;
        const float* q = qkv + size_t(token) * (2 * keys + values);
        const float* k = key_sum + size_t(n) * keys;
        const float* m = matrix + size_t(n) * keys * values + c0;
        float contraction = 0.f, product[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < keys; ++i) {
            const float query = q[i];
            contraction = fmaf(query, k[i], contraction);
            const float4 lo = *reinterpret_cast<const float4*>(m + size_t(i) * values);
            const float4 hi = *reinterpret_cast<const float4*>(m + size_t(i) * values + 4);
            product[0] = fmaf(query, lo.x, product[0]);
            product[1] = fmaf(query, lo.y, product[1]);
            product[2] = fmaf(query, lo.z, product[2]);
            product[3] = fmaf(query, lo.w, product[3]);
            product[4] = fmaf(query, hi.x, product[4]);
            product[5] = fmaf(query, hi.y, product[5]);
            product[6] = fmaf(query, hi.z, product[6]);
            product[7] = fmaf(query, hi.w, product[7]);
        }
        const float reciprocal = 1.f / (float(tokens) + contraction);
        const float* sums = value_sum + size_t(n) * values + c0;
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) value[k8] = (sums[k8] + product[k8]) * reciprocal;
    }
    float result[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) result[k] = mish_f32(g[k]) * value[k];
    store_f32_8(out + size_t(token) * hidden + ch, result);
}

// cat(PixelShuffle(2)(up), skip) in FP32 NHWC at the higher resolution.
extern "C" __global__ void shuffle_concat_fp32(
    float* out, const float* up, const float* skip, int half_channels,
    int height, int width, int total
) {
    const int index = grid_index();
    if (index >= total) return;
    const int vectors = half_channels / 2;
    const int c0 = 4 * (index % vectors);
    const int pixel = index / vectors;
    const int pixels = height * width, n = pixel / pixels, rest = pixel % pixels;
    const int y = rest / width, x = rest % width;
    const float* source;
    if (c0 < half_channels) {
        const int s = (y % 2) * 2 + x % 2;
        source = up + ((size_t(n) * (height / 2) + y / 2) * (width / 2) + x / 2) * 4 * half_channels
            + s * half_channels + c0;
    } else {
        source = skip + size_t(pixel) * half_channels + c0 - half_channels;
    }
    *reinterpret_cast<float4*>(out + size_t(pixel) * 2 * half_channels + c0) = *reinterpret_cast<const float4*>(source);
}

// ---------------------------------------------------------------------------
// Optimized strict-FP32 GateRV2 kernels (no TF32, no half rounding).

// Compile-time specialized local_gate_fp32 for C=32 (level 0).
extern "C" __global__ void local_gate32_fp32(
    float* out, float* partial, const float* in, const float* weight,
    const float* bias, int channels, int height, int width
) {
    constexpr int C = 32, pairs = 16, columns = 16, stride = 64;
    __shared__ float2 sums[256];
    const int p = threadIdx.x % pairs, column = threadIdx.x / pairs;
    const int x = blockIdx.x * columns + column, y0 = blockIdx.y * gate_rows, n = blockIdx.z;
    float w1[2][18], w2[2][18];
#pragma unroll
    for (int t = 0; t < 18; ++t) {
        const float4 pair = reinterpret_cast<const float4*>(weight)[t * pairs + p];
        w1[0][t] = pair.x;
        w1[1][t] = pair.y;
        w2[0][t] = pair.z;
        w2[1][t] = pair.w;
    }
    float a1[gate_rows][2], a2[gate_rows][2];
#pragma unroll
    for (int r = 0; r < gate_rows; ++r) a1[r][0] = a1[r][1] = a2[r][0] = a2[r][1] = 0.f;
    const float* image = in + size_t(n) * height * width * stride;
    if (x < width) {
#pragma unroll
        for (int i = 0; i < gate_rows + 2; ++i) {
            const int yy = y0 + i - 1;
            if (yy < 0 || yy >= height) continue;
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int xx = x + kx - 1;
                if (xx < 0 || xx >= width) continue;
                const float* at = image + (size_t(yy) * width + xx) * stride;
                const float2 a = *reinterpret_cast<const float2*>(at + 2 * p);
                const float2 b = *reinterpret_cast<const float2*>(at + C + 2 * p);
#pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                    const int r = i - ky;
                    if (r < 0 || r >= gate_rows) continue;
                    const int tap = ky * 3 + kx;
#pragma unroll
                    for (int o = 0; o < 2; ++o) {
                        a1[r][o] = fmaf(w1[o][9 + tap], a.y, fmaf(w1[o][tap], a.x, a1[r][o]));
                        a2[r][o] = fmaf(w2[o][9 + tap], b.y, fmaf(w2[o][tap], b.x, a2[r][o]));
                    }
                }
            }
        }
    }
    const float b10 = bias[2 * p], b11 = bias[2 * p + 1];
    const float b20 = bias[C + 2 * p], b21 = bias[C + 2 * p + 1];
    float2 total = make_float2(0.f, 0.f);
#pragma unroll
    for (int r = 0; r < gate_rows; ++r) {
        const int y = y0 + r;
        if (x >= width || y >= height) continue;
        const float g0 = (a1[r][0] + b10) * (a2[r][0] + b20);
        const float g1 = (a1[r][1] + b11) * (a2[r][1] + b21);
        *reinterpret_cast<float2*>(out + ((size_t(n) * height + y) * width + x) * C + 2 * p) = make_float2(g0, g1);
        total.x += g0;
        total.y += g1;
    }
    sums[threadIdx.x] = total;
    __syncthreads();
    if (threadIdx.x < pairs) {
        float2 s = make_float2(0.f, 0.f);
#pragma unroll
        for (int c = 0; c < columns; ++c) {
            s.x += sums[c * pairs + threadIdx.x].x;
            s.y += sums[c * pairs + threadIdx.x].y;
        }
        const size_t tile = size_t(blockIdx.y) * gridDim.x + blockIdx.x;
        const size_t tiles = size_t(gridDim.x) * gridDim.y;
        *reinterpret_cast<float2*>(partial + ((size_t(n) * tiles + tile) * C + 2 * threadIdx.x)) = s;
    }
}

// Vectorized float4 inception_gate_fp32 for C divisible by 64 (levels 1, 2, 3).
// Separate identity/square/row/column thread blocks eliminate warp divergence.
extern "C" __global__ void inception_gate_aligned_fp32(
    float* out, const float* projected, const float* square, const float* square_bias,
    const float* row, const float* row_bias, const float* column, const float* column_bias,
    int channels, int height, int width, int pixels,
    unsigned identity_blocks, unsigned branch_blocks
) {
    const int branch = channels / 8;
    const int branch_vecs = branch / 4; // 4 floats per thread
    unsigned block = blockIdx.x;
    int vec_offset = 0;
    int vecs = 9 * branch_vecs;
    int kind = -1;
    if (block >= identity_blocks) {
        block -= identity_blocks;
        kind = int(block / branch_blocks);
        block %= branch_blocks;
        vec_offset = (9 + kind) * branch_vecs;
        vecs = branch_vecs;
    }
    const int index = block * blockDim.x + threadIdx.x;
    if (index >= pixels * vecs) return;
    const int pixel = index / vecs;
    const int vec = index % vecs;
    const int ch = 4 * (vec_offset + vec);
    const int hidden = 3 * channels / 2, stride = 2 * hidden;
    const float* here = projected + size_t(pixel) * stride;
    const float4 g = *reinterpret_cast<const float4*>(here + ch);
    float4 val;
    if (kind < 0) {
        val = *reinterpret_cast<const float4*>(here + hidden + ch);
    } else {
        const int k = 4 * vec;
        const int plane = height * width, rest = pixel % plane;
        const int y = rest / width, x = rest % width;
        const float* image = projected + size_t(pixel - rest) * stride + hidden + ch;
        if (kind == 0) {
            float acc[4] = {square_bias[k], square_bias[k + 1], square_bias[k + 2], square_bias[k + 3]};
            for (int ky = 0; ky < 3; ++ky) {
                const int yy = y + ky - 1;
                if (unsigned(yy) >= unsigned(height)) continue;
                for (int kx = 0; kx < 3; ++kx) {
                    const int xx = x + kx - 1;
                    if (unsigned(xx) >= unsigned(width)) continue;
                    const float4 s = *reinterpret_cast<const float4*>(image + (size_t(yy) * width + xx) * stride);
                    const int tap = ky * 3 + kx;
                    acc[0] = fmaf(square[k * 9 + tap], s.x, acc[0]);
                    acc[1] = fmaf(square[(k + 1) * 9 + tap], s.y, acc[1]);
                    acc[2] = fmaf(square[(k + 2) * 9 + tap], s.z, acc[2]);
                    acc[3] = fmaf(square[(k + 3) * 9 + tap], s.w, acc[3]);
                }
            }
            val = make_float4(acc[0], acc[1], acc[2], acc[3]);
        } else {
            const float* kern = kind == 1 ? row : column;
            const float* bptr = kind == 1 ? row_bias : column_bias;
            float acc[4] = {bptr[k], bptr[k + 1], bptr[k + 2], bptr[k + 3]};
            for (int t = -5; t <= 5; ++t) {
                const int yy = kind == 1 ? y : y + t, xx = kind == 1 ? x + t : x;
                if (unsigned(yy) >= unsigned(height) || unsigned(xx) >= unsigned(width)) continue;
                const float4 s = *reinterpret_cast<const float4*>(image + (size_t(yy) * width + xx) * stride);
                const int tap = t + 5;
                acc[0] = fmaf(kern[k * 11 + tap], s.x, acc[0]);
                acc[1] = fmaf(kern[(k + 1) * 11 + tap], s.y, acc[1]);
                acc[2] = fmaf(kern[(k + 2) * 11 + tap], s.z, acc[2]);
                acc[3] = fmaf(kern[(k + 3) * 11 + tap], s.w, acc[3]);
            }
            val = make_float4(acc[0], acc[1], acc[2], acc[3]);
        }
    }
    *reinterpret_cast<float4*>(out + size_t(pixel) * hidden + ch) = make_float4(
        mish_f32(g.x) * val.x,
        mish_f32(g.y) * val.y,
        mish_f32(g.z) * val.z,
        mish_f32(g.w) * val.w);
}
