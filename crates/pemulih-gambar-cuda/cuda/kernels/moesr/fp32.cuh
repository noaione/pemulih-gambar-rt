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
