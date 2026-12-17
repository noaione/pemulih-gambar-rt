// GFISRv2 FP32 reference path kernels (NHWC FP32 activations, NCHW FP32 RGB I/O).
#include <hip/hip_runtime.h>
#include "../../common/fp32.hpp"

namespace {

constexpr int gf_f32_channels = 48;
constexpr int gf_f32_hidden = 128;
constexpr int gf_f32_fourier = 30;
constexpr int gf_f32_band = 6;

__device__ __forceinline__ float gf_f32_silu(float v) { return v / (1.0f + expf(-v)); }

} // namespace

extern "C" __global__ void gfisrv2_f32_pack_rgb(float *out, const float *input, int h, int w, int total_pixels) {
    const int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= total_pixels)
        return;
    const int hw = h * w;
    const int n = pix / hw, rem = pix - n * hw;
    const long long base = static_cast<long long>(n) * 3 * hw + rem;
    float *dst = out + static_cast<long long>(pix) * 8;
    dst[0] = input[base];
    dst[1] = input[base + hw];
    dst[2] = input[base + 2 * hw];
    for (int c = 3; c < 8; ++c)
        dst[c] = 0.0f;
}

extern "C" __global__ void gfisrv2_f32_input_bias_rms(float *state, float *initial, float *norm,
                                                      const float *scale, const float *offset, int total_pixels) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total_pixels)
        return;
    const long long base = static_cast<long long>(p) * 48;
    float sum = 0.0f;
    for (int c = 0; c < 48; ++c) {
        const float v = norm[base + c];
        state[base + c] = v;
        initial[base + c] = v;
        sum = fmaf(v, v, sum);
    }
    const float inv = 1.0f / (sqrtf(sum) * 0.14433756729740644f + 1e-6f);
    for (int c = 0; c < 48; ++c)
        norm[base + c] = fmaf(state[base + c] * inv, scale[c], offset[c]);
}

extern "C" __global__ void gfisrv2_f32_expand_split(float *gated, float *fft_buf, float *branch_val,
                                                    const float *projected, int pixels_per_image,
                                                    int total_pixels) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total_pixels)
        return;
    const int image = p / pixels_per_image;
    const int local = p - image * pixels_per_image;
    const float *src = projected + static_cast<long long>(p) * 256;
    float *dst = gated + static_cast<long long>(p) * 128;
    for (int c = 0; c < 128; ++c) {
        const float gate = src[c];
        const float val = src[128 + c];
        const float gated_gate = gf_f32_silu(gate);
        dst[c] = c < 80 ? gated_gate * val : gated_gate;
        if (c >= 80 && c < 110) {
            fft_buf[(static_cast<long long>(image) * gf_f32_fourier + (c - 80)) * pixels_per_image + local] =
                val;
        } else if (c >= 110) {
            const int type = (c - 110) / gf_f32_band;
            const int bch = (c - 110) % gf_f32_band;
            branch_val[(static_cast<long long>(type) * total_pixels + p) * 8 + bch] = val;
        }
    }
}

extern "C" __global__ void gfisrv2_f32_branch_dw(float *gated, const float *branch_val, const float *square,
                                                 const float *square_bias, const float *row,
                                                 const float *row_bias, const float *column,
                                                 const float *column_bias, int h, int w, int total_pixels) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total_pixels)
        return;
    const int area = h * w;
    const int local = p % area;
    const int y = local / w, x = local - y * w;
    for (int type = 0; type < 3; ++type) {
        const int rx = type == 0 ? 1 : type == 1 ? 5 : 0;
        const int ry = type == 0 ? 1 : type == 2 ? 5 : 0;
        const int taps = (2 * rx + 1) * (2 * ry + 1);
        const float *weight = type == 0 ? square : type == 1 ? row : column;
        const float *bias = type == 0 ? square_bias : type == 1 ? row_bias : column_bias;
        for (int k = 0; k < gf_f32_band; ++k) {
            float acc = 0.0f;
            for (int ky = 0; ky <= 2 * ry; ++ky) {
                const int ny = y + ky - ry;
                if (ny < 0 || ny >= h)
                    continue;
                for (int kx = 0; kx <= 2 * rx; ++kx) {
                    const int nx = x + kx - rx;
                    if (nx < 0 || nx >= w)
                        continue;
                    const int tap = ky * (2 * rx + 1) + kx;
                    const long long np = static_cast<long long>(p) + (ny - y) * w + (nx - x);
                    acc = fmaf(weight[k * taps + tap],
                               branch_val[(static_cast<long long>(type) * total_pixels + np) * 8 + k], acc);
                }
            }
            acc += bias[k];
            const int slot = p * 128 + 110 + 6 * type + k;
            gated[slot] *= acc;
        }
    }
}

extern "C" __global__ void gfisrv2_f32_scale_post_rms_gate(float *gated, const float *fft_out, const float *scale,
                                                           const float *offset, int pixels_per_image,
                                                           int total_pixels, float fft_scale) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total_pixels)
        return;
    const int image = p / pixels_per_image;
    const int local = p - image * pixels_per_image;
    float sum = 0.0f;
    for (int c = 0; c < gf_f32_fourier; ++c) {
        const float v = fft_out[(static_cast<long long>(image) * gf_f32_fourier + c) * pixels_per_image + local] *
                        fft_scale;
        sum = fmaf(v, v, sum);
    }
    const float inv = 1.0f / (sqrtf(sum) * 0.18257418583505536f + 1e-6f);
    float *row = gated + static_cast<long long>(p) * 128 + 80;
    for (int c = 0; c < gf_f32_fourier; ++c) {
        const float v = fft_out[(static_cast<long long>(image) * gf_f32_fourier + c) * pixels_per_image + local] *
                        fft_scale;
        row[c] *= fmaf(v * inv, scale[c], offset[c]);
    }
}

extern "C" __global__ void gfisrv2_f32_residual_rms(float *state, float *norm, const float *projected,
                                                    const float *gamma, const float *scale, const float *offset,
                                                    int total_pixels, int do_norm) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total_pixels)
        return;
    const long long base = static_cast<long long>(p) * 48;
    float sum = 0.0f;
    for (int c = 0; c < 48; ++c) {
        const float value = fmaf(gf_f32_silu(projected[base + c]), gamma[c], state[base + c]);
        state[base + c] = value;
        if (do_norm)
            sum = fmaf(value, value, sum);
    }
    if (!do_norm)
        return;
    const float inv = 1.0f / (sqrtf(sum) * 0.14433756729740644f + 1e-6f);
    for (int c = 0; c < 48; ++c)
        norm[base + c] = fmaf(state[base + c] * inv, scale[c], offset[c]);
}

extern "C" __global__ void gfisrv2_f32_silu_inplace(float *values, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        values[i] = gf_f32_silu(values[i]);
}

extern "C" __global__ void gfisrv2_f32_tail_add(float *out, const float *tail_proj, const float *initial,
                                                int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = tail_proj[i] + initial[i];
}

extern "C" __global__ void gfisrv2_f32_shuffle_rgb(float *out, const float *in, int h, int w, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const int width = 4 * w, height = 4 * h;
    const int x = i % width, y = (i / width) % height, plane = i / (height * width);
    const int image = plane / 3, rgb = plane % 3;
    const int c = 16 * rgb + 4 * (y & 3) + (x & 3);
    const long long pix = (static_cast<long long>(image) * h + (y >> 2)) * w + (x >> 2);
    out[i] = in[pix * 48 + c];
}
