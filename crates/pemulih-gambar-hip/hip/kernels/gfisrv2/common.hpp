// GFISRv2 HIP pointwise, spectral, and depthwise kernels for half-storage modes.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace gfisrv2 {

constexpr int channels = 48;
constexpr int hidden = 128;
constexpr int fourier = 30;
constexpr int band = 6;
constexpr int frequency_lanes = 64;

__device__ __forceinline__ float silu(float value) {
    return value / (1.0f + __expf(-value));
}

__device__ __forceinline__ float gelu(float value) {
    return 0.5f * value * (1.0f + erff(value * 0.70710678118654752440f));
}

__device__ __forceinline__ float oct_sum(float value) {
    value += __shfl_xor(value, 1, 8);
    value += __shfl_xor(value, 2, 8);
    value += __shfl_xor(value, 4, 8);
    return value;
}

__device__ __forceinline__ float read_value(const half *p) { return __half2float(*p); }
__device__ __forceinline__ float read_value(const float *p) { return *p; }
__device__ __forceinline__ void write_value(half *p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ void write_value(float *p, float v) { *p = v; }

template <class T>
__device__ __forceinline__ void load_half2(const T *p, float &a, float &b) {
    if constexpr (sizeof(T) == 2) {
        const half2 h = *reinterpret_cast<const half2 *>(p);
        const float2 f = __half22float2(h);
        a = f.x;
        b = f.y;
    } else {
        a = p[0];
        b = p[1];
    }
}

template <class T>
__device__ __forceinline__ void store_half2(T *p, float a, float b) {
    if constexpr (sizeof(T) == 2) {
        *reinterpret_cast<half2 *>(p) = __floats2half2_rn(a, b);
    } else {
        p[0] = a;
        p[1] = b;
    }
}

__device__ __forceinline__ half2 half2_from_bits(unsigned int bits) {
    return __builtin_bit_cast(half2, bits);
}

} // namespace gfisrv2

extern "C" __global__ void gfisrv2_pack_rgb(half *out, const void *input, int h, int w, int total_pixels,
                                             int fp16) {
    const int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= total_pixels)
        return;
    const int hw = h * w;
    const int n = pix / hw, rem = pix % hw;
    const long long base = static_cast<long long>(n) * 3 * hw + rem;
    const float r = fp16 ? __half2float(static_cast<const half *>(input)[base])
                         : static_cast<const float *>(input)[base];
    const float g = fp16 ? __half2float(static_cast<const half *>(input)[base + hw])
                         : static_cast<const float *>(input)[base + hw];
    const float b = fp16 ? __half2float(static_cast<const half *>(input)[base + 2 * hw])
                         : static_cast<const float *>(input)[base + 2 * hw];
    half2 *dst = reinterpret_cast<half2 *>(out + static_cast<long long>(pix) * 8);
    dst[0] = __floats2half2_rn(r, g);
    dst[1] = __floats2half2_rn(b, 0.0f);
    dst[2] = __floats2half2_rn(0.0f, 0.0f);
    dst[3] = __floats2half2_rn(0.0f, 0.0f);
}

extern "C" __global__ void gfisrv2_input_bias_rms(void *state, void *initial, half *norm, const half *projected,
                                                   const float *bias, const float *scale, const float *offset,
                                                   int pixels, int fp16) {
    using namespace gfisrv2;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int pix = tid >> 3, l8 = tid & 7;
    const bool active = pix < pixels;
    const long long base = static_cast<long long>(pix) * 48;
    float v[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float sq = 0.0f;
    if (active) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int c = k * 16 + 2 * l8;
            const half2 p_raw = *reinterpret_cast<const half2 *>(projected + base + c);
            const float2 p = __half22float2(p_raw);
            const float x0 = p.x + bias[c], x1 = p.y + bias[c + 1];
            if (fp16) {
                const half2 h = __floats2half2_rn(x0, x1);
                *reinterpret_cast<half2 *>(static_cast<half *>(initial) + base + c) = h;
                *reinterpret_cast<half2 *>(static_cast<half *>(state) + base + c) = h;
                const float2 r = __half22float2(h);
                v[2 * k] = r.x;
                v[2 * k + 1] = r.y;
            } else {
                const float2 f = make_float2(x0, x1);
                *reinterpret_cast<float2 *>(static_cast<float *>(initial) + base + c) = f;
                *reinterpret_cast<float2 *>(static_cast<float *>(state) + base + c) = f;
                v[2 * k] = x0;
                v[2 * k + 1] = x1;
            }
            sq = fmaf(v[2 * k], v[2 * k], sq);
            sq = fmaf(v[2 * k + 1], v[2 * k + 1], sq);
        }
    }
    const float inv = 1.0f / (sqrtf(oct_sum(sq)) * 0.14433756729740644f + 1e-6f);
    if (!active)
        return;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int c = k * 16 + 2 * l8;
        *reinterpret_cast<half2 *>(norm + base + c) =
            __floats2half2_rn(fmaf(v[2 * k] * inv, scale[c], offset[c]),
                              fmaf(v[2 * k + 1] * inv, scale[c + 1], offset[c + 1]));
    }
}

extern "C" __global__ void gfisrv2_residual_rms(void *state, half *norm, const half *projected, const float *bias,
                                                 const float *gamma, const float *scale, const float *offset,
                                                 int pixels, int fp16, int do_norm, int write_half) {
    using namespace gfisrv2;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int pix = tid >> 3, l8 = tid & 7;
    const bool active = pix < pixels;
    const long long base = static_cast<long long>(pix) * 48;
    float v[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float sq = 0.0f;
    if (active) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int c = k * 16 + 2 * l8;
            const float2 p = __half22float2(*reinterpret_cast<const half2 *>(projected + base + c));
            if (fp16) {
                const float2 s =
                    __half22float2(*reinterpret_cast<const half2 *>(static_cast<half *>(state) + base + c));
                const half2 h = __floats2half2_rn(fmaf(silu(p.x + bias[c]), gamma[c], s.x),
                                                  fmaf(silu(p.y + bias[c + 1]), gamma[c + 1], s.y));
                *reinterpret_cast<half2 *>(static_cast<half *>(state) + base + c) = h;
                const float2 r = __half22float2(h);
                v[2 * k] = r.x;
                v[2 * k + 1] = r.y;
            } else {
                const float2 s =
                    *reinterpret_cast<const float2 *>(static_cast<float *>(state) + base + c);
                const float x0 = fmaf(silu(p.x + bias[c]), gamma[c], s.x);
                const float x1 = fmaf(silu(p.y + bias[c + 1]), gamma[c + 1], s.y);
                *reinterpret_cast<float2 *>(static_cast<float *>(state) + base + c) = make_float2(x0, x1);
                if (write_half)
                    *reinterpret_cast<half2 *>(norm + base + c) = __floats2half2_rn(x0, x1);
                v[2 * k] = x0;
                v[2 * k + 1] = x1;
            }
            if (do_norm) {
                sq = fmaf(v[2 * k], v[2 * k], sq);
                sq = fmaf(v[2 * k + 1], v[2 * k + 1], sq);
            }
        }
    }
    if (!do_norm)
        return;
    const float inv = 1.0f / (sqrtf(oct_sum(sq)) * 0.14433756729740644f + 1e-6f);
    if (!active)
        return;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int c = k * 16 + 2 * l8;
        *reinterpret_cast<half2 *>(norm + base + c) =
            __floats2half2_rn(fmaf(v[2 * k] * inv, scale[c], offset[c]),
                              fmaf(v[2 * k + 1] * inv, scale[c + 1], offset[c + 1]));
    }
}

// Scalar/fallback split of a full 256-channel expansion into the canonical
// gated buffer, FP32 planar Fourier input, and compact branch value buffer.
extern "C" __global__ void gfisrv2_expand_split(half *gated, float *fft_buf, half *branch_val,
                                                 const half *projected, const float *expand_bias,
                                                 int pixels_per_image, int total_pixels) {
    namespace g = gfisrv2;
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(total_pixels) * 16;
    if (idx >= total)
        return;
    const int pixel = static_cast<int>(idx >> 4);
    const int base_ch = static_cast<int>(idx & 15) * 8;
    const long long src = static_cast<long long>(pixel) * 256;
    const int image = pixel / pixels_per_image;
    const int local = pixel % pixels_per_image;
    uint4 packed;
    half2 *hp = reinterpret_cast<half2 *>(&packed);
    float out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = base_ch + j;
        const float gate = __half2float(projected[src + c]) + expand_bias[c];
        const float val = __half2float(projected[src + 128 + c]) + expand_bias[128 + c];
        const float gv = g::silu(gate);
        out[j] = c < 80 ? gv * val : gv;
        if (c >= 80 && c < 110) {
            fft_buf[(static_cast<long long>(image) * g::fourier + (c - 80)) * pixels_per_image + local] = val;
        } else if (c >= 110) {
            const int type = (c - 110) / 6, bch = (c - 110) % 6;
            branch_val[(static_cast<long long>(type) * total_pixels + pixel) * 8 + bch] =
                __float2half_rn(val);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
        hp[j] = __floats2half2_rn(out[2 * j], out[2 * j + 1]);
    *reinterpret_cast<uint4 *>(gated + static_cast<long long>(pixel) * 128 + base_ch) = packed;
}

__device__ __forceinline__ void gfisrv2_branch_load_band(float *tile_val, const half *branch_val, int h, int w,
                                                         int total_pixels, int image, int x0, int y0, int type,
                                                         int rx, int ry, int tid) {
    const int sw = 16 + 2 * rx, sh = 16 + 2 * ry, total = sw * sh;
    const half *plane = branch_val + static_cast<long long>(type) * total_pixels * 8;
    for (int idx = tid; idx < total; idx += 256) {
        const int sy = idx / sw, sx = idx % sw;
        const int py = y0 - ry + sy, px = x0 - rx + sx;
        float *dst = tile_val + idx * 6;
        if (py >= 0 && py < h && px >= 0 && px < w) {
            const long long sp = (static_cast<long long>(image) * h + py) * w + px;
            const uint4 raw = *reinterpret_cast<const uint4 *>(plane + sp * 8);
            const half2 *p = reinterpret_cast<const half2 *>(&raw);
            const float2 f0 = __half22float2(p[0]), f1 = __half22float2(p[1]), f2 = __half22float2(p[2]);
            dst[0] = f0.x;
            dst[1] = f0.y;
            dst[2] = f1.x;
            dst[3] = f1.y;
            dst[4] = f2.x;
            dst[5] = f2.y;
        } else {
            dst[0] = dst[1] = dst[2] = dst[3] = dst[4] = dst[5] = 0.0f;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void gfisrv2_branch_apply_gate(const half *gated, int h, int w, int image, int y, int x,
                                                           int type, const float (&acc)[6], const float *dw_bias,
                                                           half2 (&out_h)[3]) {
    const long long out_pix = (static_cast<long long>(image) * h + y) * w + x;
    const int g_off = 110 + 6 * type;
    const half *gp = gated + out_pix * 128 + g_off;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float2 gf = __half22float2(*reinterpret_cast<const half2 *>(gp + 2 * k));
        out_h[k] = __floats2half2_rn(gf.x * (acc[2 * k] + dw_bias[2 * k]),
                                     gf.y * (acc[2 * k + 1] + dw_bias[2 * k + 1]));
    }
}

extern "C" __global__ void gfisrv2_branch_dw(half *gated, const half *branch_val, const float *square,
                                              const float *square_bias, const float *row, const float *row_bias,
                                              const float *col, const float *col_bias, int h, int w,
                                              int total_pixels, int tiles_x, int tiles_y) {
    __shared__ float tile_val[26 * 16 * 6];
    const int tid = threadIdx.x, lx = tid & 15, ly = tid >> 4;
    const int tile = blockIdx.x;
    const int tx = tile % tiles_x, ty = (tile / tiles_x) % tiles_y;
    const int image = tile / (tiles_x * tiles_y);
    const int x0 = tx * 16, y0 = ty * 16;
    const int y = y0 + ly, x = x0 + lx;
    const bool valid_out = (y < h && x < w);
    half2 r0[3], r1[3], r2[3];

    gfisrv2_branch_load_band(tile_val, branch_val, h, w, total_pixels, image, x0, y0, 0, 1, 1, tid);
    if (valid_out) {
        float acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ky = 0; ky < 3; ++ky)
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const float *sp = tile_val + ((ly + ky) * 18 + (lx + kx)) * 6;
                const int tap = ky * 3 + kx;
#pragma unroll
                for (int c = 0; c < 6; ++c)
                    acc[c] = fmaf(square[c * 9 + tap], sp[c], acc[c]);
            }
        gfisrv2_branch_apply_gate(gated, h, w, image, y, x, 0, acc, square_bias, r0);
    }
    __syncthreads();

    gfisrv2_branch_load_band(tile_val, branch_val, h, w, total_pixels, image, x0, y0, 1, 5, 0, tid);
    if (valid_out) {
        float acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kx = 0; kx < 11; ++kx) {
            const float *sp = tile_val + (ly * 26 + (lx + kx)) * 6;
#pragma unroll
            for (int c = 0; c < 6; ++c)
                acc[c] = fmaf(row[c * 11 + kx], sp[c], acc[c]);
        }
        gfisrv2_branch_apply_gate(gated, h, w, image, y, x, 1, acc, row_bias, r1);
    }
    __syncthreads();

    gfisrv2_branch_load_band(tile_val, branch_val, h, w, total_pixels, image, x0, y0, 2, 0, 5, tid);
    if (valid_out) {
        float acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ky = 0; ky < 11; ++ky) {
            const float *sp = tile_val + ((ly + ky) * 16 + lx) * 6;
#pragma unroll
            for (int c = 0; c < 6; ++c)
                acc[c] = fmaf(col[c * 11 + ky], sp[c], acc[c]);
        }
        gfisrv2_branch_apply_gate(gated, h, w, image, y, x, 2, acc, col_bias, r2);

        const long long out_pix = (static_cast<long long>(image) * h + y) * w + x;
        half *dst = gated + out_pix * 128 + 110;
        *reinterpret_cast<half2 *>(dst + 0) = r0[0];
        uint4 v0, v1;
        half2 *p0 = reinterpret_cast<half2 *>(&v0);
        half2 *p1 = reinterpret_cast<half2 *>(&v1);
        p0[0] = r0[1];
        p0[1] = r0[2];
        p0[2] = r1[0];
        p0[3] = r1[1];
        p1[0] = r1[2];
        p1[1] = r2[0];
        p1[2] = r2[1];
        p1[3] = r2[2];
        *reinterpret_cast<uint4 *>(dst + 2) = v0;
        *reinterpret_cast<uint4 *>(dst + 10) = v1;
    }
}

template <class OutT>
__device__ void pack_rms_fft_impl(OutT *out, const float2 *spectrum, const float *scale, const float *offset,
                                  int bins, int tiles_per_image, float fft_scale) {
    namespace g = gfisrv2;
    __shared__ float smem[32][65];
    const int tile = blockIdx.x;
    const int image = tile / tiles_per_image, t_local = tile % tiles_per_image;
    const int bin0 = t_local * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bin_r = bin0 + lane;
    if (bin_r < bins) {
        for (int c = warp; c < g::fourier; c += 8) {
            const float2 pair = spectrum[(static_cast<long long>(image) * g::fourier + c) * bins + bin_r];
            smem[lane][c] = pair.x * fft_scale;
            smem[lane][30 + c] = pair.y * fft_scale;
        }
    }
    __syncthreads();

    const int p = tid >> 3, l8 = tid & 7;
    const int bin_w = bin0 + p;
    const bool valid = bin_w < bins;
    const int c0 = 8 * l8;
    float vals[8];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = c0 + j;
        if (valid && c < 60) {
            const float v = smem[p][c];
            vals[j] = v;
            sq = fmaf(v, v, sq);
        } else {
            vals[j] = 0.0f;
        }
    }
    const float inv = 1.0f / (sqrtf(g::oct_sum(sq)) * 0.12909944487358055f + 1e-6f);
    if (!valid)
        return;
    OutT *dst = out + (static_cast<long long>(image) * bins + bin_w) * 64 + c0;
    if constexpr (sizeof(OutT) == 2) {
        uint4 packed;
        half2 *h2 = reinterpret_cast<half2 *>(&packed);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ca = c0 + 2 * j, cb = ca + 1;
            const float ra = ca < 60 ? fmaf(vals[2 * j] * inv, scale[ca], offset[ca]) : 0.0f;
            const float rb = cb < 60 ? fmaf(vals[2 * j + 1] * inv, scale[cb], offset[cb]) : 0.0f;
            h2[j] = __floats2half2_rn(ra, rb);
        }
        *reinterpret_cast<uint4 *>(dst) = packed;
    } else {
        float out_v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = c0 + j;
            out_v[j] = c < 60 ? fmaf(vals[j] * inv, scale[c], offset[c]) : 0.0f;
        }
        *reinterpret_cast<float4 *>(dst) = make_float4(out_v[0], out_v[1], out_v[2], out_v[3]);
        *reinterpret_cast<float4 *>(dst + 4) = make_float4(out_v[4], out_v[5], out_v[6], out_v[7]);
    }
}

extern "C" __global__ void gfisrv2_pack_rms_fft_f16(half *out, const float2 *spectrum, const float *scale,
                                                     const float *offset, int bins, int tiles_per_image,
                                                     float fft_scale) {
    pack_rms_fft_impl(out, spectrum, scale, offset, bins, tiles_per_image, fft_scale);
}

extern "C" __global__ void gfisrv2_pack_rms_fft_f32(float *out, const float2 *spectrum, const float *scale,
                                                     const float *offset, int bins, int tiles_per_image,
                                                     float fft_scale) {
    pack_rms_fft_impl(out, spectrum, scale, offset, bins, tiles_per_image, fft_scale);
}

template <class T>
__device__ void spectral_dw_res_impl(T *out, const T *in, const float *weight, const float *bias, int h, int w,
                                     int batch) {
    const int total = batch * h * w * 64;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total)
        return;
    const int c = tid & 63;
    const int pixel = tid >> 6;
    T *dst = out + static_cast<long long>(pixel) * 64 + c;
    if (c >= 60) {
        gfisrv2::write_value(dst, 0.0f);
        return;
    }
    const int image = pixel / (h * w), rem = pixel % (h * w);
    const int y = rem / w, x = rem % w;
    float acc = bias[c];
#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        const int yy = y + ky - 1;
        if (yy < 0 || yy >= h)
            continue;
#pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int xx = x + kx - 1;
            if (xx < 0 || xx >= w)
                continue;
            const int tap = ky * 3 + kx;
            const T *sp = in + (static_cast<long long>((image * h + yy) * w + xx)) * 64 + c;
            acc = fmaf(weight[c * 9 + tap], gfisrv2::read_value(sp), acc);
        }
    }
    const T *center = in + (static_cast<long long>(image * h + y) * w + x) * 64 + c;
    gfisrv2::write_value(dst, acc + gfisrv2::read_value(center));
}

extern "C" __global__ void gfisrv2_spectral_dw_f16(half *out, const half *in, const float *weight,
                                                    const float *bias, int h, int w, int batch) {
    spectral_dw_res_impl(out, in, weight, bias, h, w, batch);
}

extern "C" __global__ void gfisrv2_spectral_dw_f32(float *out, const float *in, const float *weight,
                                                    const float *bias, int h, int w, int batch) {
    spectral_dw_res_impl(out, in, weight, bias, h, w, batch);
}

__device__ void spectral_proj_f32_body(float2 *spectrum, const float *in, const float *weight, const float *bias,
                                       int bins, int tiles_per_image) {
    namespace g = gfisrv2;
    __shared__ __align__(16) float smem[60 * 64 * 2];
    float *smem_w = smem;
    float *smem_a = smem + 60 * 64;
    const int tid = threadIdx.x;
    const int tile = blockIdx.x;
    const int image = tile / tiles_per_image, t_local = tile % tiles_per_image;
    const int bin0 = t_local * 64;

    for (int idx = tid; idx < 60 * 64; idx += 128) {
        const int o = idx >> 6, kc = idx & 63;
        if (kc < 60)
            smem_w[kc * 64 + o] = weight[o * 64 + kc];
    }
    for (int idx = tid; idx < 60 * 4; idx += 128)
        smem_w[(idx >> 2) * 64 + 60 + (idx & 3)] = 0.0f;
    for (int idx = tid; idx < 64 * 60; idx += 128) {
        const int p = idx / 60, kc = idx % 60;
        const int bin = bin0 + p;
        smem_a[kc * 64 + p] =
            bin < bins ? in[(static_cast<long long>(image) * bins + bin) * 64 + kc] : 0.0f;
    }
    __syncthreads();

    const int py = tid >> 3, cx = tid & 7;
    const int p0 = py * 4, c0 = cx * 8;
    float acc[4][8];
    float b_reg[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        b_reg[j] = (c0 + j < 60) ? bias[c0 + j] : 0.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[m][j] = b_reg[j];

    for (int kc = 0; kc < 60; ++kc) {
        const float4 av = *reinterpret_cast<const float4 *>(smem_a + kc * 64 + p0);
        const float4 w0 = *reinterpret_cast<const float4 *>(smem_w + kc * 64 + c0);
        const float4 w1 = *reinterpret_cast<const float4 *>(smem_w + kc * 64 + c0 + 4);
        const float a[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            acc[m][0] = fmaf(a[m], w0.x, acc[m][0]);
            acc[m][1] = fmaf(a[m], w0.y, acc[m][1]);
            acc[m][2] = fmaf(a[m], w0.z, acc[m][2]);
            acc[m][3] = fmaf(a[m], w0.w, acc[m][3]);
            acc[m][4] = fmaf(a[m], w1.x, acc[m][4]);
            acc[m][5] = fmaf(a[m], w1.y, acc[m][5]);
            acc[m][6] = fmaf(a[m], w1.z, acc[m][6]);
            acc[m][7] = fmaf(a[m], w1.w, acc[m][7]);
        }
    }
    float2 pairs[4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            if (4 * cx + pair < 30)
                pairs[m][pair] = make_float2(g::gelu(acc[m][2 * pair]), g::gelu(acc[m][2 * pair + 1]));
        }
    __syncthreads();
    float2 *smem_out = reinterpret_cast<float2 *>(smem);
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int k = 4 * cx + pair;
            if (k < 30)
                smem_out[k * 65 + p0 + m] = pairs[m][pair];
        }
    __syncthreads();
    const int p = tid & 63, half_idx = tid >> 6;
    const int bin_w = bin0 + p;
    if (bin_w < bins) {
        for (int k = half_idx; k < 30; k += 2)
            spectrum[(static_cast<long long>(image) * 30 + k) * bins + bin_w] = smem_out[k * 65 + p];
    }
}

extern "C" __global__ void gfisrv2_spectral_proj_unpack_f32(float2 *spectrum, const float *in, const float *weight,
                                                             const float *bias, int bins, int tiles_per_image) {
    spectral_proj_f32_body(spectrum, in, weight, bias, bins, tiles_per_image);
}

extern "C" __global__ void gfisrv2_scale_post_rms_gate(half *gated, const float *fft_out, const float *scale,
                                                        const float *offset, int pixels_per_image,
                                                        int tiles_per_image, float fft_scale) {
    namespace g = gfisrv2;
    __shared__ float smem[32][33];
    const int tile = blockIdx.x;
    const int image = tile / tiles_per_image, t_local = tile % tiles_per_image;
    const int pix0 = t_local * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int pix_r = pix0 + lane;
    if (pix_r < pixels_per_image) {
        for (int c = warp; c < g::fourier; c += 8)
            smem[lane][c] = fft_out[(static_cast<long long>(image) * g::fourier + c) * pixels_per_image + pix_r] *
                            fft_scale;
    }
    __syncthreads();

    const int p = tid >> 3, l8 = tid & 7;
    const int pix_local = pix0 + p;
    const bool valid = pix_local < pixels_per_image;
    const int c0 = 4 * l8;
    float vals[4];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = c0 + j;
        if (valid && c < 30) {
            const float v = smem[p][c];
            vals[j] = v;
            sq = fmaf(v, v, sq);
        } else {
            vals[j] = 0.0f;
        }
    }
    const float inv = 1.0f / (sqrtf(g::oct_sum(sq)) * 0.18257418583505536f + 1e-6f);
    if (!valid)
        return;
    const long long global_pix = static_cast<long long>(image) * pixels_per_image + pix_local;
    half *gp = gated + global_pix * 128 + 80 + c0;
    if (c0 + 4 <= 30) {
        const float2 g01 = __half22float2(*reinterpret_cast<const half2 *>(gp));
        const float2 g23 = __half22float2(*reinterpret_cast<const half2 *>(gp + 2));
        uint2 packed;
        half2 *h2 = reinterpret_cast<half2 *>(&packed);
        h2[0] = __floats2half2_rn(
            g01.x * fmaf(vals[0] * inv, scale[c0 + 0], offset[c0 + 0]),
            g01.y * fmaf(vals[1] * inv, scale[c0 + 1], offset[c0 + 1]));
        h2[1] = __floats2half2_rn(
            g23.x * fmaf(vals[2] * inv, scale[c0 + 2], offset[c0 + 2]),
            g23.y * fmaf(vals[3] * inv, scale[c0 + 3], offset[c0 + 3]));
        *reinterpret_cast<uint2 *>(gp) = packed;
    } else if (c0 < 30) {
        const float2 g01 = __half22float2(*reinterpret_cast<const half2 *>(gp));
        *reinterpret_cast<half2 *>(gp) = __floats2half2_rn(
            g01.x * fmaf(vals[0] * inv, scale[c0 + 0], offset[c0 + 0]),
            g01.y * fmaf(vals[1] * inv, scale[c0 + 1], offset[c0 + 1]));
    }
}

extern "C" __global__ void gfisrv2_bias_silu_96(half *values, const float *bias, int total_vec8) {
    namespace g = gfisrv2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec8)
        return;
    const int c0 = (idx % 12) * 8;
    uint4 raw = *reinterpret_cast<const uint4 *>(values + static_cast<long long>(idx) * 8);
    half2 *h2 = reinterpret_cast<half2 *>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        h2[j] = __floats2half2_rn(g::silu(f.x + bias[c0 + 2 * j]), g::silu(f.y + bias[c0 + 2 * j + 1]));
    }
    *reinterpret_cast<uint4 *>(values + static_cast<long long>(idx) * 8) = raw;
}

extern "C" __global__ void gfisrv2_tail_add(half *out_half, const half *tail_proj, const float *bias,
                                             const void *initial, int total_vec8, int initial_half) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec8)
        return;
    const int c0 = (idx % 6) * 8;
    uint4 raw = *reinterpret_cast<const uint4 *>(tail_proj + static_cast<long long>(idx) * 8);
    half2 *h2 = reinterpret_cast<half2 *>(&raw);
    if (initial_half) {
        const uint4 init_raw = *reinterpret_cast<const uint4 *>(static_cast<const half *>(initial) +
                                                                 static_cast<long long>(idx) * 8);
        const half2 *ih = reinterpret_cast<const half2 *>(&init_raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 t = __half22float2(h2[j]), i = __half22float2(ih[j]);
            h2[j] = __floats2half2_rn(t.x + bias[c0 + 2 * j] + i.x, t.y + bias[c0 + 2 * j + 1] + i.y);
        }
    } else {
        const float4 i0 = *reinterpret_cast<const float4 *>(static_cast<const float *>(initial) +
                                                             static_cast<long long>(idx) * 8);
        const float4 i1 = *reinterpret_cast<const float4 *>(static_cast<const float *>(initial) +
                                                             static_cast<long long>(idx) * 8 + 4);
        const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
        const float2 f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
        h2[0] = __floats2half2_rn(f0.x + bias[c0 + 0] + i0.x, f0.y + bias[c0 + 1] + i0.y);
        h2[1] = __floats2half2_rn(f1.x + bias[c0 + 2] + i0.z, f1.y + bias[c0 + 3] + i0.w);
        h2[2] = __floats2half2_rn(f2.x + bias[c0 + 4] + i1.x, f2.y + bias[c0 + 5] + i1.y);
        h2[3] = __floats2half2_rn(f3.x + bias[c0 + 6] + i1.z, f3.y + bias[c0 + 7] + i1.w);
    }
    *reinterpret_cast<uint4 *>(out_half + static_cast<long long>(idx) * 8) = raw;
}

extern "C" __global__ void gfisrv2_bias_shuffle_rgb(void *out, const half *in, const float *bias, int h, int w,
                                                     int total, int out_half) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const int width = 4 * w, height = 4 * h;
    const int x = i % width, y = (i / width) % height, plane = i / (height * width);
    const int image = plane / 3, rgb = plane % 3;
    const int c = 16 * rgb + 4 * (y & 3) + (x & 3);
    const long long pix = (static_cast<long long>(image) * h + (y >> 2)) * w + (x >> 2);
    const float value = __half2float(in[pix * 48 + c]) + bias[c];
    if (out_half)
        static_cast<half *>(out)[i] = __float2half_rn(value);
    else
        static_cast<float *>(out)[i] = value;
}
