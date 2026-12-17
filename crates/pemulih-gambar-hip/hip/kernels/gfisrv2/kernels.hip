// GFISRv2 HIP WMMA kernels (RDNA3/RDNA4) plus shared pointwise kernels.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "../../common/wmma.hpp"
#include "common.hpp"

namespace {

using pgrt_wmma::Float8;
using pgrt_wmma::Operand;

template <int OutTiles>
__device__ void conv3_impl(half *output, const half *input, const half *weight, int h, int w, int cin, int cout,
                           int batch) {
    const int lane = threadIdx.x % 32;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int sites = batch * h * w;
    if (tile * 16 >= sites)
        return;
    const int pixel = tile * 16 + p;
    const int ix = pixel % w, iy = (pixel / w) % h;
    const bool pixel_valid = pixel < sites;
    const int base = blockIdx.y * (OutTiles * 16);
    Float8 accum[OutTiles]{};
#pragma unroll 1
    for (int dy = 0; dy < 3; ++dy) {
#pragma unroll 1
        for (int dx = 0; dx < 3; ++dx) {
            const int tap = dy * 3 + dx;
            const int sy = iy + dy - 1, sx = ix + dx - 1;
            const bool valid = pixel_valid && sy >= 0 && sy < h && sx >= 0 && sx < w;
            const int source = pixel + (dy - 1) * w + dx - 1;
            for (int k0 = 0; k0 < cin; k0 += 16) {
                const int k = k0 + k_start;
                const int remaining = cin - k;
                const Operand b = valid && remaining > 0
                                      ? pgrt_wmma::load(input + static_cast<long long>(source) * cin + k, remaining)
                                      : Operand{};
#pragma unroll
                for (int oi = 0; oi < OutTiles; ++oi) {
                    const int oc = base + oi * 16 + p;
                    const Operand a =
                        oc < cout && remaining > 0
                            ? pgrt_wmma::load(weight + (static_cast<long long>(oc) * 9 + tap) * cin + k, remaining)
                            : Operand{};
                    accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
                }
            }
        }
    }
    if (pixel >= sites)
        return;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = base + oi * 16 + lane / 16 * 8;
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (oc >= cout)
            continue;
        *reinterpret_cast<uint4 *>(output + static_cast<long long>(pixel) * cout + oc) =
            __builtin_bit_cast(uint4, __builtin_convertvector(accum[oi], pgrt_wmma::Half8));
    }
}

} // namespace

#define GFISRV2_CONV3(N)                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) gfisrv2_conv3_h_##N(half *output, const half *input, const half *weight, int h, \
                                                    int w, int cin, int cout, int batch) {                    \
        conv3_impl<N>(output, input, weight, h, w, cin, cout, batch);                                      \
    }
GFISRV2_CONV3(3)
GFISRV2_CONV3(4)
GFISRV2_CONV3(6)
GFISRV2_CONV3(8)
#undef GFISRV2_CONV3

extern "C" __global__ void __launch_bounds__(128) gfisrv2_expand3_h(half *gated, float *fft_buf, half *branch_val, const half *input,
                                              const half *weight, const float *bias, int h, int w,
                                              int pixels_per_image, int total_pixels) {
    constexpr int row_stride = 56;
    __shared__ __align__(16) half w_smem[8 * 16 * row_stride];
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int tile = (blockIdx.x * blockDim.x + tid) / 32;
    const int pixel = tile * 16 + p;
    const int ix = pixel % w, iy = (pixel / w) % h;
    const bool pixel_valid = pixel < total_pixels;
    const int base = blockIdx.y * 64;
    Float8 gate_acc[4]{}, val_acc[4]{};

#pragma unroll 1
    for (int dy = 0; dy < 3; ++dy) {
#pragma unroll 1
        for (int dx = 0; dx < 3; ++dx) {
            const int tap = dy * 3 + dx;
            constexpr int chunks = 48 / 8;
            for (int idx = tid; idx < 8 * 16 * chunks; idx += 128) {
                const int row = idx / chunks;
                const int chunk = idx % chunks;
                const int t = row >> 4;
                const int r = row & 15;
                const int oc = t < 4 ? base + t * 16 + r : 128 + base + (t - 4) * 16 + r;
                const uint4 value =
                    *reinterpret_cast<const uint4 *>(weight + (static_cast<long long>(oc) * 9 + tap) * 48 +
                                                     chunk * 8);
                *reinterpret_cast<uint4 *>(w_smem + row * row_stride + chunk * 8) = value;
            }
            __syncthreads();
            const int sy = iy + dy - 1, sx = ix + dx - 1;
            const bool valid = pixel_valid && sy >= 0 && sy < h && sx >= 0 && sx < w;
            const int source = pixel + (dy - 1) * w + dx - 1;
#pragma unroll
            for (int k0 = 0; k0 < 48; k0 += 16) {
                const int k = k0 + k_start;
                const int remaining = 48 - k;
                const Operand b = valid && remaining > 0
                                      ? pgrt_wmma::load(input + static_cast<long long>(source) * 48 + k, remaining)
                                      : Operand{};
#pragma unroll
                for (int oi = 0; oi < 4; ++oi) {
                    const Operand ag =
                        pgrt_wmma::load(w_smem + (oi * 16 + p) * row_stride + k, remaining);
                    const Operand av =
                        pgrt_wmma::load(w_smem + ((4 + oi) * 16 + p) * row_stride + k, remaining);
                    gate_acc[oi] = pgrt_wmma::mma(ag, b, gate_acc[oi]);
                    val_acc[oi] = pgrt_wmma::mma(av, b, val_acc[oi]);
                }
            }
            __syncthreads();
        }
    }
    if (pixel >= total_pixels)
        return;
    const int image = pixel / pixels_per_image;
    const int local = pixel - image * pixels_per_image;
#pragma unroll
    for (int oi = 0; oi < 4; ++oi) {
        gate_acc[oi] = pgrt_wmma::contiguous_rows(gate_acc[oi], lane);
        val_acc[oi] = pgrt_wmma::contiguous_rows(val_acc[oi], lane);
        const int base_ch = base + oi * 16 + lane / 16 * 8;
        uint4 packed;
        half2 *hp = reinterpret_cast<half2 *>(&packed);
        float out[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = base_ch + j;
            const float gv = gfisrv2::silu(gate_acc[oi][j] + bias[c]);
            const float vv = val_acc[oi][j] + bias[128 + c];
            out[j] = c < 80 ? gv * vv : gv;
            if (c >= 80 && c < 110) {
                fft_buf[(static_cast<long long>(image) * 30 + (c - 80)) * pixels_per_image + local] = vv;
            } else if (c >= 110) {
                const int type = (c - 110) / 6, bch = (c - 110) % 6;
                branch_val[(static_cast<long long>(type) * total_pixels + pixel) * 8 + bch] =
                    __float2half_rn(vv);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            hp[j] = __floats2half2_rn(out[2 * j], out[2 * j + 1]);
        *reinterpret_cast<uint4 *>(gated + static_cast<long long>(pixel) * 128 + base_ch) = packed;
    }
}

extern "C" __global__ void __launch_bounds__(128) gfisrv2_project3_h(void *state, half *norm, const half *input, const half *weight,
                                               const float *bias, const float *gamma, const float *scale,
                                               const float *offset, int h, int w, int batch, int fp16, int do_norm,
                                               int write_half) {
    constexpr int row_stride = 136;
    __shared__ __align__(16) half w_smem[3 * 16 * row_stride];
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int tile = (blockIdx.x * blockDim.x + tid) / 32;
    const int sites = batch * h * w;
    const int pixel = tile * 16 + p;
    const int ix = pixel % w, iy = (pixel / w) % h;
    const bool pixel_valid = pixel < sites;
    Float8 acc[3]{};

#pragma unroll 1
    for (int dy = 0; dy < 3; ++dy) {
#pragma unroll 1
        for (int dx = 0; dx < 3; ++dx) {
            const int tap = dy * 3 + dx;
            constexpr int chunks = 128 / 8;
            for (int idx = tid; idx < 3 * 16 * chunks; idx += 128) {
                const int row = idx / chunks;
                const int chunk = idx % chunks;
                const int t = row >> 4;
                const int r = row & 15;
                const int oc = t * 16 + r;
                const uint4 value =
                    *reinterpret_cast<const uint4 *>(weight + (static_cast<long long>(oc) * 9 + tap) * 128 +
                                                     chunk * 8);
                *reinterpret_cast<uint4 *>(w_smem + row * row_stride + chunk * 8) = value;
            }
            __syncthreads();
            const int sy = iy + dy - 1, sx = ix + dx - 1;
            const bool valid = pixel_valid && sy >= 0 && sy < h && sx >= 0 && sx < w;
            const int source = pixel + (dy - 1) * w + dx - 1;
#pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                const int k = k0 + k_start;
                const int remaining = 128 - k;
                const Operand b = valid && remaining > 0
                                      ? pgrt_wmma::load(input + static_cast<long long>(source) * 128 + k, remaining)
                                      : Operand{};
#pragma unroll
                for (int oi = 0; oi < 3; ++oi) {
                    const Operand a = pgrt_wmma::load(w_smem + (oi * 16 + p) * row_stride + k, remaining);
                    acc[oi] = pgrt_wmma::mma(a, b, acc[oi]);
                }
            }
            __syncthreads();
        }
    }
    const bool active = pixel < sites;
    const int safe_pixel = active ? pixel : 0;
    float v[3][8];
    float sq = 0.0f;
    half *state_h = static_cast<half *>(state);
    float *state_f = static_cast<float *>(state);
#pragma unroll
    for (int oi = 0; oi < 3; ++oi) {
        acc[oi] = pgrt_wmma::contiguous_rows(acc[oi], lane);
        const int base_ch = oi * 16 + lane / 16 * 8;
        const long long off = static_cast<long long>(safe_pixel) * 48 + base_ch;
        if (fp16) {
            uint4 s_raw{};
            if (active)
                s_raw = *reinterpret_cast<const uint4 *>(state_h + off);
            const half2 *sh = reinterpret_cast<const half2 *>(&s_raw);
            uint4 out_raw;
            half2 *oh = reinterpret_cast<half2 *>(&out_raw);
            uint4 norm_raw;
            half2 *nh = reinterpret_cast<half2 *>(&norm_raw);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int c = base_ch + 2 * pair;
                const float2 s = __half22float2(sh[pair]);
                const float a0 = gfisrv2::silu(acc[oi][2 * pair] + bias[c]);
                const float a1 = gfisrv2::silu(acc[oi][2 * pair + 1] + bias[c + 1]);
                const float y0 = fmaf(a0, gamma[c], s.x);
                const float y1 = fmaf(a1, gamma[c + 1], s.y);
                const half2 h2 = __floats2half2_rn(y0, y1);
                oh[pair] = h2;
                const float2 r = __half22float2(h2);
                v[oi][2 * pair] = r.x;
                v[oi][2 * pair + 1] = r.y;
                if (write_half)
                    nh[pair] = h2;
            }
            if (active) {
                *reinterpret_cast<uint4 *>(state_h + off) = out_raw;
                if (write_half)
                    *reinterpret_cast<uint4 *>(norm + off) = norm_raw;
            }
        } else {
            float s[8] = {};
            if (active) {
                const float4 s0 = *reinterpret_cast<const float4 *>(state_f + off);
                const float4 s1 = *reinterpret_cast<const float4 *>(state_f + off + 4);
                s[0] = s0.x;
                s[1] = s0.y;
                s[2] = s0.z;
                s[3] = s0.w;
                s[4] = s1.x;
                s[5] = s1.y;
                s[6] = s1.z;
                s[7] = s1.w;
            }
            float u[8];
            uint4 norm_raw;
            half2 *nh = reinterpret_cast<half2 *>(&norm_raw);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int c = base_ch + 2 * pair;
                const float a0 = gfisrv2::silu(acc[oi][2 * pair] + bias[c]);
                const float a1 = gfisrv2::silu(acc[oi][2 * pair + 1] + bias[c + 1]);
                u[2 * pair] = fmaf(a0, gamma[c], s[2 * pair]);
                u[2 * pair + 1] = fmaf(a1, gamma[c + 1], s[2 * pair + 1]);
                if (write_half)
                    nh[pair] = __floats2half2_rn(u[2 * pair], u[2 * pair + 1]);
                v[oi][2 * pair] = u[2 * pair];
                v[oi][2 * pair + 1] = u[2 * pair + 1];
            }
            if (active) {
                *reinterpret_cast<float4 *>(state_f + off) = make_float4(u[0], u[1], u[2], u[3]);
                *reinterpret_cast<float4 *>(state_f + off + 4) = make_float4(u[4], u[5], u[6], u[7]);
                if (write_half)
                    *reinterpret_cast<uint4 *>(norm + off) = norm_raw;
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
            sq = fmaf(v[oi][j], v[oi][j], sq);
    }
    sq += __shfl_xor(sq, 16);
    if (!do_norm)
        return;
    const float inv = 1.0f / (sqrtf(sq) * 0.14433756729740644f + 1e-6f);
    if (!active)
        return;
#pragma unroll
    for (int oi = 0; oi < 3; ++oi) {
        const int base_ch = oi * 16 + lane / 16 * 8;
        uint4 out_raw;
        half2 *oh = reinterpret_cast<half2 *>(&out_raw);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int c = base_ch + 2 * pair;
            const float n0 = fmaf(v[oi][2 * pair] * inv, scale[c], offset[c]);
            const float n1 = fmaf(v[oi][2 * pair + 1] * inv, scale[c + 1], offset[c + 1]);
            oh[pair] = __floats2half2_rn(n0, n1);
        }
        *reinterpret_cast<uint4 *>(norm + static_cast<long long>(pixel) * 48 + base_ch) = out_raw;
    }
}

extern "C" __global__ void __launch_bounds__(128) gfisrv2_spectral_proj_unpack_f16(float2 *spectrum, const half *in, const half *weight,
                                                             const float *bias, int bins, int tiles_per_image,
                                                             int batch) {
    using namespace gfisrv2;
    (void)batch;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int tile = blockIdx.x;
    const int image = tile / tiles_per_image, t_local = tile % tiles_per_image;
    const int bin0 = t_local * 64;
    const int p = lane % 16;
    const int bin_w = bin0 + warp * 16 + p;
    const bool valid = bin_w < bins;
    const int k_half = pgrt_wmma::operand_start(lane);
    Float8 accum[4]{};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int k = ks * 16 + k_half;
        const int remaining = 64 - k;
        const Operand b =
            valid ? pgrt_wmma::load(in + (static_cast<long long>(image) * bins + bin_w) * 64 + k, remaining)
                  : Operand{};
#pragma unroll
        for (int oi = 0; oi < 4; ++oi) {
            const int oc = oi * 16 + p;
            const Operand a = pgrt_wmma::load(weight + static_cast<long long>(oc) * 64 + k, remaining);
            accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
        }
    }
#pragma unroll
    for (int oi = 0; oi < 4; ++oi) {
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        const int base_ch = oi * 16 + lane / 16 * 8;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int kpair = (base_ch >> 1) + pair;
            if (kpair < 30 && valid) {
                const int c = 2 * kpair;
                const float re = gelu(accum[oi][2 * pair] + bias[c]);
                const float im = gelu(accum[oi][2 * pair + 1] + bias[c + 1]);
                spectrum[(static_cast<long long>(image) * 30 + kpair) * bins + bin_w] = make_float2(re, im);
            }
        }
    }
}

#include "../../tiling/kernels.hip"
#include "fp32.hip"
