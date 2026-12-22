#include "../../common/tensor_core.cuh"
#include <cuda_fp16.h>

// Half-precision Q, K and V, like the two SGFN halves, are separate [tokens][192]
// planes. Every consumer then overwrites planes that are already dead: attention
// writes Q, the depthwise branch K, the SGFN halves Q and K, and the gate V.
// FP32 interleaves them per token, as cuBLASLt writes them.

// -----------------------------------------------------------------------------
// Small helpers
// -----------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float inf_f() { return __int_as_float(0x7f800000); }

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float gelu(float x) {
    const float x2 = fminf(x * x, 100.0f);
    const float arg = x * (0.797704294f + x2 * (0.0368194288f - 0.000320606758f * x2));
    return 0.5f * x * (1.0f + fast_tanh(arg));
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float2 load_pair(const __half* p) {
    return __half22float2(*reinterpret_cast<const __half2*>(p));
}
__device__ __forceinline__ float2 load_pair(const float* p) {
    return *reinterpret_cast<const float2*>(p);
}
__device__ __forceinline__ void store_pair(__half* p, float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    *reinterpret_cast<unsigned*>(p) = *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ void store_pair(float* p, float a, float b) {
    *reinterpret_cast<float2*>(p) = make_float2(a, b);
}

// Residual stream elements: FP32, or FP16 scaled by 1/64 to stay in range. The
// group convolution uses the same scale.
__device__ __forceinline__ float load_residual(const float* p) { return *p; }
__device__ __forceinline__ float load_residual(const __half* p) { return 64.0f * __half2float(*p); }
__device__ __forceinline__ void store_residual(float* p, float v) { *p = v; }
__device__ __forceinline__ void store_residual(__half* p, float v) { *p = __float2half_rn(v * (1.0f / 64.0f)); }

__device__ __forceinline__ void load_matrix_x4_trans(unsigned (&r)[4], const half* pointer) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(shared_address(pointer))
                 : "memory");
}

// -----------------------------------------------------------------------------
// Input / output staging
// -----------------------------------------------------------------------------

__device__ __forceinline__ void pack_input_impl(const float* in, __half* out, int n, int h, int w, bool input_half) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = h * w;
    const int total = n * count;
    if (idx >= total * 8) return;
    const int pixel = idx >> 3;
    const int c = idx & 7;
    const int batch = pixel / count;
    const int local = pixel - batch * count;
    float value = 0.0f;
    if (c < 3) {
        const size_t src = (size_t(batch) * 3 + c) * count + local;
        const float raw = input_half
            ? __half2float(reinterpret_cast<const __half*>(in)[src])
            : in[src];
        constexpr float mean[3] = {0.4488f, 0.4371f, 0.4040f};
        value = raw - mean[c];
    }
    out[idx] = __float2half_rn(value);
}

extern "C" __global__ void pack_input_f32(const float* in, __half* out, int n, int h, int w) {
    pack_input_impl(in, out, n, h, w, false);
}
extern "C" __global__ void pack_input_f16(const __half* in, __half* out, int n, int h, int w) {
    pack_input_impl(reinterpret_cast<const float*>(in), out, n, h, w, true);
}

extern "C" __global__ void pack_input_fp32(const float* in, float* out, int n, int h, int w) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = h * w;
    const int total = n * count;
    if (idx >= total * 8) return;
    const int pixel = idx >> 3;
    const int c = idx & 7;
    const int batch = pixel / count;
    const int local = pixel - batch * count;
    float value = 0.0f;
    if (c < 3) {
        constexpr float mean[3] = {0.4488f, 0.4371f, 0.4040f};
        value = in[(size_t(batch) * 3 + c) * count + local] - mean[c];
    }
    out[idx] = value;
}

// `count` pixels into the same pixels of three output channels, `plane` elements apart.
template<typename S, typename D>
__device__ __forceinline__ void unpack_impl(D* out, const S* raw, const float* bias, int plane, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    constexpr float mean[3] = {0.4488f, 0.4371f, 0.4040f};
    const S* px = raw + size_t(idx) * 8;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v;
        if constexpr (sizeof(S) == 2) v = __half2float(*reinterpret_cast<const __half*>(px + c));
        else v = *reinterpret_cast<const float*>(px + c);
        v += bias[c] + mean[c];
        const size_t dst = size_t(c) * plane + idx;
        if constexpr (sizeof(D) == 2) reinterpret_cast<__half*>(out)[dst] = __float2half_rn(v);
        else out[dst] = v;
    }
}

extern "C" __global__ void unpack_half_to_float(float* out, const __half* raw, const float* bias, int plane, int count) {
    unpack_impl<__half, float>(out, raw, bias, plane, count);
}
extern "C" __global__ void unpack_half_to_half(__half* out, const __half* raw, const float* bias, int plane, int count) {
    unpack_impl<__half, __half>(out, raw, bias, plane, count);
}
extern "C" __global__ void unpack_float_to_float(float* out, const float* raw, const float* bias, int plane, int count) {
    unpack_impl<float, float>(out, raw, bias, plane, count);
}

// -----------------------------------------------------------------------------
// LayerNorm kernels (head-slot layout, 180 valid of 192 slots)
// -----------------------------------------------------------------------------

template<typename S, typename R>
__device__ __forceinline__ void ln_init_impl(R* x, const S* fea, const float* bias, const float* gamma,
                                             const float* beta, int tokens) {
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (token >= tokens) return;
    float v[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        float f;
        if constexpr (sizeof(S) == 2) f = __half2float(reinterpret_cast<const __half*>(fea)[size_t(token) * 192 + slot]);
        else f = reinterpret_cast<const float*>(fea)[size_t(token) * 192 + slot];
        v[k] = (lane < 30) ? f + bias[slot] : 0.0f;
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) sum += v[k];
    const float mean = warp_sum(sum) / 180.0f;
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (lane < 30) {
            const float d = v[k] - mean;
            sq += d * d;
        }
    }
    const float inv = rsqrtf(warp_sum(sq) / 180.0f + 1e-5f);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        store_residual(x + size_t(token) * 192 + slot, (lane < 30) ? (v[k] - mean) * inv * gamma[slot] + beta[slot] : 0.0f);
    }
}

extern "C" __global__ void ln_init_half(float* x, const __half* fea, const float* bias, const float* gamma,
                                        const float* beta, int tokens) {
    ln_init_impl<__half>(x, fea, bias, gamma, beta, tokens);
}
extern "C" __global__ void ln_init_fp16(__half* x, const __half* fea, const float* bias, const float* gamma,
                                        const float* beta, int tokens) {
    ln_init_impl<__half>(x, fea, bias, gamma, beta, tokens);
}
extern "C" __global__ void ln_init_float(float* x, const float* fea, const float* bias, const float* gamma,
                                         const float* beta, int tokens) {
    ln_init_impl<float>(x, fea, bias, gamma, beta, tokens);
}

template<typename D, typename R>
__device__ __forceinline__ void ln_affine_impl(D* out, const R* x, const float* gamma, const float* beta, int tokens) {
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (token >= tokens) return;
    float v[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        v[k] = (lane < 30) ? load_residual(x + size_t(token) * 192 + slot) : 0.0f;
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) sum += v[k];
    const float mean = warp_sum(sum) / 180.0f;
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (lane < 30) {
            const float d = v[k] - mean;
            sq += d * d;
        }
    }
    const float inv = rsqrtf(warp_sum(sq) / 180.0f + 1e-5f);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        const float value = (lane < 30) ? (v[k] - mean) * inv * gamma[slot] + beta[slot] : 0.0f;
        if constexpr (sizeof(D) == 2) reinterpret_cast<__half*>(out)[size_t(token) * 192 + slot] = __float2half_rn(value);
        else reinterpret_cast<float*>(out)[size_t(token) * 192 + slot] = value;
    }
}

extern "C" __global__ void ln_affine_to_half(__half* out, const float* x, const float* gamma, const float* beta,
                                             int tokens) {
    ln_affine_impl<__half>(out, x, gamma, beta, tokens);
}
extern "C" __global__ void ln_affine_fp16(__half* out, const __half* x, const float* gamma, const float* beta,
                                          int tokens) {
    ln_affine_impl<__half>(out, x, gamma, beta, tokens);
}
extern "C" __global__ void ln_affine_f32(float* out, const float* x, const float* gamma, const float* beta,
                                         int tokens) {
    ln_affine_impl<float>(out, x, gamma, beta, tokens);
}

extern "C" __global__ void ln_bare_f32(float* out, const float* x, int tokens) {
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (token >= tokens) return;
    float v[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        v[k] = (lane < 30) ? x[size_t(token) * 192 + slot] : 0.0f;
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) sum += v[k];
    const float mean = warp_sum(sum) / 180.0f;
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (lane < 30) {
            const float d = v[k] - mean;
            sq += d * d;
        }
    }
    const float inv = rsqrtf(warp_sum(sq) / 180.0f + 1e-5f);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        out[size_t(token) * 192 + slot] = (lane < 30) ? (v[k] - mean) * inv : 0.0f;
    }
}

// -----------------------------------------------------------------------------
// Residual / group / tail helpers
// -----------------------------------------------------------------------------

extern "C" __global__ void convert_x_float(float* out, const float* x, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) out[idx] = x[idx] * (1.0f / 64.0f);
}

template<typename T, typename R>
__device__ __forceinline__ void group_residual_impl(R* x, const R* res, const T* conv, const float* bias,
                                                    int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float c;
    if constexpr (sizeof(T) == 2) c = __half2float(reinterpret_cast<const __half*>(conv)[idx]);
    else c = reinterpret_cast<const float*>(conv)[idx];
    store_residual(x + idx, load_residual(res + idx) + 64.0f * c + bias[idx % 192]);
}

extern "C" __global__ void group_residual_half(float* x, const float* res, const __half* conv, const float* bias,
                                               int count) {
    group_residual_impl<__half>(x, res, conv, bias, count);
}
extern "C" __global__ void group_residual_fp16(__half* x, const __half* res, const __half* conv, const float* bias,
                                               int count) {
    group_residual_impl<__half>(x, res, conv, bias, count);
}
extern "C" __global__ void group_residual_float(float* x, const float* res, const float* conv, const float* bias,
                                                int count) {
    group_residual_impl<float>(x, res, conv, bias, count);
}

template<typename T>
__device__ __forceinline__ void body_output_impl(T* out, const T* conv_after, const float* bias_after,
                                                 const T* fea, const float* bias_first, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float a, f;
    if constexpr (sizeof(T) == 2) {
        a = __half2float(reinterpret_cast<const __half*>(conv_after)[idx]);
        f = __half2float(reinterpret_cast<const __half*>(fea)[idx]);
    } else {
        a = reinterpret_cast<const float*>(conv_after)[idx];
        f = reinterpret_cast<const float*>(fea)[idx];
    }
    const int slot = idx % 192;
    const float v = a + bias_after[slot] + f + bias_first[slot];
    if constexpr (sizeof(T) == 2) reinterpret_cast<__half*>(out)[idx] = __float2half_rn(v);
    else reinterpret_cast<float*>(out)[idx] = v;
}

extern "C" __global__ void body_output_half(__half* out, const __half* conv_after, const float* bias_after,
                                            const __half* fea, const float* bias_first, int count) {
    body_output_impl<__half>(out, conv_after, bias_after, fea, bias_first, count);
}
extern "C" __global__ void body_output_float(float* out, const float* conv_after, const float* bias_after,
                                             const float* fea, const float* bias_first, int count) {
    body_output_impl<float>(out, conv_after, bias_after, fea, bias_first, count);
}

template<typename T>
__device__ __forceinline__ void bias_leaky_impl(T* x, const float* bias, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const int c = idx % 64;
    float v;
    if constexpr (sizeof(T) == 2) v = __half2float(reinterpret_cast<__half*>(x)[idx]);
    else v = reinterpret_cast<float*>(x)[idx];
    v += bias[c];
    v = v >= 0.0f ? v : v * 0.01f;
    if constexpr (sizeof(T) == 2) reinterpret_cast<__half*>(x)[idx] = __float2half_rn(v);
    else reinterpret_cast<float*>(x)[idx] = v;
}

extern "C" __global__ void bias_leaky_half(__half* x, const float* bias, int count) {
    bias_leaky_impl<__half>(x, bias, count);
}
extern "C" __global__ void bias_leaky_float(float* x, const float* bias, int count) {
    bias_leaky_impl<float>(x, bias, count);
}

template<typename T>
__device__ __forceinline__ void shuffle_impl(T* out, const T* raw, const float* bias, int n, int h, int w) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int per_batch = h * w;
    const int total = n * per_batch * 64;
    if (idx >= total) return;
    const int c = idx & 63;
    const int pix = idx >> 6;
    const int batch = pix / per_batch;
    const int local = pix - batch * per_batch;
    const int y = local / w;
    const int x = local - y * w;
    const int ow = w * 2;
    const int oh = h * 2;
#pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            const int s = c * 4 + dy * 2 + dx;
            float v;
            if constexpr (sizeof(T) == 2) v = __half2float(reinterpret_cast<const __half*>(raw)[size_t(pix) * 256 + s]);
            else v = reinterpret_cast<const float*>(raw)[size_t(pix) * 256 + s];
            v += bias[s];
            const size_t out_pix = size_t(batch) * oh * ow + size_t(2 * y + dy) * ow + (2 * x + dx);
            const size_t dst = out_pix * 64 + c;
            if constexpr (sizeof(T) == 2) reinterpret_cast<__half*>(out)[dst] = __float2half_rn(v);
            else reinterpret_cast<float*>(out)[dst] = v;
        }
    }
}

extern "C" __global__ void shuffle_half(__half* out, const __half* raw, const float* bias, int n, int h, int w) {
    shuffle_impl<__half>(out, raw, bias, n, h, w);
}
extern "C" __global__ void shuffle_float(float* out, const float* raw, const float* bias, int n, int h, int w) {
    shuffle_impl<float>(out, raw, bias, n, h, w);
}

// -----------------------------------------------------------------------------
// Depthwise attention (V -> conv_x, optional channel sums)
// -----------------------------------------------------------------------------

// Gate = false: GELU(dwconv(V)) from qkv. Gate = true: x1 * dwconv(x2) from the
// SGFN hidden buffer, whose x2 half the fc1 kernel already normalized.
template<typename T, int TILE_H, int TILE_W, bool AccumSums, bool Gate = false>
__device__ __forceinline__ void depthwise_attn_impl(T* out, const T* qkv, const float* weight, const float* bias,
                                                    float* sums, int n, int h, int w) {
    constexpr int SMEM_W = TILE_W + 2;
    constexpr int SMEM_H = TILE_H + 2;
    constexpr int SMEM_PIX = SMEM_H * SMEM_W;
    constexpr int EPC = 16 / sizeof(T);
    constexpr int CHUNKS = 64 / EPC;
    constexpr bool Planar = sizeof(T) == sizeof(__half);
    static_assert(Planar || !Gate, "The FP32 gate is gate_impl");
    constexpr int STRIDE = Planar ? 192 : 576;
    const T* input = qkv + (Planar ? size_t(n) * h * w * 192 * (Gate ? 1 : 2) : 384);
    __shared__ T smem[SMEM_PIX * 64];
    __shared__ float red[8][64];

    const int group = blockIdx.x;
    const int tiles_h = (h + TILE_H - 1) / TILE_H;
    const int batch = blockIdx.z / tiles_h;
    const int tile_y = blockIdx.z - batch * tiles_h;
    if (batch >= n) return;
    const int bx0 = blockIdx.y * TILE_W;
    const int by0 = tile_y * TILE_H;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    for (int idx = tid; idx < SMEM_PIX * CHUNKS; idx += 256) {
        const int pix = idx / CHUNKS;
        const int chunk = idx - pix * CHUNKS;
        const int hy = pix / SMEM_W;
        const int hx = pix - hy * SMEM_W;
        const int gy = by0 + hy - 1;
        const int gx = bx0 + hx - 1;
        const bool valid = gy >= 0 && gy < h && gx >= 0 && gx < w;
        const T* src = valid ? (input + (size_t(batch) * h * w + size_t(gy) * w + gx) * STRIDE + group * 64 + chunk * EPC)
                             : qkv;
        copy_async(reinterpret_cast<__half*>(smem + pix * 64 + chunk * EPC),
                   reinterpret_cast<const __half*>(src), valid);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int slot0 = group * 64 + lane * 2;
    float w0[9], w1[9];
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        w0[tap] = weight[tap * 192 + slot0];
        w1[tap] = weight[tap * 192 + slot0 + 1];
    }
    const float b0 = bias[slot0];
    const float b1 = bias[slot0 + 1];
    float sum0 = 0.0f, sum1 = 0.0f;

    const int pixels = TILE_H * TILE_W;
    for (int p = warp_id; p < pixels; p += 8) {
        const int py = p / TILE_W;
        const int px = p - py * TILE_W;
        const int gy = by0 + py;
        const int gx = bx0 + px;
        if (gy >= h || gx >= w) continue;
        float a0 = b0, a1 = b1;
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int ky = tap / 3;
            const int kx = tap - ky * 3;
            const int hpix = (py + ky) * SMEM_W + (px + kx);
            const float2 v = load_pair(smem + hpix * 64 + lane * 2);
            a0 += v.x * w0[tap];
            a1 += v.y * w1[tap];
        }
        const size_t token = size_t(batch) * h * w + size_t(gy) * w + gx;
        if constexpr (Gate) {
            const float2 x1 = load_pair(qkv + token * 192 + slot0);
            a0 *= x1.x;
            a1 *= x1.y;
        } else {
            a0 = gelu(a0);
            a1 = gelu(a1);
        }
        store_pair(out + token * 192 + slot0, a0, a1);
        if constexpr (AccumSums) {
            sum0 += a0;
            sum1 += a1;
        }
    }
    if constexpr (AccumSums) {
        red[warp_id][lane * 2] = sum0;
        red[warp_id][lane * 2 + 1] = sum1;
        __syncthreads();
        if (tid < 64) {
            float total = 0.0f;
#pragma unroll
            for (int wi = 0; wi < 8; ++wi) total += red[wi][tid];
            atomicAdd(&sums[batch * 192 + group * 64 + tid], total);
        }
    }
}

extern "C" __global__ void depthwise_attn_half_sums(__half* out, const __half* qkv, const float* weight,
                                                    const float* bias, float* sums, int n, int h, int w) {
    depthwise_attn_impl<__half, 16, 16, true>(out, qkv, weight, bias, sums, n, h, w);
}
extern "C" __global__ void depthwise_attn_half_nosums(__half* out, const __half* qkv, const float* weight,
                                                      const float* bias, float* sums, int n, int h, int w) {
    depthwise_attn_impl<__half, 16, 16, false>(out, qkv, weight, bias, sums, n, h, w);
}
extern "C" __global__ void depthwise_attn_float_sums(float* out, const float* qkv, const float* weight,
                                                     const float* bias, float* sums, int n, int h, int w) {
    depthwise_attn_impl<float, 8, 16, true>(out, qkv, weight, bias, sums, n, h, w);
}
extern "C" __global__ void depthwise_attn_float_nosums(float* out, const float* qkv, const float* weight,
                                                       const float* bias, float* sums, int n, int h, int w) {
    depthwise_attn_impl<float, 8, 16, false>(out, qkv, weight, bias, sums, n, h, w);
}

// -----------------------------------------------------------------------------
// SpatialGate (SGFN): gate norm + depthwise 3x3 + multiply x1
// -----------------------------------------------------------------------------

template<typename T, int TILE_H, int TILE_W, bool ApplyGelu>
__device__ __forceinline__ void gate_impl(T* gated, const T* hidden, const float* gamma, const float* beta,
                                          const float* weight, const float* bias, int n, int h, int w) {
    constexpr int SMEM_W = TILE_W + 2;
    constexpr int SMEM_H = TILE_H + 2;
    constexpr int HALO_PIX = SMEM_H * SMEM_W;
    extern __shared__ unsigned char dyn_smem[];
    T* norm = reinterpret_cast<T*>(dyn_smem);

    const int tiles_h = (h + TILE_H - 1) / TILE_H;
    const int batch = blockIdx.z / tiles_h;
    const int tile_y = blockIdx.z - batch * tiles_h;
    if (batch >= n) return;
    const int bx0 = blockIdx.y * TILE_W;
    const int by0 = tile_y * TILE_H;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    for (int hp = warp_id; hp < HALO_PIX; hp += 8) {
        const int hy = hp / SMEM_W;
        const int hx = hp - hy * SMEM_W;
        const int gy = by0 + hy - 1;
        const int gx = bx0 + hx - 1;
        const bool valid = gy >= 0 && gy < h && gx >= 0 && gx < w;
        float v[6];
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int slot = k * 32 + lane;
            float f = 0.0f;
            if (valid && lane < 30) {
                const size_t base = (size_t(batch) * h * w + size_t(gy) * w + gx) * 384 + 192 + slot;
                if constexpr (sizeof(T) == 2) f = __half2float(reinterpret_cast<const __half*>(hidden)[base]);
                else f = reinterpret_cast<const float*>(hidden)[base];
                if constexpr (ApplyGelu) f = gelu(f);
            }
            v[k] = f;
        }
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 6; ++k) sum += v[k];
        const float mean = warp_sum(sum) / 180.0f;
        float sq = 0.0f;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            if (lane < 30) {
                const float d = v[k] - mean;
                sq += d * d;
            }
        }
        const float inv = rsqrtf(warp_sum(sq) / 180.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int slot = k * 32 + lane;
            float out_val = 0.0f;
            if (valid && lane < 30) out_val = (v[k] - mean) * inv * gamma[slot] + beta[slot];
            if constexpr (sizeof(T) == 2) reinterpret_cast<__half*>(norm)[size_t(hp) * 192 + slot] = __float2half_rn(out_val);
            else reinterpret_cast<float*>(norm)[size_t(hp) * 192 + slot] = out_val;
        }
    }
    __syncthreads();

    const int pixels = TILE_H * TILE_W;
#pragma unroll 1
    for (int g = 0; g < 3; ++g) {
        const int slot0 = g * 64 + lane * 2;
        float w0[9], w1[9];
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            w0[tap] = weight[tap * 192 + slot0];
            w1[tap] = weight[tap * 192 + slot0 + 1];
        }
        const float b0 = bias[slot0];
        const float b1 = bias[slot0 + 1];
        for (int p = warp_id; p < pixels; p += 8) {
            const int py = p / TILE_W;
            const int px = p - py * TILE_W;
            const int gy = by0 + py;
            const int gx = bx0 + px;
            if (gy >= h || gx >= w) continue;
            float a0 = b0, a1 = b1;
#pragma unroll
            for (int tap = 0; tap < 9; ++tap) {
                const int ky = tap / 3;
                const int kx = tap - ky * 3;
                const int hpix = (py + ky) * SMEM_W + (px + kx);
                const float2 v = load_pair(norm + hpix * 192 + slot0);
                a0 += v.x * w0[tap];
                a1 += v.y * w1[tap];
            }
            const size_t token = size_t(batch) * h * w + size_t(gy) * w + gx;
            float2 x1 = load_pair(hidden + token * 384 + slot0);
            if constexpr (ApplyGelu) {
                x1.x = gelu(x1.x);
                x1.y = gelu(x1.y);
            }
            store_pair(gated + token * 192 + slot0, a0 * x1.x, a1 * x1.y);
        }
    }
}

extern "C" __global__ void gate_half(__half* gated, const __half* hidden, const float* weight, const float* bias,
                                     int n, int h, int w) {
    depthwise_attn_impl<__half, 16, 16, false, true>(gated, hidden, weight, bias, nullptr, n, h, w);
}
extern "C" __global__ void gate_float(float* gated, const float* hidden, const float* gamma, const float* beta,
                                      const float* weight, const float* bias, int n, int h, int w) {
    gate_impl<float, 8, 8, true>(gated, hidden, gamma, beta, weight, bias, n, h, w);
}

// -----------------------------------------------------------------------------
// Channel map + spatial/channel interaction
// -----------------------------------------------------------------------------

extern "C" __global__ void channel_map(float* cmap, const float* sums, const float* w1, const float* b1,
                                       const float* w2, const float* b2, int n, int area) {
    __shared__ float mean[192];
    __shared__ float hidden[22];
    const int batch = blockIdx.x;
    if (batch >= n) return;
    const int tid = threadIdx.x;
    if (tid < 192) {
        const bool valid = (tid & 31) < 30;
        mean[tid] = valid ? sums[batch * 192 + tid] / static_cast<float>(area) : 0.0f;
    }
    __syncthreads();
    if (tid < 22) {
        float s = b1[tid];
        for (int i = 0; i < 192; ++i) s += w1[tid * 192 + i] * mean[i];
        hidden[tid] = gelu(s);
    }
    __syncthreads();
    if (tid < 192) {
        const bool valid = (tid & 31) < 30;
        float v = 0.0f;
        if (valid) {
            v = b2[tid];
            for (int o = 0; o < 22; ++o) v += w2[tid * 22 + o] * hidden[o];
        }
        // Store the sigmoid once per batch item; every token reuses it.
        cmap[batch * 192 + tid] = sigmoid(v);
    }
}

template<typename T, bool SpatialMode>
__device__ __forceinline__ void interaction_impl(T* out, const T* att, const T* cv, const float* cmap,
                                                 const float* si_w1, const float* si_b1, const float* si_w2,
                                                 const float* si_b2, int tokens, int area) {
    __shared__ float sw[11 * 192];
    __shared__ float sb[11];
    __shared__ float sw2[11];
    __shared__ float sb2;
    const int tid = threadIdx.x;
    for (int idx = tid; idx < 11 * 192; idx += 256) sw[idx] = si_w1[idx];
    if (tid < 11) {
        sb[tid] = si_b1[tid];
        sw2[tid] = si_w2[tid];
    }
    if (tid == 0) sb2 = si_b2[0];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens) return;

    const T* s_input = SpatialMode ? att : cv;
    float hsum[11];
#pragma unroll
    for (int h = 0; h < 11; ++h) hsum[h] = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        float v;
        if constexpr (sizeof(T) == 2) v = __half2float(reinterpret_cast<const __half*>(s_input)[size_t(token) * 192 + slot]);
        else v = reinterpret_cast<const float*>(s_input)[size_t(token) * 192 + slot];
#pragma unroll
        for (int h = 0; h < 11; ++h) hsum[h] += v * sw[h * 192 + slot];
    }
    float gate = sb2;
#pragma unroll
    for (int h = 0; h < 11; ++h) {
        const float v = gelu(warp_sum(hsum[h]) + sb[h]);
        gate += v * sw2[h];
    }
    const float sp = sigmoid(gate);
    const int batch = token / area;
    const float* cm = cmap + batch * 192;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        float a, c;
        if constexpr (sizeof(T) == 2) {
            a = __half2float(reinterpret_cast<const __half*>(att)[size_t(token) * 192 + slot]);
            c = __half2float(reinterpret_cast<const __half*>(cv)[size_t(token) * 192 + slot]);
        } else {
            a = reinterpret_cast<const float*>(att)[size_t(token) * 192 + slot];
            c = reinterpret_cast<const float*>(cv)[size_t(token) * 192 + slot];
        }
        const float cmv = cm[slot];
        float result;
        if constexpr (SpatialMode) result = a * cmv + c * sp;
        else result = a * sp + c * cmv;
        if constexpr (sizeof(T) == 2) reinterpret_cast<__half*>(out)[size_t(token) * 192 + slot] = __float2half_rn(result);
        else reinterpret_cast<float*>(out)[size_t(token) * 192 + slot] = result;
    }
}

extern "C" __global__ void interaction_float_spatial(float* out, const float* att, const float* cv,
                                                     const float* cmap, const float* si_w1, const float* si_b1,
                                                     const float* si_w2, const float* si_b2, int tokens, int area) {
    interaction_impl<float, true>(out, att, cv, cmap, si_w1, si_b1, si_w2, si_b2, tokens, area);
}
extern "C" __global__ void interaction_float_channel(float* out, const float* att, const float* cv,
                                                     const float* cmap, const float* si_w1, const float* si_b1,
                                                     const float* si_w2, const float* si_b2, int tokens, int area) {
    interaction_impl<float, false>(out, att, cv, cmap, si_w1, si_b1, si_w2, si_b2, tokens, area);
}

// -----------------------------------------------------------------------------
// Channel attention (FP32 math, storage templated)
// -----------------------------------------------------------------------------

// 6 heads x 32 ranges give at least one block per SM on the widest GPUs.
constexpr int CA_SPLITS = 32;

template<typename T>
__device__ __forceinline__ void channel_gram_impl(float* partial, const T* qkv, int n, int area) {
    __shared__ T sq[64 * 32];
    __shared__ T sk[64 * 32];
    const int split = blockIdx.x;
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    if (batch >= n) return;
    const int tid = threadIdx.x;
    const int start = (split * area) / CA_SPLITS;
    const int end = ((split + 1) * area) / CA_SPLITS;
    if (start >= end) return;

    int pi[4], pj[4], pc = 0;
    for (int p = tid; p < 900; p += 256) {
        const int i = p / 30;
        pi[pc] = i;
        pj[pc] = p - i * 30;
        ++pc;
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float qn = 0.0f, kn = 0.0f;

    for (int pos = start; pos < end; pos += 64) {
        const int count = min(64, end - pos);
        for (int idx = tid; idx < count * 32; idx += 256) {
            const int t = idx >> 5;
            const int slot = idx & 31;
            const size_t base = (size_t(batch) * area + pos + t) * 576 + head * 32 + slot;
            if constexpr (sizeof(T) == 2) {
                reinterpret_cast<__half*>(sq)[t * 32 + slot] = reinterpret_cast<const __half*>(qkv)[base];
                reinterpret_cast<__half*>(sk)[t * 32 + slot] = reinterpret_cast<const __half*>(qkv)[base + 192];
            } else {
                reinterpret_cast<float*>(sq)[t * 32 + slot] = reinterpret_cast<const float*>(qkv)[base];
                reinterpret_cast<float*>(sk)[t * 32 + slot] = reinterpret_cast<const float*>(qkv)[base + 192];
            }
        }
        __syncthreads();
        for (int m = 0; m < pc; ++m) {
            float a = 0.0f;
            const T* qp = sq + pi[m];
            const T* kp = sk + pj[m];
            for (int t = 0; t < count; ++t) {
                float q, k;
                if constexpr (sizeof(T) == 2) {
                    q = __half2float(*reinterpret_cast<const __half*>(qp + t * 32));
                    k = __half2float(*reinterpret_cast<const __half*>(kp + t * 32));
                } else {
                    q = *reinterpret_cast<const float*>(qp + t * 32);
                    k = *reinterpret_cast<const float*>(kp + t * 32);
                }
                a += q * k;
            }
            acc[m] += a;
        }
        if (tid < 30) {
            for (int t = 0; t < count; ++t) {
                float q, k;
                if constexpr (sizeof(T) == 2) {
                    q = __half2float(*reinterpret_cast<const __half*>(sq + t * 32 + tid));
                    k = __half2float(*reinterpret_cast<const __half*>(sk + t * 32 + tid));
                } else {
                    q = *reinterpret_cast<const float*>(sq + t * 32 + tid);
                    k = *reinterpret_cast<const float*>(sk + t * 32 + tid);
                }
                qn += q * q;
                kn += k * k;
            }
        }
        __syncthreads();
    }

    float* dst = partial + ((batch * 6 + head) * CA_SPLITS + split) * 960;
    if (tid < 30) {
        dst[900 + tid] = qn;
        dst[930 + tid] = kn;
    }
    for (int m = 0; m < pc; ++m) {
        const int p = tid + m * 256;
        if (p < 900) dst[p] = acc[m];
    }
}

__device__ __forceinline__ float square_sum(unsigned packed) {
    const float2 v = __half22float2(*reinterpret_cast<const half2*>(&packed));
    return v.x * v.x + v.y * v.y;
}

// Q^T K over one head and token range with FP32-accumulating Tensor Cores.
// Each warp accumulates the whole 32x32 Gram over its own 16-token slices.
extern "C" __global__ void channel_gram_half(float* partial, const __half* qkv, int n, int area) {
    constexpr int STEP = 64;
    __shared__ __half smem[2 * 2 * STEP * 32];
    const int split = blockIdx.x;
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int start = static_cast<int>(static_cast<long long>(split) * area / CA_SPLITS);
    const int end = static_cast<int>(static_cast<long long>(split + 1) * area / CA_SPLITS);
    const size_t plane = size_t(n) * area * 192;
    const __half* base = qkv + size_t(batch) * area * 192 + head * 32;

    auto load = [&](int pos, int buf) {
        for (int idx = tid; idx < STEP * 8; idx += 128) {
            const int t = idx >> 3;
            const int part = (idx >> 2) & 1;
            const int chunk = idx & 3;
            const bool valid = pos + t < end;
            copy_async(smem + (buf * 2 + part) * STEP * 32 + swizzle32(t, chunk),
                       valid ? base + size_t(pos + t) * 192 + part * plane + chunk * 8 : base, valid);
        }
        cp_async_commit();
    };

    Accumulator<false> acc[2][4];
    float qn[2][2] = {}, kn[2][2] = {};
    load(start, 0);
    int buf = 0;
    for (int pos = start; pos < end; pos += STEP, buf ^= 1) {
        cp_async_wait<0>();
        __syncthreads();
        if (pos + STEP < end) load(pos + STEP, buf ^ 1);
        const __half* qs = smem + buf * 2 * STEP * 32;
        const __half* ks = qs + STEP * 32;
        unsigned q[2][4], k[2][4];
#pragma unroll
        for (int dp = 0; dp < 2; ++dp) {
            load_matrix_x4_trans(q[dp], qs + swizzle32(warp * 16 + (lane & 7) + ((lane >> 4) << 3),
                                                       dp * 2 + ((lane >> 3) & 1)));
            load_matrix_x4_trans(k[dp], ks + swizzle32(warp * 16 + (lane & 15), dp * 2 + (lane >> 4)));
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                qn[dp][r] += square_sum(q[dp][r]) + square_sum(q[dp][r + 2]);
                kn[dp][r] += square_sum(k[dp][2 * r]) + square_sum(k[dp][2 * r + 1]);
            }
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][c].mma(q[m], k[c >> 1][(c & 1) * 2], k[c >> 1][(c & 1) * 2 + 1]);
        }
        // The next load of this buffer must not overtake these reads.
        __syncthreads();
    }

    // Combine the warps; slots 30/31 of the 32x32 Gram are padding.
    float* red = reinterpret_cast<float*>(smem);
    float* dst = partial + ((batch * 6 + head) * CA_SPLITS + split) * 960;
#pragma unroll 1
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int row = hr * 8 + (lane >> 2);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 v = acc[m][c].pair(hr);
                float* out = red + warp * 512 + row * 32 + c * 8 + (lane & 3) * 2;
                out[0] = v.x;
                out[1] = v.y;
            }
        }
        __syncthreads();
        for (int idx = tid; idx < 512; idx += 128) {
            const int i = m * 16 + (idx >> 5);
            const int j = idx & 31;
            if (i < 30 && j < 30) dst[i * 30 + j] = red[idx] + red[512 + idx] + red[1024 + idx] + red[1536 + idx];
        }
        __syncthreads();
    }
#pragma unroll
    for (int dp = 0; dp < 2; ++dp) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float qv = quad_sum(qn[dp][r]);
            const float kv = quad_sum(kn[dp][r]);
            if ((lane & 3) == 0) {
                const int slot = dp * 16 + r * 8 + (lane >> 2);
                red[warp * 64 + slot] = qv;
                red[warp * 64 + 32 + slot] = kv;
            }
        }
    }
    __syncthreads();
    if (tid < 64 && (tid & 31) < 30)
        dst[900 + (tid >> 5) * 30 + (tid & 31)] = red[tid] + red[64 + tid] + red[128 + tid] + red[192 + tid];
}
extern "C" __global__ void channel_gram_float(float* partial, const float* qkv, int n, int area) {
    channel_gram_impl<float>(partial, qkv, n, area);
}

extern "C" __global__ void channel_softmax(float* attn, const float* partial, const float* temperature, int n) {
    const int row_id = blockIdx.x;
    const int head = row_id / 30;
    const int i = row_id - head * 30;
    const int batch = blockIdx.y;
    if (batch >= n) return;
    const int lane = threadIdx.x;
    float g = 0.0f;
    float qn = 0.0f, kn = 0.0f;
    const float* base = partial + (batch * 6 + head) * CA_SPLITS * 960;
    for (int s = 0; s < CA_SPLITS; ++s) {
        const float* p = base + s * 960;
        qn += p[900 + i];
        if (lane < 30) {
            kn += p[930 + lane];
            g += p[i * 30 + lane];
        }
    }
    qn = fmaxf(sqrtf(fmaxf(qn, 0.0f)), 1e-12f);
    kn = fmaxf(sqrtf(fmaxf(kn, 0.0f)), 1e-12f);
    float score = (lane < 30) ? g / (qn * kn) * temperature[head] : -inf_f();
    const float maxv = warp_max(score);
    const float e = (lane < 30) ? expf(score - maxv) : 0.0f;
    const float sum = warp_sum(e);
    if (lane < 30) attn[(batch * 6 + head) * 900 + i * 30 + lane] = e / sum;
}

template<typename T>
__device__ __forceinline__ void channel_apply_impl(T* out, const T* qkv, const float* attn, float* sums,
                                                   int n, int area) {
    __shared__ T vsm[128 * 32];
    __shared__ float ash[900];
    __shared__ float red[8][32];
    const int batch = blockIdx.z;
    const int head = blockIdx.y;
    if (batch >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base = blockIdx.x * 128;
    const int count = min(128, area - base);
    if (count <= 0) return;
    const float* am = attn + (batch * 6 + head) * 900;
    for (int idx = tid; idx < 900; idx += 256) ash[idx] = am[idx];
    for (int idx = tid; idx < count * 32; idx += 256) {
        const int t = idx >> 5;
        const int slot = idx & 31;
        const size_t src = (size_t(batch) * area + base + t) * 576 + 384 + head * 32 + slot;
        if constexpr (sizeof(T) == 2) reinterpret_cast<__half*>(vsm)[t * 32 + slot] = reinterpret_cast<const __half*>(qkv)[src];
        else reinterpret_cast<float*>(vsm)[t * 32 + slot] = reinterpret_cast<const float*>(qkv)[src];
    }
    __syncthreads();
    float csum = 0.0f;
    for (int t = warp; t < count; t += 8) {
        float acc = 0.0f;
        if (lane < 30) {
            for (int j = 0; j < 30; ++j) {
                float v;
                if constexpr (sizeof(T) == 2) v = __half2float(*reinterpret_cast<const __half*>(vsm + t * 32 + j));
                else v = *reinterpret_cast<const float*>(vsm + t * 32 + j);
                acc += ash[lane * 30 + j] * v;
            }
            csum += acc;
            if constexpr (sizeof(T) == 2)
                reinterpret_cast<__half*>(out)[(size_t(batch) * area + base + t) * 192 + head * 32 + lane] = __float2half_rn(acc);
            else
                reinterpret_cast<float*>(out)[(size_t(batch) * area + base + t) * 192 + head * 32 + lane] = acc;
        } else {
            if constexpr (sizeof(T) == 2)
                reinterpret_cast<__half*>(out)[(size_t(batch) * area + base + t) * 192 + head * 32 + lane] = __float2half_rn(0.0f);
            else
                reinterpret_cast<float*>(out)[(size_t(batch) * area + base + t) * 192 + head * 32 + lane] = 0.0f;
        }
    }
    red[warp][lane] = csum;
    __syncthreads();
    if (warp == 0 && lane < 30) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += red[w][lane];
        atomicAdd(&sums[batch * 192 + head * 32 + lane], total);
    }
}

// V * attn^T for one head, 128 tokens per block (32 per warp).
extern "C" __global__ void channel_apply_half(__half* out, const __half* qkv, const float* attn, float* sums,
                                              int n, int area) {
    __shared__ __half vs[128 * 32];
    __shared__ __half as[32 * 32];
    __shared__ float red[4][32];
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base = blockIdx.x * 128;
    const __half* src = qkv + size_t(n + n + batch) * area * 192 + head * 32;
    for (int idx = tid; idx < 128 * 4; idx += 128) {
        const int t = idx >> 2;
        const int chunk = idx & 3;
        const bool valid = base + t < area;
        copy_async(vs + swizzle32(t, chunk), valid ? src + size_t(base + t) * 192 + chunk * 8 : src, valid);
    }
    cp_async_commit();
    const float* am = attn + (batch * 6 + head) * 900;
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        const int i = idx >> 5;
        const int j = idx & 31;
        as[swizzle32(i, j >> 3) + (j & 7)] = __float2half_rn(i < 30 && j < 30 ? am[i * 30 + j] : 0.0f);
    }
    cp_async_wait<0>();
    __syncthreads();

    Accumulator<false> acc[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        unsigned a[2][4], b[2][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
            load_matrix_x4(a[m], vs + swizzle32(warp * 32 + m * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
        for (int g = 0; g < 2; ++g)
            load_matrix_x4(b[g], as + swizzle32(g * 16 + ((lane >> 4) * 8) + (lane & 7), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][c].mma(a[m], b[c >> 1][(c & 1) * 2], b[c >> 1][(c & 1) * 2 + 1]);
        }
    }
    __half* dst = out + size_t(batch) * area * 192 + head * 32;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float2 sum = make_float2(0.0f, 0.0f);
        const int col = c * 8 + (lane & 3) * 2;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int token = base + warp * 32 + m * 16 + hr * 8 + (lane >> 2);
                if (token >= area) continue;
                const float2 v = acc[m][c].pair(hr);
                sum.x += v.x;
                sum.y += v.y;
                store_pair(dst + size_t(token) * 192 + col, v.x, v.y);
            }
        }
#pragma unroll
        for (int off = 4; off < 32; off <<= 1) {
            sum.x += __shfl_xor_sync(0xffffffffu, sum.x, off);
            sum.y += __shfl_xor_sync(0xffffffffu, sum.y, off);
        }
        if (lane < 4) {
            red[warp][col] = sum.x;
            red[warp][col + 1] = sum.y;
        }
    }
    __syncthreads();
    if (tid < 30) atomicAdd(&sums[batch * 192 + head * 32 + tid], red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid]);
}
extern "C" __global__ void channel_apply_float(float* out, const float* qkv, const float* attn, float* sums,
                                               int n, int area) {
    channel_apply_impl<float>(out, qkv, attn, sums, n, area);
}

// -----------------------------------------------------------------------------
// Fused half-precision linears. A block maps LIN_M tokens to 192 output
// channels at a time, which divides every layer width (192, 384, 576).
// DRAM traffic and L2 latency, not Tensor Core throughput, bound these kernels:
//   - a wide output tile needs few serialized weight fetches;
//   - a whole updated residual row sits in shared memory, so the next layer's
//     LayerNorm runs on it without reading x again;
//   - outputs are staged and leave as row-contiguous accesses.
// -----------------------------------------------------------------------------

constexpr int LIN_M = 64;
constexpr int LIN_WARPS = 12;
constexpr int LIN_THREADS = LIN_WARPS * 32;
constexpr int LIN_A = 6 * LIN_M * 32;
constexpr int LIN_B = 2 * 192 * 32;
// The input and weight stages together hold one FP32 output tile.
static_assert((LIN_A + LIN_B) * sizeof(__half) == LIN_M * 192 * sizeof(float), "FP32 tile must fill both stages");

template<bool HalfAcc> using LinearTile = Accumulator<HalfAcc>[2][4];

// acc = asmem [LIN_M][192] x w [192][192]. Both stages are free on return.
template<bool HalfAcc>
__device__ __forceinline__ void multiply(const __half* asmem, __half* bsmem, const __half* w, LinearTile<HalfAcc>& acc) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_m = (tid >> 5) & 1;
    const int warp_n = tid >> 6;
    auto load_b = [&](int ks) {
        for (int idx = tid; idx < 192 * 4; idx += LIN_THREADS) {
            const int row = idx >> 2;
            const int chunk = idx & 3;
            copy_async_always(bsmem + (ks & 1) * (192 * 32) + swizzle32(row, chunk),
                              w + size_t(row) * 192 + ks * 32 + chunk * 8);
        }
        cp_async_commit();
    };
    load_b(0);
    cp_async_wait<0>();
    __syncthreads();
    for (int ks = 0; ks < 6; ++ks) {
        if (ks < 5) load_b(ks + 1);
        const __half* astage = asmem + ks * LIN_M * 32;
        const __half* bstage = bsmem + (ks & 1) * 192 * 32;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned a[2][4], b[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                load_matrix_x4(a[mt], astage + swizzle32(warp_m * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int g = 0; g < 2; ++g)
                load_matrix_x4(b[g], bstage + swizzle32(warp_n * 32 + g * 16 + ((lane >> 4) * 8) + (lane & 7),
                                                        kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int n = 0; n < 4; ++n) acc[m][n].mma(a[m], b[n >> 1][(n & 1) * 2], b[n >> 1][(n & 1) * 2 + 1]);
            }
        }
        if (ks < 5) cp_async_wait<0>();
        __syncthreads();
    }
}

// Output stage offsets, XOR-swizzled so fragment stores and row reads avoid bank conflicts.
__device__ __forceinline__ int stage_offset(const __half*, int row, int col) { return row * 192 + (col ^ ((row & 7) << 3)); }
__device__ __forceinline__ int stage_offset(const float*, int row, int col) { return row * 192 + (col ^ ((row & 3) << 3)); }

template<bool Gelu, bool HalfAcc, typename T>
__device__ __forceinline__ void stage_output(T* stage, const LinearTile<HalfAcc>& acc, const float* bias) {
    const int lane = threadIdx.x & 31;
    const int warp_m = (threadIdx.x >> 5) & 1;
    const int warp_n = threadIdx.x >> 6;
#pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
        const int col = warp_n * 32 + n8 * 8 + (lane & 3) * 2;
        const float2 add = load_pair(bias + col);
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            float2 v = acc[part >> 1][n8].pair(part & 1);
            v.x += add.x;
            v.y += add.y;
            if constexpr (Gelu) v = make_float2(gelu(v.x), gelu(v.y));
            store_pair(stage + stage_offset(stage, warp_m * 32 + part * 8 + (lane >> 2), col), v.x, v.y);
        }
    }
}

__device__ __forceinline__ void write_rows(__half* out, const __half* stage, int m0, int tokens) {
    for (int idx = threadIdx.x; idx < LIN_M * 24; idx += LIN_THREADS) {
        const int row = idx / 24;
        const int col = (idx - row * 24) * 8;
        if (m0 + row < tokens)
            *reinterpret_cast<uint4*>(out + size_t(m0 + row) * 192 + col) =
                *reinterpret_cast<const uint4*>(stage + stage_offset(stage, row, col));
    }
}

__device__ __forceinline__ __half& a_slot(__half* asmem, int row, int k, int lane) {
    return asmem[k * LIN_M * 32 + swizzle32(row, lane >> 3) + (lane & 7)];
}

// Normalizes one 180-channel row spread over a warp; padding lanes become zero.
__device__ __forceinline__ void normalize_row(float (&v)[6]) {
    const bool real = (threadIdx.x & 31) < 30;
    float sum = 0.0f, sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) sum += real ? v[k] : 0.0f;
    const float mean = warp_sum(sum) / 180.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        v[k] = real ? v[k] - mean : 0.0f;
        sq += v[k] * v[k];
    }
    const float inv = rsqrtf(warp_sum(sq) / 180.0f + 1e-5f);
#pragma unroll
    for (int k = 0; k < 6; ++k) v[k] *= inv;
}

// asmem = LN(x). With `conv`, first finishes the group residual x += 64 * conv + bias.
template<typename R>
__device__ __forceinline__ void stage_layernorm(__half* asmem, R* x, const __half* conv, const float* bias, int m0,
                                                int tokens) {
    const int lane = threadIdx.x & 31;
    for (int row = threadIdx.x >> 5; row < LIN_M; row += LIN_WARPS) {
        float v[6];
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            v[k] = 0.0f;
            if (m0 + row >= tokens) continue;
            const size_t at = size_t(m0 + row) * 192 + k * 32 + lane;
            v[k] = load_residual(x + at);
            if (conv) {
                v[k] += 64.0f * __half2float(conv[at]) + bias[k * 32 + lane];
                store_residual(x + at, v[k]);
            }
        }
        normalize_row(v);
#pragma unroll
        for (int k = 0; k < 6; ++k) a_slot(asmem, row, k, lane) = __float2half_rn(v[k]);
    }
}

// sum = x + acc + bias over the whole row tile.
// With `Norm`, also leaves LN(sum) in asmem for the next layer. The last fc2 of a
// group skips it and writes sum / 64, the input of the group convolution.
template<bool HalfAcc, bool Norm, typename T, typename R>
__device__ __forceinline__ void add_residual(__half* smem, T* out, const R* x, const LinearTile<HalfAcc>& acc,
                                             const float* bias, int m0, int tokens) {
    float* stage = reinterpret_cast<float*>(smem);
    stage_output<false, HalfAcc>(stage, acc, bias);
    __syncthreads();
    // The FP32 tile covers asmem, so normalized rows wait in registers until it is consumed.
    const int lane = threadIdx.x & 31;
    __half2 hold[(LIN_M + LIN_WARPS - 1) / LIN_WARPS][3];
#pragma unroll
    for (int i = 0; i < (LIN_M + LIN_WARPS - 1) / LIN_WARPS; ++i) {
        const int row = (threadIdx.x >> 5) + i * LIN_WARPS;
        float v[6] = {};
        if (row < LIN_M && m0 + row < tokens) {
            const size_t at = size_t(m0 + row) * 192 + lane;
#pragma unroll
            for (int k = 0; k < 6; ++k) v[k] = load_residual(x + at + k * 32) + stage[stage_offset(stage, row, k * 32 + lane)];
#pragma unroll
            for (int k = 0; k < 6; ++k) store_residual(out + at + k * 32, v[k]);
        }
        if constexpr (Norm) {
            normalize_row(v);
#pragma unroll
            for (int k = 0; k < 3; ++k) hold[i][k] = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
        }
    }
    if constexpr (Norm) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < (LIN_M + LIN_WARPS - 1) / LIN_WARPS; ++i) {
            const int row = (threadIdx.x >> 5) + i * LIN_WARPS;
            if (row >= LIN_M) break;
#pragma unroll
            for (int k = 0; k < 6; ++k)
                a_slot(smem, row, k, lane) = (k & 1) ? __high2half(hold[i][k >> 1]) : __low2half(hold[i][k >> 1]);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void stage_copy(__half* asmem, const __half* input, int m0, int tokens) {
    for (int idx = threadIdx.x; idx < 6 * LIN_M * 4; idx += LIN_THREADS) {
        const int chunk = idx & 3;
        const int row = (idx >> 2) % LIN_M;
        const int ks = (idx >> 2) / LIN_M;
        const bool valid = m0 + row < tokens;
        copy_async(asmem + ks * LIN_M * 32 + swizzle32(row, chunk),
                   valid ? input + size_t(m0 + row) * 192 + ks * 32 + chunk * 8 : input, valid);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
}

// Adaptive interaction of the attention and convolution branches; `scratch` is the weight stage.
// `primary` drives the 192 -> 11 -> 1 row gate and takes the channel map, `secondary` takes the gate.
template<bool SpatialMode>
__device__ __forceinline__ void stage_interaction(__half* asmem, __half* scratch, const __half* att, const __half* cv,
                                                  const float* cmap, const float* si_w1, const float* si_b1,
                                                  const float* si_w2, const float* si_b2, int m0, int tokens,
                                                  int area) {
    constexpr int hidden = 11, slots = 16;
    const __half* primary = SpatialMode ? att : cv;
    const __half* secondary = SpatialMode ? cv : att;
    // [6][slots][32] weights, then [3][LIN_M][slots] partial sums. The gates reuse the weights.
    static_assert(slots * 192 * sizeof(__half) + 3 * LIN_M * slots * sizeof(float) <= LIN_B * sizeof(__half),
                  "Interaction stages exceed the weight stage");
    float* partial = reinterpret_cast<float*>(scratch + slots * 192);
    float* gates = reinterpret_cast<float*>(scratch);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    static_assert(LIN_THREADS == slots * 24, "One 8-channel weight chunk per thread");
    {
        const int row = tid / 24, chunk = tid % 24;
        __half* target = scratch + (chunk >> 2) * slots * 32 + swizzle32(row, chunk & 3);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const bool real = row < hidden && (chunk & 3) * 8 + c < 30;
            target[c] = __float2half_rn(real ? si_w1[row * 192 + chunk * 8 + c] : 0.0f);
        }
    }
    stage_copy(asmem, primary, m0, tokens);

    const int warp_m = (tid >> 5) & 3, third = tid >> 7;
    Accumulator<false> acc[2];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int ks = third * 2 + (step >> 1), kk = step & 1;
        unsigned a[4], b[4];
        load_matrix_x4(a, asmem + ks * LIN_M * 32 + swizzle32(warp_m * 16 + (lane & 15), kk * 2 + (lane >> 4)));
        load_matrix_x4(b, scratch + ks * slots * 32 + swizzle32((lane >> 4) * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1)));
        acc[0].mma(a, b[0], b[1]);
        acc[1].mma(a, b[2], b[3]);
    }
#pragma unroll
    for (int part = 0; part < 4; ++part) {
        const float2 v = acc[part >> 1].pair(part & 1);
        const int row = warp_m * 16 + (part & 1) * 8 + (lane >> 2);
        store_pair(partial + (third * LIN_M + row) * slots + (part >> 1) * 8 + (lane & 3) * 2, v.x, v.y);
    }
    __syncthreads();
    if (tid < LIN_M) {
        float gate = si_b2[0];
#pragma unroll
        for (int h = 0; h < hidden; ++h) {
            const float* sum = partial + tid * slots + h;
            gate += gelu(sum[0] + sum[LIN_M * slots] + sum[2 * LIN_M * slots] + si_b1[h]) * si_w2[h];
        }
        gates[tid] = sigmoid(gate);
    }
    __syncthreads();
    for (int idx = tid; idx < LIN_M * 24; idx += LIN_THREADS) {
        const int row = idx / 24, chunk = idx - row * 24, token = m0 + row;
        if (token >= tokens) break;
        uint4* slot = reinterpret_cast<uint4*>(asmem + (chunk >> 2) * LIN_M * 32 + swizzle32(row, chunk & 3));
        uint4 first = *slot;
        const uint4 second = *reinterpret_cast<const uint4*>(secondary + size_t(token) * 192 + chunk * 8);
        const float* map = cmap + (token / area) * 192 + chunk * 8;
        const float gate = gates[row];
        __half* mixed = reinterpret_cast<__half*>(&first);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float value = __half2float(mixed[c]) * map[c] +
                                __half2float(reinterpret_cast<const __half*>(&second)[c]) * gate;
            mixed[c] = __float2half_rn((chunk & 3) * 8 + c < 30 ? value : 0.0f);
        }
        *slot = first;
    }
    __syncthreads();
}

template<bool HalfAcc>
__device__ __forceinline__ void project_qkv(__half* smem, __half* qkv, const __half* w, const float* bias, int m0,
                                            int tokens) {
    for (int part = 0; part < 3; ++part) {
        LinearTile<HalfAcc> acc;
        multiply<HalfAcc>(smem, smem + LIN_A, w + part * 192 * 192, acc);
        stage_output<false, HalfAcc>(smem + LIN_A, acc, bias + part * 192);
        __syncthreads();
        write_rows(qkv + size_t(part) * tokens * 192, smem + LIN_A, m0, tokens);
        __syncthreads();
    }
}

// Two blocks per SM hide the weight fetch latency; cap registers so both fit.
#define LIN_BOUNDS __launch_bounds__(LIN_THREADS, 2)

#define DAT2_QKV_KERNELS(SUFFIX, HALF_ACC, R)                                                                     \
    extern "C" __global__ LIN_BOUNDS void ln_qkv_##SUFFIX(__half* qkv, R* x, const __half* w, const float* bias,    \
                                                          const __half* conv, const float* conv_b, int tokens) {  \
        __shared__ __align__(16) __half smem[LIN_A + LIN_B];                                                      \
        const int m0 = blockIdx.x * LIN_M;                                                                        \
        stage_layernorm(smem, x, conv, conv_b, m0, tokens);                                                       \
        __syncthreads();                                                                                          \
        project_qkv<HALF_ACC>(smem, qkv, w, bias, m0, tokens);                                                    \
    }                                                                                                             \
    /* Last fc2 of a group, emitting the group convolution input. */                                              \
    extern "C" __global__ LIN_BOUNDS void fc2_##SUFFIX(__half* out, const R* x, const __half* gated,              \
                                                       const __half* w, const float* bias, int tokens) {          \
        __shared__ __align__(16) __half smem[LIN_A + LIN_B];                                                      \
        const int m0 = blockIdx.x * LIN_M;                                                                        \
        stage_copy(smem, gated, m0, tokens);                                                                      \
        LinearTile<HALF_ACC> acc;                                                                                 \
        multiply<HALF_ACC>(smem, smem + LIN_A, w, acc);                                                           \
        add_residual<HALF_ACC, false>(smem, out, x, acc, bias, m0, tokens);                                       \
    }                                                                                                             \
    /* fc2 of one block and the QKV projection of the next. */                                                    \
    extern "C" __global__ LIN_BOUNDS void fc2_ln_qkv_##SUFFIX(R* x, const __half* gated, const __half* w,         \
                                                   const float* bias, __half* qkv, const __half* qkv_w,           \
                                                   const float* qkv_b, int tokens) {                              \
        __shared__ __align__(16) __half smem[LIN_A + LIN_B];                                                      \
        const int m0 = blockIdx.x * LIN_M;                                                                        \
        stage_copy(smem, gated, m0, tokens);                                                                      \
        {                                                                                                         \
            LinearTile<HALF_ACC> acc;                                                                             \
            multiply<HALF_ACC>(smem, smem + LIN_A, w, acc);                                                       \
            add_residual<HALF_ACC, true>(smem, x, x, acc, bias, m0, tokens);                                      \
        }                                                                                                         \
        project_qkv<HALF_ACC>(smem, qkv, qkv_w, qkv_b, m0, tokens);                                               \
    }
DAT2_QKV_KERNELS(mixed, false, float)
DAT2_QKV_KERNELS(fp16, true, __half)

// x_in is the group residual for the first block of a group, otherwise x itself.
// Branch interaction, projection, residual, LN, fc1 and GELU, then the gate's LN on x2.
template<bool HalfAcc, bool SpatialMode, typename R>
__device__ __forceinline__ void proj_fc1_impl(R* x, const R* x_in, const __half* att, const __half* cv, const float* cmap,
                                              const float* si_w1, const float* si_b1, const float* si_w2,
                                              const float* si_b2, const __half* proj_w, const float* proj_b,
                                              __half* hidden, const __half* fc1_w, const float* fc1_b,
                                              const float* gamma, const float* beta, int tokens, int area) {
    __shared__ __align__(16) __half smem[LIN_A + LIN_B];
    __half* bsmem = smem + LIN_A;
    const int m0 = blockIdx.x * LIN_M;
    const int lane = threadIdx.x & 31;
    stage_interaction<SpatialMode>(smem, bsmem, att, cv, cmap, si_w1, si_b1, si_w2, si_b2, m0, tokens, area);
    {
        LinearTile<HalfAcc> acc;
        multiply<HalfAcc>(smem, bsmem, proj_w, acc);
        add_residual<HalfAcc, true>(smem, x, x_in, acc, proj_b, m0, tokens);
    }
    {
        LinearTile<HalfAcc> acc;
        multiply<HalfAcc>(smem, bsmem, fc1_w, acc);
        stage_output<true, HalfAcc>(bsmem, acc, fc1_b);
        __syncthreads();
        write_rows(hidden, bsmem, m0, tokens);
        __syncthreads();
    }
    LinearTile<HalfAcc> acc;
    multiply<HalfAcc>(smem, bsmem, fc1_w + 192 * 192, acc);
    stage_output<true, HalfAcc>(bsmem, acc, fc1_b + 192);
    __syncthreads();
    for (int row = threadIdx.x >> 5; row < LIN_M && m0 + row < tokens; row += LIN_WARPS) {
        float v[6];
#pragma unroll
        for (int k = 0; k < 6; ++k) v[k] = __half2float(bsmem[stage_offset(bsmem, row, k * 32 + lane)]);
        normalize_row(v);
#pragma unroll
        for (int k = 0; k < 6; ++k)
            bsmem[stage_offset(bsmem, row, k * 32 + lane)] =
                __float2half_rn(lane < 30 ? v[k] * gamma[k * 32 + lane] + beta[k * 32 + lane] : 0.0f);
        __syncwarp();
        // The row leaves in 16-byte pieces; 2-byte writes here cost about 15% of the kernel.
        if (lane < 24)
            *reinterpret_cast<uint4*>(hidden + (size_t(tokens) + m0 + row) * 192 + lane * 8) =
                *reinterpret_cast<const uint4*>(bsmem + stage_offset(bsmem, row, lane * 8));
    }
}

#define DAT2_PROJ_FC1_KERNEL(NAME, HALF_ACC, SPATIAL, R)                                                          \
    extern "C" __global__ LIN_BOUNDS void NAME(R* x, const R* x_in, const __half* att, const __half* cv, const float* cmap,        \
                                    const float* si_w1, const float* si_b1, const float* si_w2,                   \
                                    const float* si_b2, const __half* proj_w, const float* proj_b,                \
                                    __half* hidden, const __half* fc1_w, const float* fc1_b, const float* gamma,  \
                                    const float* beta, int tokens, int area) {                                    \
        proj_fc1_impl<HALF_ACC, SPATIAL>(x, x_in, att, cv, cmap, si_w1, si_b1, si_w2, si_b2, proj_w, proj_b, hidden,\
                                         fc1_w, fc1_b, gamma, beta, tokens, area);                                \
    }
DAT2_PROJ_FC1_KERNEL(proj_fc1_mixed_spatial, false, true, float)
DAT2_PROJ_FC1_KERNEL(proj_fc1_mixed_channel, false, false, float)
DAT2_PROJ_FC1_KERNEL(proj_fc1_fp16_spatial, true, true, __half)
DAT2_PROJ_FC1_KERNEL(proj_fc1_fp16_channel, true, false, __half)

// -----------------------------------------------------------------------------
// Spatial window attention (half, tensor cores)
// -----------------------------------------------------------------------------

__device__ __forceinline__ int attn_region(int coord, int extent, int window, int shift) {
    if (coord < extent - window) return 0;
    return coord < extent - shift ? 1 : 2;
}

// HalfScore accumulates QK^T in FP16, doubling Tensor Core throughput; the softmax
// statistics and the output stay FP32.
template<bool Shifted, bool HalfScore>
__device__ __forceinline__ void spatial_attn_half_impl(__half* out, const __half* qkv, const float* table,
                                                       int n, int h, int w, int h_sp, int w_sp, int shift_y,
                                                       int shift_x, int padded_h, int padded_w, int head_base) {
    constexpr float LOG2E = 1.4426950408889634f;
    extern __shared__ unsigned char dyn_smem[];
    __half* ks = reinterpret_cast<__half*>(dyn_smem);
    __half* vs = ks + 256 * 32;
    // Q only lives here until it is in registers, then V takes its place.
    __half* qs = vs;
    float* bsh = reinterpret_cast<float*>(vs + 256 * 32);
    unsigned char* regs = reinterpret_cast<unsigned char*>(bsh + 945);

    // Windows are 8 or 32 wide, and dividing by a variable is slow.
    const int w_log = w_sp == 32 ? 5 : 3;
    const int windows_w = padded_w >> w_log;
    const int win = blockIdx.x;
    const int y0 = (win / windows_w) * h_sp;
    const int x0 = (win - (win / windows_w) * windows_w) * w_sp;
    const int head_local = blockIdx.y;
    const int head_index = head_base + head_local;
    const int head_slot = head_index * 32;
    const int batch = blockIdx.z;
    if (batch >= n) return;
    const int tid = threadIdx.x;

    for (int idx = tid; idx < 945; idx += 256) bsh[idx] = table[idx * 3 + head_local] * LOG2E;
    if constexpr (Shifted) {
        if (tid < 256) {
            const int y_roll = y0 + (tid >> w_log);
            const int x_roll = x0 + (tid & (w_sp - 1));
            const int ry = attn_region(y_roll, padded_h, h_sp, shift_y);
            const int rx = attn_region(x_roll, padded_w, w_sp, shift_x);
            regs[tid] = static_cast<unsigned char>(ry * 3 + rx);
        }
    }

    const __half* v_src[4];
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int t = pass * 64 + (tid >> 2);
        const int u = tid & 3;
        const int ty = t >> w_log;
        const int tx = t - ty * w_sp;
        int py = y0 + ty;
        int px = x0 + tx;
        if constexpr (Shifted) {
            py += shift_y;
            px += shift_x;
            if (py >= padded_h) py -= padded_h;
            if (px >= padded_w) px -= padded_w;
        }
        const bool valid = py < h && px < w;
        const __half* src = qkv + (size_t(batch) * h * w + size_t(py) * w + px) * 192 + head_slot + u * 8;
        const size_t plane = size_t(n) * h * w * 192;
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        uint4 q4 = zero, k4 = zero;
        if (valid) {
            q4 = *reinterpret_cast<const uint4*>(src);
            k4 = *reinterpret_cast<const uint4*>(src + plane);
        }
        v_src[pass] = valid ? src + 2 * plane : nullptr;
        *reinterpret_cast<uint4*>(qs + swizzle32(t, u)) = q4;
        *reinterpret_cast<uint4*>(ks + swizzle32(t, u)) = k4;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q4 = lane & 3;

    unsigned qfrag[2][2][4];
#pragma unroll
    for (int qt = 0; qt < 2; ++qt) {
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int row = warp * 32 + qt * 16 + (lane & 15);
            const int chunk = kk * 2 + (lane >> 4);
            load_matrix_x4(qfrag[qt][kk], qs + swizzle32(row, chunk));
        }
    }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 4; ++pass)
        copy_async(vs + swizzle32(pass * 64 + (tid >> 2), tid & 3), v_src[pass] ? v_src[pass] : qkv, v_src[pass] != nullptr);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float m[2][2];
    float l[2][2];
#pragma unroll
    for (int qt = 0; qt < 2; ++qt) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            m[qt][hr] = -inf_f();
            l[qt][hr] = 0.0f;
        }
    }
    Accumulator<false> o[2][4];
    int base_q[2][2];
    unsigned char regq[2][2];
    const int tw = 2 * w_sp - 1;
#pragma unroll
    for (int qt = 0; qt < 2; ++qt) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int row_in_16 = g + 8 * hr;
            const int q_tok = warp * 32 + qt * 16 + row_in_16;
            const int qy = q_tok >> w_log;
            const int qx = q_tok - qy * w_sp;
            base_q[qt][hr] = (qy + h_sp - 1) * tw + (qx + w_sp - 1);
            regq[qt][hr] = Shifted ? regs[q_tok] : 0;
        }
    }

    const float score_scale = 0.18257418583505536f * LOG2E;
    const float mask_penalty = -100.0f * LOG2E;

    for (int first = 0; first < 256; first += 16) {
        unsigned kfrag[2][4];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int row = first + (lane & 7) + ((lane >> 4) << 3);
            const int chunk = kk * 2 + ((lane >> 3) & 1);
            load_matrix_x4(kfrag[kk], ks + swizzle32(row, chunk));
        }
        Accumulator<HalfScore> s[2][2];
        unsigned p_frag[2][4];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
            for (int qt = 0; qt < 2; ++qt) {
                s[qt][0].mma(qfrag[qt][kk], kfrag[kk][0], kfrag[kk][1]);
                s[qt][1].mma(qfrag[qt][kk], kfrag[kk][2], kfrag[kk][3]);
            }
        }
        const int k0 = first + q4 * 2;
        const int k1 = first + 8 + q4 * 2;
        int key_idx[4];
        unsigned char regk[4];
        const int keys[4] = {k0, k0 + 1, k1, k1 + 1};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ky = keys[i] >> w_log;
            const int kx = keys[i] - ky * w_sp;
            key_idx[i] = ky * tw + kx;
            regk[i] = Shifted ? regs[keys[i]] : 0;
        }
#pragma unroll
        for (int qt = 0; qt < 2; ++qt) {
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const float2 raw0 = s[qt][0].pair(hr);
                const float2 raw1 = s[qt][1].pair(hr);
                float sc[4];
                sc[0] = raw0.x * score_scale + bsh[base_q[qt][hr] - key_idx[0]];
                sc[1] = raw0.y * score_scale + bsh[base_q[qt][hr] - key_idx[1]];
                sc[2] = raw1.x * score_scale + bsh[base_q[qt][hr] - key_idx[2]];
                sc[3] = raw1.y * score_scale + bsh[base_q[qt][hr] - key_idx[3]];
                if constexpr (Shifted) {
                    if (regq[qt][hr] != regk[0]) sc[0] += mask_penalty;
                    if (regq[qt][hr] != regk[1]) sc[1] += mask_penalty;
                    if (regq[qt][hr] != regk[2]) sc[2] += mask_penalty;
                    if (regq[qt][hr] != regk[3]) sc[3] += mask_penalty;
                }
                float lmax = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
                lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
                lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 2));
                const float m_new = fmaxf(m[qt][hr], lmax);
                const float alpha = fast_exp2(m[qt][hr] - m_new);
                l[qt][hr] *= alpha;
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    o[qt][np].c[2 * hr] *= alpha;
                    o[qt][np].c[2 * hr + 1] *= alpha;
                }
                const float p0 = fast_exp2(sc[0] - m_new);
                const float p1 = fast_exp2(sc[1] - m_new);
                const float p2 = fast_exp2(sc[2] - m_new);
                const float p3 = fast_exp2(sc[3] - m_new);
                float lsum = p0 + p1 + p2 + p3;
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
                l[qt][hr] += lsum;
                m[qt][hr] = m_new;
                store_pair(reinterpret_cast<__half*>(&p_frag[qt][hr]), p0, p1);
                store_pair(reinterpret_cast<__half*>(&p_frag[qt][2 + hr]), p2, p3);
            }
        }
#pragma unroll
        for (int dp = 0; dp < 2; ++dp) {
            unsigned vfrag[4];
            const int row = first + (lane & 15);
            const int chunk = dp * 2 + (lane >> 4);
            load_matrix_x4_trans(vfrag, vs + swizzle32(row, chunk));
#pragma unroll
            for (int qt = 0; qt < 2; ++qt) {
                o[qt][dp * 2].mma(p_frag[qt], vfrag[0], vfrag[1]);
                o[qt][dp * 2 + 1].mma(p_frag[qt], vfrag[2], vfrag[3]);
            }
        }
    }

#pragma unroll
    for (int qt = 0; qt < 2; ++qt) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int row_in_16 = g + 8 * hr;
            const int q_tok = warp * 32 + qt * 16 + row_in_16;
            const int ty = q_tok >> w_log;
            const int tx = q_tok - ty * w_sp;
            int py = y0 + ty;
            int px = x0 + tx;
            if constexpr (Shifted) {
                py += shift_y;
                px += shift_x;
                if (py >= padded_h) py -= padded_h;
                if (px >= padded_w) px -= padded_w;
            }
            if (py >= h || px >= w) continue;
            const float inv = l[qt][hr] > 0.0f ? 1.0f / l[qt][hr] : 0.0f;
            const size_t pixel = size_t(batch) * h * w + size_t(py) * w + px;
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                const float2 v = o[qt][np].pair(hr);
                const int dim = np * 8 + q4 * 2;
                const half2 h2 = __floats2half2_rn(v.x * inv, v.y * inv);
                *reinterpret_cast<unsigned*>(out + pixel * 192 + head_slot + dim) =
                    *reinterpret_cast<const unsigned*>(&h2);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void spatial_attn_half(__half* out, const __half* qkv, const float* table, int n, int h,
                                             int w, int h_sp, int w_sp, int shift_y, int shift_x, int padded_h,
                                             int padded_w, int head_base) {
    spatial_attn_half_impl<false, false>(out, qkv, table, n, h, w, h_sp, w_sp, shift_y, shift_x, padded_h, padded_w,
                                  head_base);
}
extern "C" __global__ __launch_bounds__(256, 2) void spatial_attn_half_shifted(__half* out, const __half* qkv, const float* table, int n,
                                                     int h, int w, int h_sp, int w_sp, int shift_y, int shift_x,
                                                     int padded_h, int padded_w, int head_base) {
    spatial_attn_half_impl<true, false>(out, qkv, table, n, h, w, h_sp, w_sp, shift_y, shift_x, padded_h, padded_w,
                                 head_base);
}
extern "C" __global__ __launch_bounds__(256, 2) void spatial_attn_fp16(__half* out, const __half* qkv, const float* table, int n, int h,
                                             int w, int h_sp, int w_sp, int shift_y, int shift_x, int padded_h,
                                             int padded_w, int head_base) {
    spatial_attn_half_impl<false, true>(out, qkv, table, n, h, w, h_sp, w_sp, shift_y, shift_x, padded_h, padded_w,
                                  head_base);
}
extern "C" __global__ __launch_bounds__(256, 2) void spatial_attn_fp16_shifted(__half* out, const __half* qkv, const float* table, int n,
                                                     int h, int w, int h_sp, int w_sp, int shift_y, int shift_x,
                                                     int padded_h, int padded_w, int head_base) {
    spatial_attn_half_impl<true, true>(out, qkv, table, n, h, w, h_sp, w_sp, shift_y, shift_x, padded_h, padded_w,
                                 head_base);
}

// -----------------------------------------------------------------------------
// Spatial window attention (FP32, CUDA cores)
// -----------------------------------------------------------------------------

template<bool Shifted>
__device__ __forceinline__ void spatial_attn_f32_impl(float* out, const float* qkv, const float* table, int n,
                                                      int h, int w, int h_sp, int w_sp, int shift_y, int shift_x,
                                                      int padded_h, int padded_w, int head_base) {
    extern __shared__ float smem_f32[];
    float* ksm = smem_f32;
    float* vsm = ksm + 256 * 32;
    float* bsh = vsm + 256 * 32;
    unsigned char* regs = reinterpret_cast<unsigned char*>(bsh + 945);

    const int windows_w = padded_w / w_sp;
    const int win = blockIdx.x;
    const int y0 = (win / windows_w) * h_sp;
    const int x0 = (win - (win / windows_w) * windows_w) * w_sp;
    const int head_local = blockIdx.y;
    const int head_index = head_base + head_local;
    const int head_slot = head_index * 32;
    const int batch = blockIdx.z;
    if (batch >= n) return;
    const int tid = threadIdx.x;
    for (int idx = tid; idx < 945; idx += 256) bsh[idx] = table[idx * 3 + head_local];
    if constexpr (Shifted) {
        if (tid < 256) {
            const int y_roll = y0 + tid / w_sp;
            const int x_roll = x0 + tid % w_sp;
            regs[tid] = static_cast<unsigned char>(attn_region(y_roll, padded_h, h_sp, shift_y) * 3 +
                                                    attn_region(x_roll, padded_w, w_sp, shift_x));
        }
    }

    for (int idx = tid; idx < 256 * 8; idx += 256) {
        const int t = idx >> 3;
        const int chunk = idx & 7;
        const int ty = t / w_sp;
        const int tx = t - ty * w_sp;
        int py = y0 + ty;
        int px = x0 + tx;
        if constexpr (Shifted) {
            py += shift_y;
            px += shift_x;
            if (py >= padded_h) py -= padded_h;
            if (px >= padded_w) px -= padded_w;
        }
        const bool valid = py < h && px < w;
        const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 k4 = zero, v4 = zero;
        if (valid) {
            const size_t pixel = size_t(batch) * h * w + size_t(py) * w + px;
            k4 = *reinterpret_cast<const float4*>(qkv + pixel * 576 + 192 + head_slot + chunk * 4);
            v4 = *reinterpret_cast<const float4*>(qkv + pixel * 576 + 384 + head_slot + chunk * 4);
        }
        *reinterpret_cast<float4*>(ksm + t * 32 + chunk * 4) = k4;
        *reinterpret_cast<float4*>(vsm + t * 32 + chunk * 4) = v4;
    }
    __syncthreads();

    const int q_tok = tid;
    const int qy = q_tok / w_sp;
    const int qx = q_tok - qy * w_sp;
    int py = y0 + qy;
    int px = x0 + qx;
    if constexpr (Shifted) {
        py += shift_y;
        px += shift_x;
        if (py >= padded_h) py -= padded_h;
        if (px >= padded_w) px -= padded_w;
    }
    const bool valid_q = py < h && px < w;
    float q[30];
    if (valid_q) {
        const size_t pixel = size_t(batch) * h * w + size_t(py) * w + px;
        const float* qp = qkv + pixel * 576 + head_slot;
#pragma unroll
        for (int d = 0; d < 30; ++d) q[d] = qp[d];
    } else {
#pragma unroll
        for (int d = 0; d < 30; ++d) q[d] = 0.0f;
    }

    float o[30];
#pragma unroll
    for (int d = 0; d < 30; ++d) o[d] = 0.0f;
    float m = -inf_f();
    float l = 0.0f;
    const int tw = 2 * w_sp - 1;
    const int base_q = (qy + h_sp - 1) * tw + (qx + w_sp - 1);
    const unsigned char regq = Shifted ? regs[q_tok] : 0;
    constexpr float LOG2E = 1.4426950408889634f;
    const float score_scale = 0.18257418583505536f * LOG2E;
    const float mask_penalty = -100.0f * LOG2E;

    for (int j = 0; j < 256; ++j) {
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < 30; ++d) dot += q[d] * ksm[j * 32 + d];
        const int ky = j / w_sp;
        const int kx = j - ky * w_sp;
        float score = dot * score_scale + bsh[base_q - (ky * tw + kx)] * LOG2E;
        if constexpr (Shifted) {
            if (regq != regs[j]) score += mask_penalty;
        }
        if (score > m) {
            const float alpha = fast_exp2(m - score);
            l *= alpha;
#pragma unroll
            for (int d = 0; d < 30; ++d) o[d] *= alpha;
            m = score;
        }
        const float p = fast_exp2(score - m);
        l += p;
#pragma unroll
        for (int d = 0; d < 30; ++d) o[d] += p * vsm[j * 32 + d];
    }
    if (!valid_q) return;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    const size_t pixel = size_t(batch) * h * w + size_t(py) * w + px;
    float* dst = out + pixel * 192 + head_slot;
#pragma unroll
    for (int d = 0; d < 30; ++d) dst[d] = o[d] * inv;
    dst[30] = 0.0f;
    dst[31] = 0.0f;
}

extern "C" __global__ void spatial_attn_f32(float* out, const float* qkv, const float* table, int n, int h, int w,
                                            int h_sp, int w_sp, int shift_y, int shift_x, int padded_h,
                                            int padded_w, int head_base) {
    spatial_attn_f32_impl<false>(out, qkv, table, n, h, w, h_sp, w_sp, shift_y, shift_x, padded_h, padded_w,
                                 head_base);
}
extern "C" __global__ void spatial_attn_f32_shifted(float* out, const float* qkv, const float* table, int n, int h,
                                                    int w, int h_sp, int w_sp, int shift_y, int shift_x,
                                                    int padded_h, int padded_w, int head_base) {
    spatial_attn_f32_impl<true>(out, qkv, table, n, h, w, h_sp, w_sp, shift_y, shift_x, padded_h, padded_w,
                                head_base);
}
