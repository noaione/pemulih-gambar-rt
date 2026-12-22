#include "../../common/tensor_core.cuh"
#include <cuda_fp16.h>

// FDAT on NHWC features. H heads of 30 channels sit in 32-slot lanes, S = 32 * H slots per token
// with two zero slots per head. FP32 works on [tokens][S] planes Q, K, V and N, the normalized input of
// the depthwise branch; attention writes Q and the branch K, both dead by then. The half modes have
// three planes: one for the attention output or V, and two that hold N, the branch of spatial blocks and
// the FFN's hidden channels. The FFN runs in strips of window rows, and its hidden channels only exist
// for the strip in use, see `Rows`.
// T stores activations and R the residual stream: both FP32, FP16 and FP32, or both FP16.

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

// The FP16 modes use a tanh fit, FP32 the exact function.
template<typename T>
__device__ __forceinline__ float gelu(float x) {
    if constexpr (sizeof(T) == 4) {
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
    } else {
        const float x2 = fminf(x * x, 100.0f);
        const float arg = x * (0.797704294f + x2 * (0.0368194288f - 0.000320606758f * x2));
        return 0.5f * x * (1.0f + fast_tanh(arg));
    }
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float load(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float load(const float* p) { return *p; }
__device__ __forceinline__ void store(__half* p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ void store(float* p, float v) { *p = v; }

__device__ __forceinline__ float2 load_pair(const __half* p) {
    return __half22float2(*reinterpret_cast<const __half2*>(p));
}
__device__ __forceinline__ float2 load_pair(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ void store_pair(__half* p, float a, float b) {
    *reinterpret_cast<__half2*>(p) = __floats2half2_rn(a, b);
}
__device__ __forceinline__ void store_pair(float* p, float a, float b) {
    *reinterpret_cast<float2*>(p) = make_float2(a, b);
}

__device__ __forceinline__ void load_matrix_x4_trans(unsigned (&r)[4], const half* pointer) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(shared_address(pointer))
                 : "memory");
}

// -----------------------------------------------------------------------------
// Input, output and elementwise sums
// -----------------------------------------------------------------------------

// NCHW RGB to NHWC with a u x u pixel unshuffle, reflecting the last rows and columns up to a
// multiple of u. `lanes` pads the 3 * u * u channels; fh and fw count unshuffled pixels.
template<typename T, typename I>
__device__ __forceinline__ void pack_impl(T* out, const I* in, int n, int h, int w, int fh, int fw, int u, int lanes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * fh * fw * lanes) return;
    const int pixel = idx / lanes;
    const int channel = idx - pixel * lanes;
    float v = 0.0f;
    if (channel < 3 * u * u) {
        const int batch = pixel / (fh * fw);
        const int local = pixel - batch * fh * fw;
        int y = (local / fw) * u + (channel / u) % u;
        int x = (local % fw) * u + channel % u;
        if (y >= h) y = 2 * (h - 1) - y;
        if (x >= w) x = 2 * (w - 1) - x;
        v = load(in + (size_t(batch) * 3 + channel / (u * u)) * h * w + size_t(y) * w + x);
    }
    store(out + idx, v);
}

// [height][width][8] pixels to NCHW, dropping the rows and columns that the reflection added.
template<typename T, typename O>
__device__ __forceinline__ void unpack_impl(O* out, const T* raw, const float* bias, int n, int height, int width,
                                            int oh, int ow) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * oh * ow) return;
    const int batch = idx / (oh * ow);
    const int local = idx - batch * oh * ow;
    const T* px = raw + (size_t(batch) * height * width + size_t(local / ow) * width + local % ow) * 8;
#pragma unroll
    for (int c = 0; c < 3; ++c) store(out + (size_t(batch) * 3 + c) * oh * ow + local, load(px + c) + bias[c]);
}

// out = a + b + bias; `b` and `bias` may be null.
template<int H, typename D, typename A, typename B>
__device__ __forceinline__ void sum_impl(D* out, const A* a, const B* b, const float* bias, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float v = load(a + idx);
    if (b) v += load(b + idx);
    if (bias) v += bias[idx % (32 * H)];
    store(out + idx, v);
}

// [h][w][4 phases][raw_lanes] to [2h][2w][lanes], adding the bias and padding with zeros. With the
// convolution before it this is a 4x4 transposed convolution of stride 2.
template<bool Gelu, typename T>
__device__ __forceinline__ void shuffle_impl(T* out, const T* raw, const float* bias, int n, int h, int w,
                                             int raw_lanes, int lanes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * h * w * 4 * lanes) return;
    const int at = idx / lanes;
    const int c = idx - at * lanes;
    const int pixel = at >> 2;
    const int row = pixel / w; // Batch items are consecutive rows.
    float v = c < raw_lanes ? load(raw + size_t(at) * raw_lanes + c) + bias[c] : 0.0f;
    if constexpr (Gelu) v = gelu<T>(v);
    store(out + (size_t(2 * row + ((at >> 1) & 1)) * 2 * w + 2 * (pixel - row * w) + (at & 1)) * lanes + c, v);
}

// -----------------------------------------------------------------------------
// LayerNorm on one token spread over a warp
// -----------------------------------------------------------------------------

template<int H>
__device__ __forceinline__ void layernorm(float (&v)[H], const float* gamma, const float* beta) {
    const int lane = threadIdx.x & 31;
    const bool real = lane < 30;
    float sum = 0.0f, sq = 0.0f;
#pragma unroll
    for (int k = 0; k < H; ++k) sum += real ? v[k] : 0.0f;
    const float mean = warp_sum(sum) * (1.0f / (30 * H));
#pragma unroll
    for (int k = 0; k < H; ++k) {
        v[k] = real ? v[k] - mean : 0.0f;
        sq += v[k] * v[k];
    }
    const float inv = rsqrtf(warp_sum(sq) * (1.0f / (30 * H)) + 1e-5f);
#pragma unroll
    for (int k = 0; k < H; ++k) v[k] = real ? v[k] * inv * gamma[k * 32 + lane] + beta[k * 32 + lane] : 0.0f;
}

// -----------------------------------------------------------------------------
// Depthwise 3x3 over planes of S channels, 64 channels per block
// -----------------------------------------------------------------------------

// Branch: GELU(conv(in)), adding the output's channel sums to `sums` if given. Otherwise conv(in),
// after a GELU on the input for FP32, whose linear layers have no activation.
template<int H, bool Branch, typename T>
__device__ __forceinline__ void depthwise_impl(T* out, const T* in, const float* weight, float* sums, int n, int h,
                                               int w) {
    constexpr int S = 32 * H;
    constexpr int TILE_H = sizeof(T) == 2 ? 16 : 8;
    constexpr int TILE_W = 16;
    constexpr int SMEM_W = TILE_W + 2;
    constexpr int SMEM_PIX = (TILE_H + 2) * SMEM_W;
    constexpr int EPC = 16 / sizeof(T);
    constexpr int CHUNKS = 64 / EPC;
    __shared__ __align__(16) T smem[SMEM_PIX * 64];
    __shared__ float red[8][64];

    const int plane = blockIdx.x / (S / 64);
    const int group = blockIdx.x % (S / 64);
    const int tiles_h = (h + TILE_H - 1) / TILE_H;
    const int batch = blockIdx.z / tiles_h;
    const int bx0 = blockIdx.y * TILE_W;
    const int by0 = (blockIdx.z - batch * tiles_h) * TILE_H;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const size_t base = (size_t(plane) * n + batch) * h * w * S + group * 64;
    const T* src = in + base;
    T* dst = out + base;
    const float* taps = weight + plane * 9 * S + group * 64 + lane * 2;

    for (int idx = tid; idx < SMEM_PIX * CHUNKS; idx += 256) {
        const int pix = idx / CHUNKS;
        const int chunk = idx - pix * CHUNKS;
        const int gy = by0 + pix / SMEM_W - 1;
        const int gx = bx0 + pix % SMEM_W - 1;
        const bool valid = gy >= 0 && gy < h && gx >= 0 && gx < w;
        const T* from = valid ? src + (size_t(gy) * w + gx) * S + chunk * EPC : src;
        T* to = smem + pix * 64 + chunk * EPC;
        if constexpr (sizeof(T) == 2) {
            copy_async(to, from, valid);
        } else {
            float4 v = valid ? *reinterpret_cast<const float4*>(from) : make_float4(0.f, 0.f, 0.f, 0.f);
            if constexpr (!Branch) v = make_float4(gelu<T>(v.x), gelu<T>(v.y), gelu<T>(v.z), gelu<T>(v.w));
            *reinterpret_cast<float4*>(to) = v;
        }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float2 wt[9];
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) wt[tap] = load_pair(taps + tap * S);
    float2 sum = make_float2(0.0f, 0.0f);
    for (int p = warp_id; p < TILE_H * TILE_W; p += 8) {
        const int py = p / TILE_W;
        const int px = p % TILE_W;
        if (by0 + py >= h || bx0 + px >= w) continue;
        float2 a = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const float2 v = load_pair(smem + ((py + tap / 3) * SMEM_W + px + tap % 3) * 64 + lane * 2);
            a.x += v.x * wt[tap].x;
            a.y += v.y * wt[tap].y;
        }
        if constexpr (Branch) {
            a = make_float2(gelu<T>(a.x), gelu<T>(a.y));
            sum.x += a.x;
            sum.y += a.y;
        }
        store_pair(dst + (size_t(by0 + py) * w + bx0 + px) * S + lane * 2, a.x, a.y);
    }
    if constexpr (Branch) {
        if (!sums) return; // Only spatial blocks pool this branch.
        red[warp_id][lane * 2] = sum.x;
        red[warp_id][lane * 2 + 1] = sum.y;
        __syncthreads();
        if (tid < 64) {
            float total = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) total += red[i][tid];
            atomicAdd(&sums[batch * S + group * 64 + tid], total);
        }
    }
}

// sigmoid(W2 GELU(W1 mean)) per batch item, at most 256 hidden channels.
template<int H, typename T>
__device__ __forceinline__ void channel_map_impl(float* cmap, const float* sums, const float* w1, const float* w2,
                                                 int area, int hidden_dim) {
    constexpr int S = 32 * H;
    __shared__ float mean[S];
    __shared__ float hidden[256];
    const int tid = threadIdx.x;
    if (tid < S) mean[tid] = sums[blockIdx.x * S + tid] / float(area);
    __syncthreads();
    if (tid < hidden_dim) {
        float v = 0.0f;
        for (int i = 0; i < S; ++i) v += w1[tid * S + i] * mean[i];
        hidden[tid] = gelu<T>(v);
    }
    __syncthreads();
    if (tid < S) {
        float v = 0.0f;
        for (int i = 0; i < hidden_dim; ++i) v += w2[tid * hidden_dim + i] * hidden[i];
        cmap[blockIdx.x * S + tid] = sigmoid(v);
    }
}

// The block's first residual for one token: p is the projected attention, c the depthwise branch.
// `gate` is the channel map in spatial blocks and the weights of the spatial map in channel blocks.
template<int H, bool Spatial>
__device__ __forceinline__ void interact(float (&v)[H], const float (&p)[H], const float (&c)[H], const float* gate) {
    const int lane = threadIdx.x & 31;
    if constexpr (Spatial) {
#pragma unroll
        for (int k = 0; k < H; ++k) v[k] += p[k] * gate[k * 32 + lane] + c[k];
    } else {
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < H; ++k) dot += p[k] * gate[k * 32 + lane];
        const float map = sigmoid(warp_sum(dot));
#pragma unroll
        for (int k = 0; k < H; ++k) v[k] += p[k] + c[k] * map;
    }
}

// -----------------------------------------------------------------------------
// FP32 block steps around the cuBLASLt linear layers
// -----------------------------------------------------------------------------

// N = LN(x), after x += conv when the previous group's convolution is given.
template<int H>
__device__ __forceinline__ void norm_f32_impl(float* out, float* x, const float* conv, const float* gamma,
                                              const float* beta, int tokens) {
    const int token = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (token >= tokens) return;
    const size_t at = size_t(token) * 32 * H + (threadIdx.x & 31);
    float v[H];
#pragma unroll
    for (int k = 0; k < H; ++k) {
        v[k] = x[at + k * 32];
        if (conv) {
            v[k] += conv[at + k * 32];
            x[at + k * 32] = v[k];
        }
    }
    layernorm<H>(v, gamma, beta);
#pragma unroll
    for (int k = 0; k < H; ++k) out[at + k * 32] = v[k];
}

// x = x_in + interaction, then N = LN(x).
template<int H, bool Spatial>
__device__ __forceinline__ void residual_f32_impl(float* x, const float* x_in, const float* proj, const float* proj_b,
                                                  const float* cv, const float* gate, float* out, const float* gamma,
                                                  const float* beta, int tokens, int area) {
    constexpr int S = 32 * H;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (token >= tokens) return;
    const size_t at = size_t(token) * S + lane;
    float v[H], p[H], c[H];
#pragma unroll
    for (int k = 0; k < H; ++k) {
        v[k] = x_in[at + k * 32];
        p[k] = proj[at + k * 32] + proj_b[k * 32 + lane];
        c[k] = cv[at + k * 32];
    }
    interact<H, Spatial>(v, p, c, Spatial ? gate + (token / area) * S : gate);
#pragma unroll
    for (int k = 0; k < H; ++k) x[at + k * 32] = v[k];
    layernorm<H>(v, gamma, beta);
#pragma unroll
    for (int k = 0; k < H; ++k) out[at + k * 32] = v[k];
}

// -----------------------------------------------------------------------------
// Channel attention: Q^T K over every token of a tile, FP32 sums
// -----------------------------------------------------------------------------

// `splits` is the number of partial sums per Gram matrix, `gram_splits` in the session. It is also the
// blocks per batch item of the half modes' kernel.
template<int H>
__device__ __forceinline__ void gram_f32_impl(float* partial, const float* qkv, int n, int area, int splits) {
    constexpr int S = 32 * H;
    __shared__ float sq[64 * 32];
    __shared__ float sk[64 * 32];
    const int split = blockIdx.x;
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    const int tid = threadIdx.x;
    const int start = int((long long)split * area / splits);
    const int end = int((long long)(split + 1) * area / splits);
    const float* q_src = qkv + size_t(batch) * area * S + head * 32;
    const float* k_src = q_src + size_t(n) * area * S;
    float acc[4] = {}, qn = 0.0f, kn = 0.0f;
    for (int pos = start; pos < end; pos += 64) {
        const int count = min(64, end - pos);
        for (int idx = tid; idx < count * 32; idx += 256) {
            const size_t at = size_t(pos + (idx >> 5)) * S + (idx & 31);
            sq[idx] = q_src[at];
            sk[idx] = k_src[at];
        }
        __syncthreads();
        for (int m = 0; m < 4; ++m) {
            const int p = tid + m * 256;
            if (p >= 900) break;
            for (int t = 0; t < count; ++t) acc[m] += sq[t * 32 + p / 30] * sk[t * 32 + p % 30];
        }
        if (tid < 30) {
            for (int t = 0; t < count; ++t) {
                qn += sq[t * 32 + tid] * sq[t * 32 + tid];
                kn += sk[t * 32 + tid] * sk[t * 32 + tid];
            }
        }
        __syncthreads();
    }
    float* dst = partial + ((batch * H + head) * splits + split) * 960;
    if (tid < 30) {
        dst[900 + tid] = qn;
        dst[930 + tid] = kn;
    }
    for (int m = 0; m < 4; ++m) {
        if (tid + m * 256 < 900) dst[tid + m * 256] = acc[m];
    }
}

__device__ __forceinline__ float square_sum(unsigned packed) {
    const float2 v = __half22float2(*reinterpret_cast<const half2*>(&packed));
    return v.x * v.x + v.y * v.y;
}

// One row of one head's attention matrix per block of 32 threads.
template<int H>
__device__ __forceinline__ void channel_softmax_impl(float* attn, const float* partial, const float* temperature,
                                                     int splits) {
    const int head = blockIdx.x / 30;
    const int i = blockIdx.x % 30;
    const int batch = blockIdx.y;
    const int lane = threadIdx.x;
    float g = 0.0f, qn = 0.0f, kn = 0.0f;
    const float* p = partial + (batch * H + head) * splits * 960;
    for (int s = 0; s < splits; ++s, p += 960) {
        qn += p[900 + i];
        if (lane < 30) {
            kn += p[930 + lane];
            g += p[i * 30 + lane];
        }
    }
    qn = fmaxf(sqrtf(qn), 1e-12f);
    kn = fmaxf(sqrtf(kn), 1e-12f);
    const float score = lane < 30 ? g / (qn * kn) * temperature[head] : -inf_f();
    const float top = warp_max(score);
    const float e = lane < 30 ? expf(score - top) : 0.0f;
    const float sum = warp_sum(e);
    if (lane < 30) attn[(batch * H + head) * 900 + i * 30 + lane] = e / sum;
}

// Q = V * attn^T for one head, 128 tokens per block.
template<int H>
__device__ __forceinline__ void channel_apply_impl(float* qkv, const float* attn, int n, int area) {
    constexpr int S = 32 * H;
    __shared__ float vs[128 * 32];
    __shared__ float as[900];
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int base = blockIdx.x * 128;
    const int count = min(128, area - base);
    float* dst = qkv + (size_t(batch) * area + base) * S + head * 32;
    const float* src = dst + 2 * size_t(n) * area * S;
    const float* am = attn + (batch * H + head) * 900;
    for (int idx = tid; idx < 900; idx += 256) as[idx] = am[idx];
    for (int idx = tid; idx < count * 32; idx += 256) vs[idx] = src[size_t(idx >> 5) * S + (idx & 31)];
    __syncthreads();
    for (int t = tid >> 5; t < count; t += 8) {
        float v = 0.0f;
        if (lane < 30) {
            for (int j = 0; j < 30; ++j) v += as[lane * 30 + j] * vs[t * 32 + j];
        }
        dst[size_t(t) * S + lane] = v;
    }
}

// -----------------------------------------------------------------------------
// FP32 attention in unshifted 8x8 windows, writing Q in place
// -----------------------------------------------------------------------------

constexpr float ATTN_SCALE = 0.18257418583505536f; // 30^-0.5
constexpr float LOG2E = 1.4426950408889634f;

// One thread per query of one head.
template<int H>
__device__ __forceinline__ void spatial_f32_impl(float* qkv, const float* table, int n, int h, int w) {
    constexpr int S = 32 * H;
    __shared__ float ks[64 * 32];
    __shared__ float vs[64 * 32];
    const int windows_w = (w + 7) / 8;
    const int y0 = (blockIdx.x / windows_w) * 8;
    const int x0 = (blockIdx.x % windows_w) * 8;
    const int head = blockIdx.y;
    const size_t plane = size_t(n) * h * w * S;
    float* base = qkv + size_t(blockIdx.z) * h * w * S + head * 32;
    const int tid = threadIdx.x;
    for (int idx = tid; idx < 64 * 32; idx += 64) {
        const int y = y0 + (idx >> 8);
        const int x = x0 + ((idx >> 5) & 7);
        const bool valid = y < h && x < w;
        const float* src = base + (size_t(y) * w + x) * S + (idx & 31);
        ks[idx] = valid ? src[plane] : 0.0f;
        vs[idx] = valid ? src[2 * plane] : 0.0f;
    }
    __syncthreads();
    const int y = y0 + (tid >> 3);
    const int x = x0 + (tid & 7);
    if (y >= h || x >= w) return;
    float* dst = base + (size_t(y) * w + x) * S;
    const float* bias = table + (head * 64 + tid) * 64;
    float q[30], score[64], top = -inf_f(), sum = 0.0f;
#pragma unroll
    for (int d = 0; d < 30; ++d) q[d] = dst[d];
    for (int j = 0; j < 64; ++j) {
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < 30; ++d) dot += q[d] * ks[j * 32 + d];
        score[j] = dot * ATTN_SCALE + bias[j];
        top = fmaxf(top, score[j]);
    }
    for (int j = 0; j < 64; ++j) {
        score[j] = expf(score[j] - top);
        sum += score[j];
    }
#pragma unroll
    for (int d = 0; d < 30; ++d) q[d] = 0.0f;
    for (int j = 0; j < 64; ++j) {
#pragma unroll
        for (int d = 0; d < 30; ++d) q[d] += score[j] * vs[j * 32 + d];
    }
#pragma unroll
    for (int d = 0; d < 30; ++d) dst[d] = q[d] / sum;
}

// -----------------------------------------------------------------------------
// Fused half-precision blocks. A CUDA block handles one 8x8 window of tokens, so it can also run the
// window attention and, with a one-pixel halo, the depthwise layers. Memory traffic bounds these
// kernels, not the Tensor Cores: fusing saves writing planes and reading them back.
// The input and weight stages together hold one FP32 output tile.
// -----------------------------------------------------------------------------

constexpr int LIN_M = 64;

template<int H> struct Lin {
    static constexpr int S = 32 * H;
    static constexpr int WARPS = 2 * H;
    static constexpr int THREADS = WARPS * 32;
    static constexpr int A = S * LIN_M;
    static constexpr int B = 2 * S * 32;
    static constexpr int ROWS = (LIN_M + WARPS - 1) / WARPS;
    static_assert((A + B) * sizeof(__half) >= LIN_M * S * sizeof(float), "FP32 tile must fit both stages");
};

// The index-th 8x8 window of batch item blockIdx.y.
struct Window {
    int h, w, y0, x0, batch;
    size_t first;

    __device__ __forceinline__ Window(int h_, int w_, int index) : h(h_), w(w_), batch(blockIdx.y) {
        const int columns = (w + 7) / 8;
        y0 = (index / columns) * 8;
        x0 = (index % columns) * 8;
        first = size_t(batch) * h * w;
    }
    __device__ __forceinline__ bool valid(int y, int x) const { return y >= 0 && y < h && x >= 0 && x < w; }
    // Rows 0 to 63 are the tokens of the window; some lie past the right and bottom edges.
    __device__ __forceinline__ bool valid(int row) const { return y0 + (row >> 3) < h && x0 + (row & 7) < w; }
    __device__ __forceinline__ size_t token(int row) const {
        return first + size_t(y0 + (row >> 3)) * w + x0 + (row & 7);
    }
};

// Where a block finds the rows of a plane with `count` of them per batch item. Fewer than the image has
// make a ring, a multiple of 8, that holds only the strips in use. `y0` is near the rows in use: less than
// `count` above all of them, and at most one row below. Dividing once per block matters.
struct Rows {
    int count, base;

    __device__ __forceinline__ Rows(int count_, int y0) : count(count_), base(y0 - y0 % count_) {}
    // A pixel index, which fits 32 bits: wider math costs `fc2_gram` registers it does not have.
    __device__ __forceinline__ size_t at(int batch, int w, int y, int x) const {
        y -= base;
        if (y < 0) y += count;
        else if (y >= count) y -= count;
        return size_t(unsigned((batch * count + y) * w + x));
    }
};

template<bool HalfAcc> using LinearTile = Accumulator<HalfAcc>[2][4];

// Weight stage of step `ks`: 32 columns of an [S][S] matrix from `weight` on.
template<int H>
__device__ __forceinline__ void stage_columns(__half* bsmem, int ks, const __half* weight) {
    constexpr int S = 32 * H;
    for (int idx = threadIdx.x; idx < S * 4; idx += Lin<H>::THREADS) {
        const int row = idx >> 2;
        const int chunk = idx & 3;
        copy_async_always(bsmem + (ks & 1) * (S * 32) + swizzle32(row, chunk), weight + size_t(row) * S + chunk * 8);
    }
}

// acc += the sum over STEPS of a [LIN_M][32] input times a [S][32] weight. `load(ks)` starts the copies
// of a step while the previous one runs, with `stage_columns` for the weight. `input(ks, row, chunk)`
// points to 8 halves. The weight stage is free on return.
template<int H, bool HalfAcc, int STEPS, typename L, typename F>
__device__ __forceinline__ void multiply_steps(L load, F input, const __half* bsmem, LinearTile<HalfAcc>& acc) {
    constexpr int S = 32 * H;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_m = (tid >> 5) & 1;
    const int warp_n = tid >> 6;
    load(0);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    for (int ks = 0; ks < STEPS; ++ks) {
        if (ks < STEPS - 1) {
            load(ks + 1);
            cp_async_commit();
        }
        const __half* bstage = bsmem + (ks & 1) * S * 32;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned a[2][4], b[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                load_matrix_x4(a[mt], input(ks, warp_m * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int g = 0; g < 2; ++g)
                load_matrix_x4(b[g], bstage + swizzle32(warp_n * 32 + g * 16 + ((lane >> 4) * 8) + (lane & 7),
                                                        kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][c].mma(a[m], b[c >> 1][(c & 1) * 2], b[c >> 1][(c & 1) * 2 + 1]);
            }
        }
        if (ks < STEPS - 1) cp_async_wait<0>();
        __syncthreads();
    }
}

// acc += asmem [LIN_M][S] x weight [S][S]. Both stages are free on return.
template<int H, bool HalfAcc>
__device__ __forceinline__ void multiply(const __half* asmem, __half* bsmem, const __half* weight,
                                         LinearTile<HalfAcc>& acc) {
    auto input = [&](int ks, int row, int chunk) { return asmem + ks * LIN_M * 32 + swizzle32(row, chunk); };
    auto load = [&](int ks) { stage_columns<H>(bsmem, ks, weight + ks * 32); };
    multiply_steps<H, HalfAcc, H>(load, input, bsmem, acc);
}

// Output stage offsets, XOR-swizzled so fragment stores and row reads avoid bank conflicts.
template<int H>
__device__ __forceinline__ int stage_offset(const __half*, int row, int col) {
    return row * 32 * H + (col ^ ((row & 7) << 3));
}
template<int H>
__device__ __forceinline__ int stage_offset(const float*, int row, int col) {
    return row * 32 * H + (col ^ ((row & 3) << 3));
}

// Input stage layout: one [LIN_M][32] tile per 32 channels, swizzled for ldmatrix.
__device__ __forceinline__ int tile_offset(int row, int k, int lane) {
    return k * LIN_M * 32 + swizzle32(row, lane >> 3) + (lane & 7);
}

template<int H, bool Gelu, bool HalfAcc, typename T>
__device__ __forceinline__ void stage_output(T* stage, const LinearTile<HalfAcc>& acc) {
    const int lane = threadIdx.x & 31;
    const int warp_m = (threadIdx.x >> 5) & 1;
    const int warp_n = threadIdx.x >> 6;
#pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
        const int col = warp_n * 32 + n8 * 8 + (lane & 3) * 2;
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            float2 v = acc[part >> 1][n8].pair(part & 1);
            if constexpr (Gelu) v = make_float2(gelu<__half>(v.x), gelu<__half>(v.y));
            store_pair(stage + stage_offset<H>(stage, warp_m * 32 + part * 8 + (lane >> 2), col), v.x, v.y);
        }
    }
}

template<int H>
__device__ __forceinline__ void write_rows(__half* out, const __half* stage, const Window& win, Rows rows) {
    for (int idx = threadIdx.x; idx < LIN_M * 4 * H; idx += Lin<H>::THREADS) {
        const int row = idx / (4 * H);
        const int col = (idx - row * 4 * H) * 8;
        if (!win.valid(row)) continue;
        const size_t token = rows.at(win.batch, win.w, win.y0 + (row >> 3), win.x0 + (row & 7));
        *reinterpret_cast<uint4*>(out + token * 32 * H + col) =
            *reinterpret_cast<const uint4*>(stage + stage_offset<H>(stage, row, col));
    }
}

template<int H>
__device__ __forceinline__ void stage_copy(__half* asmem, const __half* input, const Window& win) {
    for (int idx = threadIdx.x; idx < H * LIN_M * 4; idx += Lin<H>::THREADS) {
        const int chunk = idx & 3;
        const int row = (idx >> 2) % LIN_M;
        const int ks = (idx >> 2) / LIN_M;
        const bool valid = win.valid(row);
        copy_async(asmem + ks * LIN_M * 32 + swizzle32(row, chunk),
                   valid ? input + win.token(row) * 32 * H + ks * 32 + chunk * 8 : input, valid);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
}

// The window and its halo, [10][10][64] channels of `group`, zero outside the image.
template<int H>
__device__ __forceinline__ void stage_halo(__half* stage, const __half* input, int group, const Window& win,
                                           Rows rows) {
    static_assert(Lin<H>::B >= 100 * 64, "The halo must fit the weight stage");
    for (int idx = threadIdx.x; idx < 800; idx += Lin<H>::THREADS) {
        const int pixel = idx >> 3;
        const int chunk = idx & 7;
        const int y = win.y0 + pixel / 10 - 1;
        const int x = win.x0 + pixel % 10 - 1;
        const bool valid = win.valid(y, x);
        copy_async(stage + pixel * 64 + chunk * 8,
                   valid ? input + rows.at(win.batch, win.w, y, x) * 32 * H + group * 64 + chunk * 8 : input,
                   valid);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
}

// asmem = depthwise 3x3 of one S-channel plane, FP32 sums.
template<int H>
__device__ __forceinline__ void stage_depthwise(__half* asmem, __half* scratch, const __half* input,
                                                const float* weight, const Window& win, Rows rows) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int group = 0; group < H / 2; ++group) {
        stage_halo<H>(scratch, input, group, win, rows);
        float2 taps[9];
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) taps[tap] = load_pair(weight + tap * 32 * H + group * 64 + lane * 2);
        for (int row = warp; row < LIN_M; row += Lin<H>::WARPS) {
            const __half* corner = scratch + ((row >> 3) * 10 + (row & 7)) * 64 + lane * 2;
            float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int tap = 0; tap < 9; ++tap) {
                const float2 v = load_pair(corner + (tap / 3 * 10 + tap % 3) * 64);
                sum.x += v.x * taps[tap].x;
                sum.y += v.y * taps[tap].y;
            }
            store_pair(asmem + tile_offset(row, group * 2 + (lane >> 4), (lane & 15) * 2), sum.x, sum.y);
        }
        __syncthreads();
    }
}

// GELU(depthwise 3x3) of the normalized input, kept in registers for the rows of this warp.
template<int H>
__device__ __forceinline__ void hold_branch(__half2 (&hold)[Lin<H>::ROWS][H / 2], __half* scratch,
                                            const __half* input, const float* weight, const Window& win) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int group = 0; group < H / 2; ++group) {
        stage_halo<H>(scratch, input, group, win, Rows(win.h, 0));
        float2 taps[9];
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const float* at = weight + tap * 32 * H + group * 64 + lane;
            taps[tap] = make_float2(at[0], at[32]);
        }
#pragma unroll
        for (int i = 0; i < Lin<H>::ROWS; ++i) {
            const int row = warp + i * Lin<H>::WARPS;
            float2 sum = make_float2(0.0f, 0.0f);
            if (row < LIN_M) {
                const __half* corner = scratch + ((row >> 3) * 10 + (row & 7)) * 64 + lane;
#pragma unroll
                for (int tap = 0; tap < 9; ++tap) {
                    const __half* at = corner + (tap / 3 * 10 + tap % 3) * 64;
                    sum.x += __half2float(at[0]) * taps[tap].x;
                    sum.y += __half2float(at[32]) * taps[tap].y;
                }
            }
            hold[i][group] = __floats2half2_rn(gelu<__half>(sum.x), gelu<__half>(sum.y));
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float half_of(const __half2& v, int k) {
    return __half2float((k & 1) ? __high2half(v) : __low2half(v));
}

// Runs `row_values(i, row, at, v)` for this warp's i-th row, whose first element is `at`, then leaves
// LN(v) in asmem and, when given, in the N plane. The rows wait in registers because `row_values`
// may read both stages. Tokens outside the image become zero after the LayerNorm.
template<int H, typename F>
__device__ __forceinline__ void stage_norm(__half* asmem, __half* norm, const float* gamma, const float* beta,
                                           const Window& win, F row_values) {
    const int lane = threadIdx.x & 31;
    __half2 hold[Lin<H>::ROWS][H / 2];
#pragma unroll
    for (int i = 0; i < Lin<H>::ROWS; ++i) {
        const int row = (threadIdx.x >> 5) + i * Lin<H>::WARPS;
        float v[H] = {};
        if (row < LIN_M && win.valid(row)) {
            const size_t at = win.token(row) * 32 * H + lane;
            row_values(i, row, at, v);
            layernorm<H>(v, gamma, beta);
            if (norm) {
#pragma unroll
                for (int k = 0; k < H; ++k) store(norm + at + k * 32, v[k]);
            }
        }
#pragma unroll
        for (int k = 0; k < H / 2; ++k) hold[i][k] = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Lin<H>::ROWS; ++i) {
        const int row = (threadIdx.x >> 5) + i * Lin<H>::WARPS;
        if (row >= LIN_M) break;
#pragma unroll
        for (int k = 0; k < H; ++k)
            asmem[tile_offset(row, k, lane)] = (k & 1) ? __high2half(hold[i][k >> 1]) : __low2half(hold[i][k >> 1]);
    }
    __syncthreads();
}

// -----------------------------------------------------------------------------
// Attention in unshifted 8x8 windows. Tokens past the right and bottom edges have zero Q, K and V
// but keep their share of the softmax through the bias table.
// -----------------------------------------------------------------------------

// The weight stage becomes the product of the rows in asmem and `weight`, as one [LIN_M][32] tile per
// head that ldmatrix can read.
template<int H, bool HalfAcc>
__device__ __forceinline__ void project_heads(const __half* asmem, __half* bsmem, const __half* weight) {
    const int lane = threadIdx.x & 31;
    const int head = threadIdx.x >> 6;
    const int row0 = ((threadIdx.x >> 5) & 1) * 32;
    LinearTile<HalfAcc> acc;
    multiply<H, HalfAcc>(asmem, bsmem, weight, acc);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 v = acc[r >> 1][c].pair(r & 1);
            store_pair(bsmem + tile_offset(row0 + r * 8 + (lane >> 2), head, c * 8 + (lane & 3) * 2), v.x, v.y);
        }
    }
    __syncthreads();
}

// Projects the normalized rows in asmem and writes the attention output. A warp holds 32 queries of
// one head, the same tile as its linear output; only the fragments it still needs stay in registers.
template<int H, bool HalfAcc>
__device__ __forceinline__ void project_attention(__half* smem, __half* out, const __half* weight,
                                                  const float* table, const Window& win) {
    constexpr int S = 32 * H;
    __half* bsmem = smem + Lin<H>::A;
    const int lane = threadIdx.x & 31;
    const int head = threadIdx.x >> 6;
    const int q0 = ((threadIdx.x >> 5) & 1) * 32;
    const __half* tile = bsmem + head * LIN_M * 32;
    auto project = [&](int part) { project_heads<H, HalfAcc>(smem, bsmem, weight + part * S * S); };

    unsigned q[2][2][4];
    project(0);
#pragma unroll
    for (int qt = 0; qt < 2; ++qt) {
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
            load_matrix_x4(q[qt][kk], tile + swizzle32(q0 + qt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
    }
    __syncthreads();

    project(1);
    unsigned p[4][2][4];
    {
        const float* bias = table + (head * 64 + q0 + (lane >> 2)) * 64 + (lane & 3) * 2;
        float score[4][2][2][4];
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            Accumulator<HalfAcc> s[2][2];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned k[4];
                load_matrix_x4(k, tile + swizzle32(step * 16 + (lane & 7) + ((lane >> 4) << 3),
                                                   kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
                for (int qt = 0; qt < 2; ++qt) {
                    s[qt][0].mma(q[qt][kk], k[0], k[1]);
                    s[qt][1].mma(q[qt][kk], k[2], k[3]);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qt = i >> 2, hr = (i >> 1) & 1, part = i & 1;
                const float2 raw = s[qt][part].pair(hr);
                const float2 add = load_pair(bias + (qt * 16 + hr * 8) * 64 + step * 16 + part * 8);
                score[step][qt][hr][part * 2] = (raw.x * ATTN_SCALE + add.x) * LOG2E;
                score[step][qt][hr][part * 2 + 1] = (raw.y * ATTN_SCALE + add.y) * LOG2E;
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int qt = r >> 1, hr = r & 1;
            float top = -inf_f();
#pragma unroll
            for (int i = 0; i < 16; ++i) top = fmaxf(top, score[i >> 2][qt][hr][i & 3]);
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float& v = score[i >> 2][qt][hr][i & 3];
                v = fast_exp2(v - top);
                sum += v;
            }
            const float inv = 1.0f / quad_sum(sum);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float* v = score[i >> 1][qt][hr] + (i & 1) * 2;
                store_pair(reinterpret_cast<__half*>(&p[i >> 1][qt][(i & 1) * 2 + hr]), v[0] * inv, v[1] * inv);
            }
        }
    }
    __syncthreads();

    project(2);
    Accumulator<false> o[2][4];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
#pragma unroll
        for (int dp = 0; dp < 2; ++dp) {
            unsigned v[4];
            load_matrix_x4_trans(v, tile + swizzle32(step * 16 + (lane & 15), dp * 2 + (lane >> 4)));
#pragma unroll
            for (int qt = 0; qt < 2; ++qt) {
                o[qt][dp * 2].mma(p[step][qt], v[0], v[1]);
                o[qt][dp * 2 + 1].mma(p[step][qt], v[2], v[3]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = q0 + r * 8 + (lane >> 2);
        if (!win.valid(row)) continue;
        __half* dst = out + win.token(row) * S + head * 32 + (lane & 3) * 2;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float2 v = o[r >> 1][c].pair(r & 1);
            store_pair(dst + c * 8, v.x, v.y);
        }
    }
}

// First block of a group, which is spatial: x += conv (if given), N = LN(x) and out = attention.
template<int H, bool HalfAcc, typename R>
__device__ __forceinline__ void ln_attn_impl(__half* out, __half* norm, R* x, const __half* conv, const float* gamma,
                                             const float* beta, const __half* qkv_w, const float* table, int h, int w,
                                             int first) {
    __shared__ __align__(16) __half smem[Lin<H>::A + Lin<H>::B];
    const Window win(h, w, first + blockIdx.x);
    stage_norm<H>(smem, norm, gamma, beta, win, [&](int, int, size_t at, float (&v)[H]) {
#pragma unroll
        for (int k = 0; k < H; ++k) v[k] = load(x + at + k * 32);
        if (!conv) return;
        // All loads first: a store to `x` between them stalls the next load.
#pragma unroll
        for (int k = 0; k < H; ++k) v[k] += load(conv + at + k * 32);
#pragma unroll
        for (int k = 0; k < H; ++k) store(x + at + k * 32, v[k]);
    });
    project_attention<H, HalfAcc>(smem, out, qkv_w, table, win);
}

// Projects the normalized rows in asmem, adds the window's Q^T K and squared channel norms to `gram`
// and writes V. A warp computes 16 rows of one head's matrix; `stride` is the distance between heads.
template<int H, bool HalfAcc>
__device__ __forceinline__ void project_gram(__half* smem, float* gram, int stride, __half* out, const __half* weight,
                                             const Window& win) {
    constexpr int S = 32 * H;
    __half* bsmem = smem + Lin<H>::A;
    const int lane = threadIdx.x & 31;
    const int head = threadIdx.x >> 6;
    const int half = (threadIdx.x >> 5) & 1;
    const __half* tile = bsmem + head * LIN_M * 32;
    float* sums = gram + head * stride;
    auto add_norms = [&](float* to, const float (&squares)[2]) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float v = quad_sum(squares[r]);
            const int slot = half * 16 + r * 8 + (lane >> 2);
            if ((lane & 3) == 0 && slot < 30) to[slot] += v;
        }
    };

    unsigned q[4][4];
    project_heads<H, HalfAcc>(smem, bsmem, weight);
    {
        float squares[2] = {};
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            load_matrix_x4_trans(q[step], tile + swizzle32(step * 16 + (lane & 7) + ((lane >> 4) << 3),
                                                           half * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int r = 0; r < 2; ++r) squares[r] += square_sum(q[step][r]) + square_sum(q[step][r + 2]);
        }
        add_norms(sums + 900, squares);
    }
    __syncthreads();

    project_heads<H, HalfAcc>(smem, bsmem, weight + S * S);
    {
        Accumulator<false> acc[4];
        float squares[2] = {};
#pragma unroll
        for (int step = 0; step < 4; ++step) {
#pragma unroll
            for (int dp = 0; dp < 2; ++dp) {
                unsigned k[4];
                load_matrix_x4_trans(k, tile + swizzle32(step * 16 + (lane & 15), dp * 2 + (lane >> 4)));
                acc[dp * 2].mma(q[step], k[0], k[1]);
                acc[dp * 2 + 1].mma(q[step], k[2], k[3]);
                if (dp == half) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) squares[r] += square_sum(k[2 * r]) + square_sum(k[2 * r + 1]);
                }
            }
        }
        add_norms(sums + 930, squares);
        // Slots 30 and 31 of the 32x32 product are padding.
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = half * 16 + r * 8 + (lane >> 2);
            if (row >= 30) continue;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = c * 8 + (lane & 3) * 2;
                if (col >= 30) continue;
                const float2 v = acc[c].pair(r);
                float2* dst = reinterpret_cast<float2*>(sums + row * 30 + col);
                const float2 old = *dst;
                *dst = make_float2(old.x + v.x, old.y + v.y);
            }
        }
    }
    __syncthreads();

    {
        LinearTile<HalfAcc> acc;
        multiply<H, HalfAcc>(smem, bsmem, weight + 2 * S * S, acc);
        stage_output<H, false, HalfAcc>(bsmem, acc);
    }
    __syncthreads();
    write_rows<H>(out, bsmem, win, Rows(win.h, 0));
    __syncthreads();
}

// Channel attention in place: the values in asmem times each head's attention matrix, with FP32 sums.
// A warp holds 32 tokens of one head.
template<int H>
__device__ __forceinline__ void apply_channel_attention(__half* asmem, __half* bsmem, const float* attn) {
    const int lane = threadIdx.x & 31;
    const int head = threadIdx.x >> 6;
    const int row0 = ((threadIdx.x >> 5) & 1) * 32;
    for (int idx = threadIdx.x; idx < H * 1024; idx += Lin<H>::THREADS) {
        const int i = (idx >> 5) & 31;
        const int j = idx & 31;
        const float v = i < 30 && j < 30 ? attn[(idx >> 10) * 900 + i * 30 + j] : 0.0f;
        store(bsmem + (idx >> 10) * 1024 + swizzle32(i, j >> 3) + (j & 7), v);
    }
    __syncthreads();
    LinearTile<false> acc;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        unsigned a[2][4], b[2][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
            load_matrix_x4(a[m], asmem + head * LIN_M * 32 +
                                     swizzle32(row0 + m * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
        for (int g = 0; g < 2; ++g)
            load_matrix_x4(b[g], bsmem + head * 1024 +
                                     swizzle32(g * 16 + ((lane >> 4) * 8) + (lane & 7), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][c].mma(a[m], b[c >> 1][(c & 1) * 2], b[c >> 1][(c & 1) * 2 + 1]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int part = 0; part < 4; ++part) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float2 v = acc[part >> 1][c].pair(part & 1);
            store_pair(asmem + tile_offset(row0 + part * 8 + (lane >> 2), head, c * 8 + (lane & 3) * 2), v.x, v.y);
        }
    }
    __syncthreads();
}

// Projection, interaction, residual, LayerNorm, fc1 and GELU. Spatial blocks have their attention output
// in `values` and their depthwise branch in `side`, because the channel map needed it first. Channel
// blocks compute both here, from V and `attn` and from N in `side`.
template<int H, bool HalfAcc, bool Spatial, typename R>
__device__ __forceinline__ void proj_fc1_impl(R* x, const R* x_in, const __half* values, const __half* side,
                                              __half* hidden, const float* gate, const float* branch_w,
                                              const __half* proj_w, const float* proj_b, const float* gamma,
                                              const float* beta, const __half* fc1_w, const float* attn, int n, int h,
                                              int w, int first, int ring) {
    constexpr int S = 32 * H;
    __shared__ __align__(16) __half smem[Lin<H>::A + Lin<H>::B];
    __half* bsmem = smem + Lin<H>::A;
    const Window win(h, w, first + blockIdx.x);
    const int lane = threadIdx.x & 31;
    const size_t plane = size_t(n) * ring * w * S;
    float* stage = reinterpret_cast<float*>(smem);
    __half2 branch[Lin<H>::ROWS][H / 2];
    if constexpr (!Spatial) hold_branch<H>(branch, bsmem, side, branch_w, win);
    stage_copy<H>(smem, values, win);
    if constexpr (!Spatial) apply_channel_attention<H>(smem, bsmem, attn + size_t(win.batch) * H * 900);
    {
        LinearTile<HalfAcc> acc;
        multiply<H, HalfAcc>(smem, bsmem, proj_w, acc);
        stage_output<H, false, HalfAcc>(stage, acc);
        __syncthreads();
    }
    stage_norm<H>(smem, nullptr, gamma, beta, win, [&](int i, int row, size_t at, float (&v)[H]) {
        float p[H], c[H];
#pragma unroll
        for (int k = 0; k < H; ++k) {
            v[k] = load(x_in + at + k * 32);
            p[k] = stage[stage_offset<H>(stage, row, k * 32 + lane)] + proj_b[k * 32 + lane];
            if constexpr (Spatial) c[k] = load(side + at + k * 32);
            else c[k] = half_of(branch[i][k >> 1], k);
        }
        interact<H, Spatial>(v, p, c, Spatial ? gate + win.batch * S : gate);
#pragma unroll
        for (int k = 0; k < H; ++k) store(x + at + k * 32, v[k]);
    });
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
        LinearTile<HalfAcc> acc;
        multiply<H, HalfAcc>(smem, bsmem, fc1_w + part * S * S, acc);
        stage_output<H, true, HalfAcc>(bsmem, acc);
        __syncthreads();
        write_rows<H>(hidden + part * plane, bsmem, win, Rows(ring, win.y0));
        __syncthreads();
    }
}

// What follows fc2: nothing, the Gram matrix and V of a channel block, or the attention of a spatial one.
enum class Next { None, Gram, Attention };

// The FFN's depthwise layer and fc2 for one window. With a next block, x += fc2 and N = LN(x) for it;
// otherwise out = x + fc2, the input of the group convolution.
template<int H, bool HalfAcc, Next Then, typename R>
__device__ __forceinline__ void fc2_window(__half* smem, float* gram, int stride, const Window& win, R* x,
                                           __half* out, __half* norm, const __half* hidden, const float* smix_w,
                                           const __half* fc2_w, const float* gamma, const float* beta,
                                           const __half* qkv_w, const float* table, int n, int ring) {
    constexpr int S = 32 * H;
    __half* bsmem = smem + Lin<H>::A;
    const int lane = threadIdx.x & 31;
    const size_t plane = size_t(n) * ring * win.w * S;
    float* stage = reinterpret_cast<float*>(smem);
    {
        LinearTile<HalfAcc> acc;
#pragma unroll 1
        for (int part = 0; part < 2; ++part) {
            stage_depthwise<H>(smem, bsmem, hidden + part * plane, smix_w + part * 9 * S, win, Rows(ring, win.y0));
            multiply<H, HalfAcc>(smem, bsmem, fc2_w + part * S * S, acc);
        }
        stage_output<H, false, HalfAcc>(stage, acc);
        __syncthreads();
    }
    auto residual = [&](int row, size_t at, int k) {
        return load(x + at + k * 32) + stage[stage_offset<H>(stage, row, k * 32 + lane)];
    };
    if constexpr (Then == Next::None) {
        for (int row = threadIdx.x >> 5; row < LIN_M; row += Lin<H>::WARPS) {
            if (!win.valid(row)) continue;
            const size_t at = win.token(row) * S + lane;
            float v[H];
#pragma unroll
            for (int k = 0; k < H; ++k) v[k] = residual(row, at, k);
#pragma unroll
            for (int k = 0; k < H; ++k) store(out + at + k * 32, v[k]);
        }
    } else {
        stage_norm<H>(smem, norm, gamma, beta, win, [&](int, int row, size_t at, float (&v)[H]) {
#pragma unroll
            for (int k = 0; k < H; ++k) v[k] = residual(row, at, k);
#pragma unroll
            for (int k = 0; k < H; ++k) store(x + at + k * 32, v[k]);
        });
        if constexpr (Then == Next::Gram) project_gram<H, HalfAcc>(smem, gram, stride, out, qkv_w, win);
        else project_attention<H, HalfAcc>(smem, out, qkv_w, table, win);
    }
}

template<int H, bool HalfAcc, Next Then, typename R>
__device__ __forceinline__ void fc2_impl(R* x, __half* out, __half* norm, const __half* hidden, const float* smix_w,
                                         const __half* fc2_w, const float* gamma, const float* beta,
                                         const __half* qkv_w, const float* table, int n, int h, int w, int first,
                                         int ring) {
    __shared__ __align__(16) __half smem[Lin<H>::A + Lin<H>::B];
    fc2_window<H, HalfAcc, Then>(smem, nullptr, 0, Window(h, w, first + blockIdx.x), x, out, norm, hidden, smix_w,
                                 fc2_w, gamma, beta, qkv_w, table, n, ring);
}

// A block handles every `splits`-th of `count` windows and adds the sum of their Gram matrices to
// `partial`, which the first strip clears. Q and K never leave the block.
template<int H, bool HalfAcc, typename R>
__device__ __forceinline__ void fc2_gram_impl(R* x, __half* out, __half* norm, const __half* hidden, float* partial,
                                              const float* smix_w, const __half* fc2_w, const float* gamma,
                                              const float* beta, const __half* qkv_w, int n, int h, int w, int first,
                                              int ring, int count, int splits) {
    // Six heads leave no shared memory for the sums, which then go to `partial` after every window.
    constexpr bool SHARED = (Lin<H>::A + Lin<H>::B) * sizeof(__half) + H * 960 * sizeof(float) <= 49152;
    __shared__ __align__(16) __half smem[Lin<H>::A + Lin<H>::B];
    __shared__ __align__(16) float sums[SHARED ? H * 960 : 1];
    float* base = partial + (size_t(blockIdx.y) * H * splits + blockIdx.x) * 960;
    auto total = [&](int idx) -> float& { return base[idx / 960 * splits * 960 + idx % 960]; };
    for (int idx = threadIdx.x; idx < H * 960; idx += Lin<H>::THREADS) {
        if constexpr (SHARED) sums[idx] = 0.0f;
        else if (first == 0) total(idx) = 0.0f;
    }
    __syncthreads();
    auto add_windows = [&](float* gram, int stride) {
        for (int index = blockIdx.x; index < count; index += splits)
            fc2_window<H, HalfAcc, Next::Gram>(smem, gram, stride, Window(h, w, first + index), x, out, norm, hidden,
                                               smix_w, fc2_w, gamma, beta, qkv_w, nullptr, n, ring);
    };
    // A select between the pointers would hide from the compiler that the sums are in shared memory.
    if constexpr (!SHARED) {
        add_windows(base, splits * 960);
    } else {
        add_windows(sums, 960);
        __syncthreads();
        for (int idx = threadIdx.x; idx < H * 960; idx += Lin<H>::THREADS)
            total(idx) = first == 0 ? sums[idx] : total(idx) + sums[idx];
    }
}

// -----------------------------------------------------------------------------
// Upsampling: 4x4 transposed convolutions of stride 2. Each of the 2x2 output phases reads only 2x2
// input pixels, so these do 4 taps where a convolution over all phases would do 9.
// -----------------------------------------------------------------------------

constexpr int HALO = 100;

// Address of 8 halves in a [2][HALO][32] stage, for the pixel at (dy, dx) from token `row`.
__device__ __forceinline__ int halo_offset(int k, int row, int dy, int dx, int chunk) {
    return k * HALO * 32 + swizzle32(((row >> 3) + 1 + dy) * 10 + (row & 7) + 1 + dx, chunk);
}

// Starts loading the k-th run of 32 channels for the window and its one-pixel halo, zero outside the
// image. Shared memory cannot hold all channels of a wide model.
template<int H>
__device__ __forceinline__ void stage_pixels(__half* stage, const __half* input, int k, const Window& win, Rows rows) {
    for (int idx = threadIdx.x; idx < HALO * 4; idx += blockDim.x) {
        const int pixel = idx >> 2;
        const int chunk = idx & 3;
        const int y = win.y0 + pixel / 10 - 1;
        const int x = win.x0 + pixel % 10 - 1;
        const bool valid = win.valid(y, x);
        copy_async(stage + (k & 1) * HALO * 32 + swizzle32(pixel, chunk),
                   valid ? input + (rows.at(win.batch, win.w, y, x) * H + k) * 32 + chunk * 8 : input, valid);
    }
}

// out [2h][2w][S] = GELU(transposed convolution + bias), weight [4 phases][4 taps][S][S].
template<int H, bool HalfAcc>
__device__ __forceinline__ void upsample_gelu_impl(__half* out, const __half* in, const __half* weight,
                                                   const float* bias, int h, int w, int first, int ring) {
    constexpr int S = 32 * H;
    __shared__ __align__(16) __half smem[2 * HALO * 32 + Lin<H>::B];
    __half* bsmem = smem + 2 * HALO * 32;
    const Window win(h, w, first + blockIdx.x);
    const Rows rows(ring, 2 * win.y0);
    const int lane = threadIdx.x & 31;
    const int warp_m = (threadIdx.x >> 5) & 1;
    const int warp_n = threadIdx.x >> 6;
#pragma unroll 1
    for (int phase = 0; phase < 4; ++phase) {
        const int py = phase >> 1, px = phase & 1;
        {
            LinearTile<HalfAcc> acc;
            // Four taps per run of input channels.
            auto load = [&](int ks) {
                if ((ks & 3) == 0) stage_pixels<H>(smem, in, ks >> 2, win, Rows(h, 0));
                stage_columns<H>(bsmem, ks, weight + size_t(phase * 4 + (ks & 3)) * S * S + (ks >> 2) * 32);
            };
            auto input = [&](int ks, int row, int chunk) {
                return smem + halo_offset((ks >> 2) & 1, row, py - 1 + ((ks >> 1) & 1), px - 1 + (ks & 1), chunk);
            };
            multiply_steps<H, HalfAcc, 4 * H>(load, input, bsmem, acc);
#pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                const int col = warp_n * 32 + n8 * 8 + (lane & 3) * 2;
                const float2 add = load_pair(bias + col);
#pragma unroll
                for (int part = 0; part < 4; ++part) {
                    const float2 v = acc[part >> 1][n8].pair(part & 1);
                    store_pair(bsmem + stage_offset<H>(bsmem, warp_m * 32 + part * 8 + (lane >> 2), col),
                               gelu<__half>(v.x + add.x), gelu<__half>(v.y + add.y));
                }
            }
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < LIN_M * 4 * H; idx += Lin<H>::THREADS) {
            const int row = idx / (4 * H);
            const int col = (idx - row * 4 * H) * 8;
            if (!win.valid(row)) continue;
            const size_t at = rows.at(win.batch, 2 * w, 2 * (win.y0 + (row >> 3)) + py,
                                      2 * (win.x0 + (row & 7)) + px);
            *reinterpret_cast<uint4*>(out + at * S + col) =
                *reinterpret_cast<const uint4*>(bsmem + stage_offset<H>(bsmem, row, col));
        }
        __syncthreads();
    }
}

// out [2h][2w][8] = transposed convolution to RGB + bias, with FP32 sums and five zero lanes.
// weight [2 tap rows][2 output rows][3 tap columns][2 output columns x 4][S]. A warp computes 16
// pixels for one output row.
template<int H>
__device__ __forceinline__ void upsample_rgb_impl(__half* out, const __half* in, const __half* weight,
                                                  const float* bias, int h, int w, int first, int ring) {
    constexpr int S = 32 * H;
    constexpr int RUN = HALO * 32 + 12 * 256;
    __shared__ __align__(16) __half smem[2 * RUN];
    const __half* bsmem = smem + 2 * HALO * 32;
    const Window win(h, w, first + blockIdx.x);
    const Rows rows(ring, win.y0);
    const int lane = threadIdx.x & 31;
    const int py = threadIdx.x >> 7;
    const int row0 = ((threadIdx.x >> 5) & 3) * 16;
    auto load = [&](int k) {
        stage_pixels<H>(smem, in, k, win, rows);
        // [tap row][output row][tap column] tiles of [8][32].
        for (int idx = threadIdx.x; idx < 96 * 4; idx += 256) {
            const int row = idx >> 2;
            const int chunk = idx & 3;
            copy_async_always(smem + 2 * HALO * 32 + ((k & 1) * 12 + (row >> 3)) * 256 + swizzle32(row & 7, chunk),
                              weight + size_t(row) * S + k * 32 + chunk * 8);
        }
        cp_async_commit();
    };
    Accumulator<false> acc;
    load(0);
    cp_async_wait<0>();
    __syncthreads();
#pragma unroll 1
    for (int k = 0; k < H; ++k) {
        if (k < H - 1) load(k + 1);
#pragma unroll
        for (int tap = 0; tap < 6; ++tap) {
            const int ty = tap / 3, tx = tap % 3;
            unsigned b[4];
            load_matrix_x4(b, bsmem + ((k & 1) * 12 + (ty * 2 + py) * 3 + tx) * 256 + swizzle32(lane & 7, lane >> 3));
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned a[4];
                load_matrix_x4(a, smem + halo_offset(k & 1, row0 + (lane & 15), py - 1 + ty, tx - 1,
                                                     kk * 2 + (lane >> 4)));
                acc.mma(a, b[kk * 2], b[kk * 2 + 1]);
            }
        }
        if (k < H - 1) cp_async_wait<0>();
        __syncthreads();
    }
    const int c = (lane & 1) * 2;
    const int px = (lane >> 1) & 1;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int row = row0 + part * 8 + (lane >> 2);
        if (!win.valid(row)) continue;
        const size_t at = win.first * 4 + size_t(2 * (win.y0 + (row >> 3)) + py) * 2 * w +
                          2 * (win.x0 + (row & 7)) + px;
        const float2 v = acc.pair(part);
        store_pair(out + at * 8 + c, v.x + bias[c], c ? 0.0f : v.y + bias[1]);
        store_pair(out + at * 8 + 4 + c, 0.0f, 0.0f);
    }
}

// -----------------------------------------------------------------------------
// Entry points, named NAME_hHEADS_PRECISION
// -----------------------------------------------------------------------------

#define KERNEL extern "C" __global__
// The bound caps the registers so that several blocks per SM hide the fetch latency. Three fit with four
// heads, except on Turing, which has only 64 KB of shared memory per SM.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define LIN_KERNEL(H) extern "C" __global__ __launch_bounds__(H * 64, (H) == 4 ? 3 : 2)
#else
#define LIN_KERNEL(H) extern "C" __global__ __launch_bounds__(H * 64, 2)
#endif
// Its Gram sums leave shared memory for two.
#define GRAM_KERNEL(H) extern "C" __global__ __launch_bounds__(H * 64, 2)

#define RGB_KERNEL extern "C" __global__ __launch_bounds__(256, 2)

// T activations, R residual stream, IO caller's tensors.
#define FDAT_COMMON(H, P, T, R, IO)                                                                                  \
    KERNEL void pack_h##H##_##P(T* out, const IO* in, int n, int h, int w, int fh, int fw, int u, int lanes) {       \
        pack_impl(out, in, n, h, w, fh, fw, u, lanes);                                                               \
    }                                                                                                                \
    KERNEL void unpack_h##H##_##P(IO* out, const T* raw, const float* bias, int n, int height, int width, int oh,    \
                                  int ow) {                                                                          \
        unpack_impl(out, raw, bias, n, height, width, oh, ow);                                                       \
    }                                                                                                                \
    KERNEL void init_h##H##_##P(R* out, const T* a, const T* b, const float* bias, int count) {                      \
        sum_impl<H>(out, a, b, bias, count);                                                                         \
    }                                                                                                                \
    KERNEL void trunk_sum_h##H##_##P(T* out, const T* a, const R* b, const float* bias, int count) {                 \
        sum_impl<H>(out, a, b, bias, count);                                                                         \
    }                                                                                                                \
    KERNEL void body_sum_h##H##_##P(T* out, const T* a, const T* b, const float* bias, int count) {                  \
        sum_impl<H>(out, a, b, bias, count);                                                                         \
    }                                                                                                                \
    KERNEL void branch_h##H##_##P(T* out, const T* in, const float* weight, float* sums, int n, int h, int w) {      \
        depthwise_impl<H, true>(out, in, weight, sums, n, h, w);                                                     \
    }                                                                                                                \
    KERNEL void channel_map_h##H##_##P(float* cmap, const float* sums, const float* w1, const float* w2, int area,   \
                                       int hidden_dim) {                                                             \
        channel_map_impl<H, T>(cmap, sums, w1, w2, area, hidden_dim);                                                \
    }                                                                                                                \
    KERNEL void channel_softmax_h##H##_##P(float* attn, const float* partial, const float* temperature,              \
                                           int splits) {                                                             \
        channel_softmax_impl<H>(attn, partial, temperature, splits);                                                 \
    }

#define FDAT_F32(H)                                                                                                  \
    FDAT_COMMON(H, f32, float, float, float)                                                                         \
    KERNEL void shuffle_gelu_h##H##_f32(float* out, const float* raw, const float* bias, int n, int h, int w,        \
                                  int raw_lanes, int lanes) {                                                        \
        shuffle_impl<true>(out, raw, bias, n, h, w, raw_lanes, lanes);                                               \
    }                                                                                                                \
    KERNEL void shuffle_h##H##_f32(float* out, const float* raw, const float* bias, int n, int h, int w,             \
                                  int raw_lanes, int lanes) {                                                        \
        shuffle_impl<false>(out, raw, bias, n, h, w, raw_lanes, lanes);                                              \
    }                                                                                                                \
    KERNEL void smix_h##H##_f32(float* out, const float* in, const float* weight, float* sums, int n, int h, int w) {\
        depthwise_impl<H, false>(out, in, weight, sums, n, h, w);                                                    \
    }                                                                                                                \
    KERNEL void norm_h##H##_f32(float* out, float* x, const float* conv, const float* gamma, const float* beta,      \
                                int tokens) {                                                                        \
        norm_f32_impl<H>(out, x, conv, gamma, beta, tokens);                                                         \
    }                                                                                                                \
    KERNEL void residual_spatial_h##H##_f32(float* x, const float* x_in, const float* proj, const float* proj_b,     \
                                            const float* cv, const float* gate, float* out, const float* gamma,      \
                                            const float* beta, int tokens, int area) {                               \
        residual_f32_impl<H, true>(x, x_in, proj, proj_b, cv, gate, out, gamma, beta, tokens, area);                 \
    }                                                                                                                \
    KERNEL void residual_channel_h##H##_f32(float* x, const float* x_in, const float* proj, const float* proj_b,     \
                                            const float* cv, const float* gate, float* out, const float* gamma,      \
                                            const float* beta, int tokens, int area) {                               \
        residual_f32_impl<H, false>(x, x_in, proj, proj_b, cv, gate, out, gamma, beta, tokens, area);                \
    }                                                                                                                \
    KERNEL void gram_h##H##_f32(float* partial, const float* qkv, int n, int area, int splits) {                     \
        gram_f32_impl<H>(partial, qkv, n, area, splits);                                                             \
    }                                                                                                                \
    KERNEL void channel_apply_h##H##_f32(float* qkv, const float* attn, int n, int area) {                           \
        channel_apply_impl<H>(qkv, attn, n, area);                                                                   \
    }                                                                                                                \
    KERNEL void spatial_h##H##_f32(float* qkv, const float* table, int n, int h, int w) {                            \
        spatial_f32_impl<H>(qkv, table, n, h, w);                                                                    \
    }

#define FDAT_HALF(H, P, R, IO, HALF_ACC)                                                                             \
    FDAT_COMMON(H, P, __half, R, IO)                                                                                 \
    LIN_KERNEL(H) void upsample_gelu_h##H##_##P(__half* out, const __half* in, const __half* weight, const           \
            float* bias, int n, int h, int w, int first, int ring) {                                                 \
        upsample_gelu_impl<H, HALF_ACC>(out, in, weight, bias, h, w, first, ring);                                   \
    }                                                                                                                \
    RGB_KERNEL void upsample_rgb_h##H##_##P(__half* out, const __half* in, const __half* weight, const float*        \
            bias, int n, int h, int w, int first, int ring) {                                                        \
        upsample_rgb_impl<H>(out, in, weight, bias, h, w, first, ring);                                              \
    }                                                                                                                \
    LIN_KERNEL(H) void ln_attn_h##H##_##P(__half* out, __half* norm, R* x, const __half* conv, const float*          \
            gamma, const float* beta, const __half* qkv_w, const float* table, int n, int h, int w, int first,       \
            int ring) {                                                                                              \
        ln_attn_impl<H, HALF_ACC>(out, norm, x, conv, gamma, beta, qkv_w, table, h, w, first);                       \
    }                                                                                                                \
    LIN_KERNEL(H) void proj_fc1_spatial_h##H##_##P(R* x, const R* x_in, const __half* values, const __half*          \
            side, __half* hidden, const float* gate, const float* branch_w, const __half* proj_w, const float*       \
            proj_b, const float* gamma, const float* beta, const __half* fc1_w, int n, int h, int w, int first,      \
            int ring) {                                                                                              \
        proj_fc1_impl<H, HALF_ACC, true>(x, x_in, values, side, hidden, gate, branch_w, proj_w, proj_b, gamma,       \
                beta, fc1_w, nullptr, n, h, w, first, ring);                                                         \
    }                                                                                                                \
    LIN_KERNEL(H) void proj_fc1_channel_h##H##_##P(R* x, const R* x_in, const __half* values, const __half*          \
            side, __half* hidden, const float* gate, const float* branch_w, const __half* proj_w, const float*       \
            proj_b, const float* gamma, const float* beta, const __half* fc1_w, const float* attn, int n, int h,     \
            int w, int first, int ring) {                                                                            \
        proj_fc1_impl<H, HALF_ACC, false>(x, x_in, values, side, hidden, gate, branch_w, proj_w, proj_b, gamma,      \
                beta, fc1_w, attn, n, h, w, first, ring);                                                            \
    }                                                                                                                \
    LIN_KERNEL(H) void fc2_h##H##_##P(R* x, __half* out, __half* norm, const __half* hidden, const float*            \
            smix_w, const __half* fc2_w, int n, int h, int w, int first, int ring) {                                 \
        fc2_impl<H, HALF_ACC, Next::None>(x, out, norm, hidden, smix_w, fc2_w, nullptr, nullptr, nullptr,            \
                nullptr, n, h, w, first, ring);                                                                      \
    }                                                                                                                \
    GRAM_KERNEL(H) void fc2_gram_h##H##_##P(R* x, __half* out, __half* norm, const __half* hidden, float*            \
            partial, const float* smix_w, const __half* fc2_w, const float* gamma, const float* beta, const          \
            __half* qkv_w, int n, int h, int w, int first, int ring, int count, int splits) {                        \
        fc2_gram_impl<H, HALF_ACC>(x, out, norm, hidden, partial, smix_w, fc2_w, gamma, beta, qkv_w, n, h, w,        \
                first, ring, count, splits);                                                                         \
    }                                                                                                                \
    LIN_KERNEL(H) void fc2_attn_h##H##_##P(R* x, __half* out, __half* norm, const __half* hidden, const float*       \
            smix_w, const __half* fc2_w, const float* gamma, const float* beta, const __half* qkv_w, const           \
            float* table, int n, int h, int w, int first, int ring) {                                                \
        fc2_impl<H, HALF_ACC, Next::Attention>(x, out, norm, hidden, smix_w, fc2_w, gamma, beta, qkv_w, table,       \
                n, h, w, first, ring);                                                                               \
    }

#define FDAT(H)                                                                                                      \
    FDAT_F32(H)                                                                                                      \
    FDAT_HALF(H, mixed, float, float, false)                                                                         \
    FDAT_HALF(H, fp16, __half, __half, true)

// FDAT-M has 4 heads, FDAT-XL 6: `SUPPORTED_HEADS` in the session.
FDAT(4)
FDAT(6)
