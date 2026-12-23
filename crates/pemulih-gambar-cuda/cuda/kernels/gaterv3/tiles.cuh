// Spatial kernels that share loads between neighboring pixels. They take any image size.

// Accumulator arithmetic: FP16 for the full-FP16 mode, FP32 for mixed.
template<bool Full> struct Pair;

template<> struct Pair<true> {
    using type = half2;
    __device__ __forceinline__ static type read(half2 v) { return v; }
    __device__ __forceinline__ static half2 product(type a, type b) { return __hmul2(a, b); }
    __device__ __forceinline__ static half2 gate(half2 g, type v) { return __hmul2(mish16_pair(g), v); }
    // Depthwise: each value has its own weight.
    __device__ __forceinline__ static void add(type& sum, half2 x, half2 w) { sum = __hfma2(x, w, sum); }
    // Both outputs read both inputs: w0 weighs x.lo, w1 weighs x.hi.
    __device__ __forceinline__ static void add(type& sum, half2 x, half2 w0, half2 w1) {
        sum = __hfma2(__high2half2(x), w1, __hfma2(__low2half2(x), w0, sum));
    }
};

template<> struct Pair<false> {
    using type = float2;
    __device__ __forceinline__ static type read(half2 v) { return __half22float2(v); }
    __device__ __forceinline__ static half2 product(type a, type b) { return __floats2half2_rn(a.x * b.x, a.y * b.y); }
    __device__ __forceinline__ static half2 gate(half2 g, type v) {
        const float2 f = __half22float2(g);
        return __floats2half2_rn(mish(f.x) * v.x, mish(f.y) * v.y);
    }
    __device__ __forceinline__ static void add(type& sum, half2 x, half2 w) {
        const float2 a = __half22float2(x), b = __half22float2(w);
        sum.x = fmaf(a.x, b.x, sum.x);
        sum.y = fmaf(a.y, b.y, sum.y);
    }
    __device__ __forceinline__ static void add(type& sum, half2 x, half2 w0, half2 w1) {
        const float2 a = __half22float2(x), b0 = __half22float2(w0), b1 = __half22float2(w1);
        sum.x = fmaf(a.y, b1.x, fmaf(a.x, b0.x, sum.x));
        sum.y = fmaf(a.y, b1.y, fmaf(a.x, b0.y, sum.y));
    }
};

// Product of two grouped 3x3 convolutions, [2C] -> [C]. A thread computes one channel pair for a column of four
// pixels, so they share weights and inputs. Each block also writes the FP32 channel sums of its output for the
// average pool: 256 / (C / 2) columns by four rows, blockIdx = (tile x, tile y, image).
template<bool Full, int C>
__device__ void local_gate_tile(half2* out, float2* partial, const half2* in, const half2* weight, const half2* bias,
                                int h, int w) {
    constexpr int pairs = C / 2, columns = 256 / pairs, rows = 4;
    using P = Pair<Full>;
    __shared__ float2 sums[256];
    const int g = threadIdx.x % pairs, column = threadIdx.x / pairs;
    const int x = blockIdx.x * columns + column, y0 = blockIdx.y * rows;
    float2 total = make_float2(0.f, 0.f);
    if (x < w) {
        half2 weight_a[2][9], weight_b[2][9];
#pragma unroll
        for (int t = 0; t < 9; ++t) {
            const half2* at = weight + t * 2 * C + g;
            weight_a[0][t] = at[0];
            weight_b[0][t] = at[pairs];
            weight_a[1][t] = at[C];
            weight_b[1][t] = at[C + pairs];
        }
        typename P::type a[rows], b[rows];
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            a[r] = P::read(bias[g]);
            b[r] = P::read(bias[g + pairs]);
        }
        const half2* image = in + size_t(blockIdx.z) * h * w * C;
#pragma unroll
        for (int i = 0; i < rows + 2; ++i) {
            const int y = y0 + i - 1;
            if (y < 0 || y >= h) continue;
            half2 left[3], right[3];
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int xx = x + kx - 1;
                const bool inside = xx >= 0 && xx < w;
                const half2* at = image + (y * w + (inside ? xx : x)) * C + g;
                left[kx] = inside ? at[0] : splat16(0.f);
                right[kx] = inside ? at[pairs] : splat16(0.f);
            }
#pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
                const int r = i - ky;
                if (r < 0 || r >= rows) continue;
#pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    const int t = ky * 3 + kx;
                    P::add(a[r], left[kx], weight_a[0][t], weight_a[1][t]);
                    P::add(b[r], right[kx], weight_b[0][t], weight_b[1][t]);
                }
            }
        }
        half2* image_out = out + size_t(blockIdx.z) * h * w * pairs;
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            if (y0 + r >= h) continue;
            const half2 value = P::product(a[r], b[r]);
            image_out[((y0 + r) * w + x) * pairs + g] = value;
            const float2 rounded = __half22float2(value);
            total.x += rounded.x;
            total.y += rounded.y;
        }
    }
    sums[threadIdx.x] = total;
    __syncthreads();
    if (threadIdx.x < pairs) {
#pragma unroll
        for (int c = 1; c < columns; ++c) {
            total.x += sums[c * pairs + g].x;
            total.y += sums[c * pairs + g].y;
        }
        const size_t tile = (size_t(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
        partial[tile * pairs + g] = total;
    }
}

template<int U> struct WordOf { using type = uint4; };
template<> struct WordOf<4> { using type = uint2; };

// U channels of one pixel, moved in one load.
template<int U> struct Unit {
    using Word = typename WordOf<U>::type;
    half2 v[U / 2];
    __device__ __forceinline__ void load(const half2* p) {
        *reinterpret_cast<Word*>(v) = *reinterpret_cast<const Word*>(p);
    }
    __device__ __forceinline__ void store(half2* p) const {
        *reinterpret_cast<Word*>(p) = *reinterpret_cast<const Word*>(v);
    }
    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int k = 0; k < U / 2; ++k) v[k] = splat16(0.f);
    }
};

// Mish(gate) * [plain | 3x3 | 1x11 | 11x1], [3C] -> [1.5C], for C = 32 and 64, where each branch is one Unit wide.
// A 16x8 tile stages the branch inputs in shared memory, computes them in runs of four pixels, then writes whole
// pixels in one pass: splitting a pixel between passes costs more memory traffic than the convolutions.
// blockIdx = (tile x, tile y, image).
template<bool Full, int C>
__device__ void inception_tile(half2* out, const half2* in, const half2* weight, const half2* bias, int h, int w,
                               bool inplace) {
    constexpr int U = C / 8, lanes = U / 2, hidden = 3 * C / 4, stride = 2 * hidden, plain = hidden - 3 * lanes;
    constexpr int tile_w = 16, tile_h = 8, tile = tile_w * tile_h, run = 4, threads = 256;
    constexpr int square_w = tile_w + 2, square = square_w * (tile_h + 2), row = (tile_w + 10) * tile_h;
    constexpr int stage = square + row + tile_w * (tile_h + 10);
    constexpr int vectors = hidden / 4, steps = tile * vectors / threads;
    using P = Pair<Full>;
    __shared__ Unit<U> s_in[stage];
    __shared__ typename P::type s_value[tile][3 * lanes];
    const int tid = threadIdx.x, out_stride = inplace ? stride : hidden;
    const int x0 = blockIdx.x * tile_w, y0 = blockIdx.y * tile_h;
    const half2* image = in + size_t(blockIdx.z) * h * w * stride;
    half2* image_out = out + size_t(blockIdx.z) * h * w * out_stride;
#pragma unroll
    for (int i = tid; i < stage; i += threads) {
        int kind, x, y;
        if (i < square) {
            kind = 0;
            x = i % square_w - 1;
            y = i / square_w - 1;
        } else if (i < square + row) {
            // Transposed, so that both 11-tap branches step by whole lines.
            kind = 1;
            x = (i - square) / tile_h - 5;
            y = (i - square) % tile_h;
        } else {
            kind = 2;
            x = (i - square - row) % tile_w;
            y = (i - square - row) / tile_w - 5;
        }
        x += x0;
        y += y0;
        Unit<U> v;
        v.clear();
        if (unsigned(x) < unsigned(w) && unsigned(y) < unsigned(h))
            v.load(image + (y * w + x) * stride + hidden + plain + kind * lanes);
        s_in[i] = v;
    }
    // Issued before the convolutions, which hide their latency.
    Unit<8> gates[steps], convs[steps];
#pragma unroll
    for (int k = 0; k < steps; ++k) {
        const int i = tid + k * threads, p = i / vectors, x = x0 + p % tile_w, y = y0 + p / tile_w;
        gates[k].clear();
        convs[k].clear();
        if (x < w && y < h) {
            const half2* here = image + (y * w + x) * stride + i % vectors * 4;
            gates[k].load(here);
            convs[k].load(here + hidden);
        }
    }
    __syncthreads();
    constexpr int band_threads = tile / run;
    if (tid < 3 * band_threads) {
        // The run goes along x for the 1x11 branch and along y for the others.
        const int kind = tid / band_threads, at = tid % band_threads, width = kind == 1 ? tile_h : tile_w;
        const int across = at % width, first = at / width * run;
        typename P::type value[run][lanes];
#pragma unroll
        for (int r = 0; r < run; ++r)
#pragma unroll
            for (int k = 0; k < lanes; ++k) value[r][k] = P::read(bias[kind * lanes + k]);
        if (kind == 0) {
            Unit<U> tap[9];
#pragma unroll
            for (int t = 0; t < 9; ++t) tap[t].load(weight + t * lanes);
#pragma unroll
            for (int s = 0; s < run + 2; ++s)
#pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    const Unit<U> sample = s_in[(first + s) * square_w + across + kx];
#pragma unroll
                    for (int ky = 0; ky < 3; ++ky) {
                        if (s - ky < 0 || s - ky >= run) continue;
#pragma unroll
                        for (int k = 0; k < lanes; ++k) P::add(value[s - ky][k], sample.v[k], tap[ky * 3 + kx].v[k]);
                    }
                }
        } else {
            Unit<U> tap[11];
#pragma unroll
            for (int t = 0; t < 11; ++t) tap[t].load(weight + ((kind == 1 ? 9 : 20) + t) * lanes);
            const Unit<U>* line = s_in + square + (kind == 1 ? 0 : row) + first * width + across;
#pragma unroll
            for (int s = 0; s < run + 10; ++s) {
                const Unit<U> sample = line[s * width];
#pragma unroll
                for (int t = 0; t < 11; ++t) {
                    if (s - t < 0 || s - t >= run) continue;
#pragma unroll
                    for (int k = 0; k < lanes; ++k) P::add(value[s - t][k], sample.v[k], tap[t].v[k]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < run; ++r) {
            const int p = kind == 1 ? across * tile_w + first + r : (first + r) * tile_w + across;
#pragma unroll
            for (int k = 0; k < lanes; ++k) s_value[p][kind * lanes + k] = value[r][k];
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < steps; ++k) {
        const int i = tid + k * threads, c = i % vectors * 4, p = i / vectors, x = x0 + p % tile_w, y = y0 + p / tile_w;
        if (x >= w || y >= h) continue;
        Unit<8> result;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            result.v[j] = P::gate(gates[k].v[j],
                                  c + j < plain ? P::read(convs[k].v[j]) : s_value[p][c + j - plain]);
        result.store(image_out + (y * w + x) * out_stride + c);
    }
}

#define LOCAL_GATE_TILE(NAME, C, FULL) \
extern "C" __global__ void NAME##C(half2* y, float2* p, const half2* x, const half2* k, const half2* b, int h, int w) { \
    local_gate_tile<FULL, C>(y, p, x, k, b, h, w); \
}
LOCAL_GATE_TILE(local_gate_tile, 32, false)
LOCAL_GATE_TILE(local_gate_tile, 64, false)
LOCAL_GATE_TILE(local_gate_tile, 128, false)
LOCAL_GATE_TILE(local_gate_tile, 256, false)
LOCAL_GATE_TILE(local_gate_tile16_, 32, true)
LOCAL_GATE_TILE(local_gate_tile16_, 64, true)
LOCAL_GATE_TILE(local_gate_tile16_, 128, true)
LOCAL_GATE_TILE(local_gate_tile16_, 256, true)

#define INCEPTION_TILE(NAME, C, FULL) \
extern "C" __global__ void NAME##C(half2* y, const half2* x, const half2* k, const half2* b, int inplace, int h, int w) { \
    inception_tile<FULL, C>(y, x, k, b, h, w, inplace != 0); \
}
INCEPTION_TILE(inception_tile, 32, false)
INCEPTION_TILE(inception_tile, 64, false)
INCEPTION_TILE(inception_tile16_, 32, true)
INCEPTION_TILE(inception_tile16_, 64, true)
