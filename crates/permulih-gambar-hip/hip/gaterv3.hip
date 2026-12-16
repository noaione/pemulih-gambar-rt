#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocwmma/rocwmma.hpp>
#include <array>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>

// The shared GateRV3 attention uses CUDA's WMMA spelling. HIP implements the
// same wave32 matrix tiles through rocWMMA on RDNA.
namespace wmma = rocwmma;
__device__ half2 __hmax2(half2 a, half2 b) { return __halves2half2(__hmax(a.x, b.x), __hmax(a.y, b.y)); }
#define __shfl_xor_sync(mask, value, delta) __shfl_xor(value, delta, 32)
#include "../../pemulih-gambar-cuda/cuda/kernels/gaterv3/kernels.cu"
#undef __shfl_xor_sync

namespace {

constexpr int threads = 256;
constexpr int wave = 32;

int groups(int count, int size = threads) { return (count + size - 1) / size; }

using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));

__device__ Half8 load8(const half *ptr) {
    return __builtin_bit_cast(Half8, *reinterpret_cast<const uint4 *>(ptr));
}

__device__ void store8(half *ptr, Float8 values) {
    *reinterpret_cast<uint4 *>(ptr) = __builtin_bit_cast(uint4, __builtin_convertvector(values, Half8));
}

// A contains filters transposed relative to NHWC. RDNA4's accumulator
// then leaves eight adjacent output channels in each lane for a vector store.
enum class Epilogue { None, Silu, Span };

template <int Filter, int OutTiles, int StaticCin = 0, Epilogue Post = Epilogue::None>
__global__ void convolute_rdna(half *output, const half *input, const half *weight, const half *bias, int h,
                               int w, int stride, int channels, int cout, int batch, const half *skip) {
    constexpr int taps = Filter * Filter;
    const int lane = threadIdx.x % wave;
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / wave;
    const int p = lane % 16;
    const int k_half = lane / 16 * 8;
    const int k_stride = StaticCin ? StaticCin : channels;
    int pixel;
    int x = 0;
    int row = 0;
    int tile_x = 0;
    if constexpr (Filter == 1) {
        pixel = tile * 16 + p;
        if (tile * 16 >= batch * h * w)
            return;
    } else {
        const int tiles_per_row = (w + 15) / 16;
        tile_x = tile % tiles_per_row * 16;
        row = tile / tiles_per_row;
        if (row >= batch * h)
            return;
        x = tile_x + p;
        pixel = row * w + x;
    }

    const int cout_base = blockIdx.y * (OutTiles * 16);
    Float8 accum[OutTiles]{};
#pragma unroll
    for (int dy = 0; dy < Filter; ++dy) {
        if constexpr (Filter == 3) {
            const int y = row % h + dy - 1;
            if (y < 0 || y >= h)
                continue;
        }
#pragma unroll
        for (int dx = 0; dx < Filter; ++dx) {
            const int tap = dy * Filter + dx;
            const int source = Filter == 1 ? pixel : pixel + (dy - 1) * w + dx - 1;
            const bool valid = Filter == 1 ? pixel < batch * h * w : x + dx - 1 >= 0 && x + dx - 1 < w;
#pragma unroll
            for (int k0 = 0; k0 < k_stride; k0 += 16) {
                const int k = k0 + k_half;
                const bool active = k < k_stride;
                const Half8 b = valid && active ? load8(input + source * stride + k) : Half8{};
#pragma unroll
                for (int oi = 0; oi < OutTiles; ++oi) {
                    const int oc = cout_base + oi * 16 + p;
                    const Half8 a =
                        active && oc < cout ? load8(weight + (oc * taps + tap) * k_stride + k) : Half8{};
                    accum[oi] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, accum[oi]);
                }
            }
        }
    }
    if (Filter == 1 ? pixel >= batch * h * w : x >= w)
        return;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = cout_base + oi * 16 + k_half;
        if (oc >= cout)
            continue;
        if (bias)
            accum[oi] += __builtin_convertvector(load8(bias + oc), Float8);
        if constexpr (Post == Epilogue::Silu) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float value = accum[oi][j];
                accum[oi][j] = value * sigmoid(value);
            }
        } else if constexpr (Post == Epilogue::Span) {
            const Float8 residual = __builtin_convertvector(load8(skip + pixel * cout + oc), Float8);
            const Half8 rounded = __builtin_convertvector(accum[oi], Half8);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float value = rounded[j];
                accum[oi][j] = (value + residual[j]) * (sigmoid(value) - 0.5f);
            }
        }
        store8(output + pixel * cout + oc, accum[oi]);
    }
}

template <int C, int W>
__global__ void inception_bands(half2 *out, const half2 *in, const half2 *weight, const half2 *bias,
                                int pixels) {
    constexpr int hidden = C * 3 / 4, stride = C * 3 / 2, band = C / 16;
    constexpr int identity = hidden - 3 * band;
    const int identity_blocks = (pixels * identity + threads - 1) / threads;
    const int band_blocks = (pixels * band + threads - 1) / threads;
    const int group = blockIdx.x;
    if (group < identity_blocks) {
        const int i = group * threads + threadIdx.x;
        if (i >= pixels * identity)
            return;
        const int pixel = i / identity, c = i % identity;
        const auto g = __half22float2(in[pixel * stride + c]);
        const auto v = __half22float2(in[pixel * stride + hidden + c]);
        out[pixel * hidden + c] = __floats2half2_rn(mish(g.x) * v.x, mish(g.y) * v.y);
        return;
    }

    const int branch = (group - identity_blocks) / band_blocks;
    const int i = (group - identity_blocks) % band_blocks * threads + threadIdx.x;
    if (i >= pixels * band)
        return;
    const int pixel = i / band, bc = i % band;
    const int c = identity + branch * band + bc;
    const int x = pixel % W, y = pixel / W % W;
    float2 value = __half22float2(bias[branch * band + bc]);
    const auto dot = [&](int offset, int tap) {
        const auto a = __half22float2(in[(pixel + offset) * stride + hidden + c]);
        const auto b = __half22float2(weight[tap * band + bc]);
        value.x = fmaf(a.x, b.x, value.x);
        value.y = fmaf(a.y, b.y, value.y);
    };
    if (branch == 0) {
#pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (x + dx >= 0 && x + dx < W && y + dy >= 0 && y + dy < W)
                    dot(dy * W + dx, (dy + 1) * 3 + dx + 1);
            }
        }
    } else if (branch == 1) {
#pragma unroll
        for (int j = -5; j <= 5; ++j) {
            if (x + j >= 0 && x + j < W)
                dot(j, 14 + j);
        }
    } else {
#pragma unroll
        for (int j = -5; j <= 5; ++j) {
            if (y + j >= 0 && y + j < W)
                dot(j * W, 25 + j);
        }
    }
    const auto g = __half22float2(in[pixel * stride + c]);
    out[pixel * hidden + c] = __floats2half2_rn(mish(g.x) * value.x, mish(g.y) * value.y);
}

struct Tensor {
    int h, w, channels, offset;
    int pixels() const { return h * w; }
    bool overlaps(Tensor other) const {
        return size_t(offset) < size_t(other.offset) + size_t(other.pixels()) * other.channels * 2 &&
               size_t(other.offset) < size_t(offset) + size_t(pixels()) * channels * 2;
    }
};

enum Kind : int {
    Pack,
    Conv,
    Rms,
    Local,
    MeanProject,
    LocalSkip,
    Inception,
    GlobalSkip,
    Shuffle,
    Concat,
    Silu,
    Span,
    Depthwise,
    Attention,
    Gate,
    Add,
    Rgb,
    ShuffleConcat
};

struct Op {
    Kind kind;
    int out, input[4], weight[3], kernel, channel_offset;
};

struct Plan {
    int device, batch, h, w;
    size_t bytes;
    hipStream_t stream{};
    hipGraphExec_t exec{};
    void *host_in{}, *host_out{}, *arena{}, *scratch{};
    float *device_in{}, *device_out{}, *pad_in{}, *pad_out{};

    ~Plan() {
        (void)hipSetDevice(device);
        if (stream)
            (void)hipStreamSynchronize(stream);
        if (exec)
            (void)hipGraphExecDestroy(exec);
        if (stream)
            (void)hipStreamDestroy(stream);
        for (void *ptr : {arena, scratch, static_cast<void *>(device_in), static_cast<void *>(device_out),
                          static_cast<void *>(pad_in), static_cast<void *>(pad_out)}) {
            if (ptr)
                (void)hipFree(ptr);
        }
        if (host_in)
            (void)hipHostFree(host_in);
        if (host_out)
            (void)hipHostFree(host_out);
    }

    hipError_t allocate(size_t arena_bytes, size_t scratch_bytes, int ph, int pw);
    hipError_t forward(const void *weights, const Tensor *tensors, const Op *ops, size_t count);
};

#define HIP_TRY(expr)                                                                                        \
    do {                                                                                                     \
        const hipError_t status = (expr);                                                                    \
        if (status != hipSuccess)                                                                            \
            return status;                                                                                   \
    } while (0)

hipError_t Plan::allocate(size_t arena_bytes, size_t scratch_bytes, int ph, int pw) {
    bytes = size_t(batch) * 3 * h * w * sizeof(float);
    HIP_TRY(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    HIP_TRY(hipHostMalloc(&host_in, bytes));
    HIP_TRY(hipHostMalloc(&host_out, bytes));
    HIP_TRY(hipMalloc(&device_in, bytes));
    HIP_TRY(hipMalloc(&device_out, bytes));
    HIP_TRY(hipMalloc(&arena, arena_bytes));
    if (scratch_bytes)
        HIP_TRY(hipMalloc(&scratch, scratch_bytes));
    if (h != ph || w != pw) {
        size_t padded = size_t(batch) * 3 * ph * pw * sizeof(float);
        HIP_TRY(hipMalloc(&pad_in, padded));
        HIP_TRY(hipMalloc(&pad_out, padded));
    }
    return hipSuccess;
}

hipError_t Plan::forward(const void *weights, const Tensor *tensors, const Op *ops, size_t count) {
    const int ph = tensors[0].h, pw = tensors[0].w, padded_rgb = batch * 3 * ph * pw;
    const float *rgb_in = pad_in ? pad_in : device_in;
    float *rgb_out = pad_out ? pad_out : device_out;
    const auto act = [&](int id) -> half * {
        return id > 0 && tensors[id].offset >= 0
                   ? reinterpret_cast<half *>(static_cast<char *>(arena) + size_t(tensors[id].offset) * batch)
                   : nullptr;
    };
    const auto wt = [&](int offset) -> const half * {
        return offset >= 0 ? reinterpret_cast<const half *>(static_cast<const char *>(weights) + offset)
                           : nullptr;
    };
    const auto channels = [&](int id) { return id >= 0 ? tensors[id].channels : 0; };
    const auto pair = [](auto *ptr) {
        using T = std::remove_pointer_t<decltype(ptr)>;
        using P = std::conditional_t<std::is_const_v<T>, const half2, half2>;
        return reinterpret_cast<P *>(ptr);
    };

    // Capture kernels only. Copies can be submitted beside the same graph for
    // each run, and all setup work stays outside measured inference.
#define LAUNCH(kernel, grid, ...) kernel<<<grid, threads, 0, stream>>>(__VA_ARGS__)
    if (pad_in)
        LAUNCH(pad_rgb, groups(padded_rgb), pad_in, device_in, h, w, ph, pw, padded_rgb);
    // The GateRV3 package parser caps the schedule at 2,000 operations.
    std::array<unsigned, 2001> uses{};
    for (size_t i = 0; i < count; ++i) {
        for (int input : ops[i].input)
            if (input >= 0)
                ++uses[input];
    }
    for (size_t i = 0; i < count; ++i) {
        const auto &op = ops[i];
        const auto &o = tensors[op.out];
        const auto &in = tensors[op.input[0]];
        const int pixels = o.pixels(), sites = pixels * batch;
        const int total = sites * o.channels, pairs = total / 2;
        const int channels2 = o.channels / 2;
        const auto *a = act(op.input[0]), *b = act(op.input[1]), *c = act(op.input[2]), *d = act(op.input[3]);
        auto *y = act(op.out);
        const auto *w0 = wt(op.weight[0]), *w1 = wt(op.weight[1]);
        const int norm_grid = groups(sites, o.channels == 32 ? 16 : 8);
        switch (op.kind) {
        case Pack:
            LAUNCH(pack, groups(total), y, rgb_in, pixels, total);
            break;
        case Conv: {
            const int stride = in.channels, cin = stride - op.channel_offset;
            constexpr int conv_threads = 128;
            const bool spatial = op.kernel == 3;
            const int tiles = spatial ? groups(o.w, 16) * batch * o.h : groups(sites, 16);
            const int bx = groups(tiles, conv_threads / wave);
            const dim3 grid(bx, groups(o.channels, 32));
            if (spatial && cin == 32 && o.channels == 32) {
                const auto &next = ops[i + 1];
                const auto &target = tensors[next.out];
                const bool fuse = uses[op.out] == 1 && next.input[0] == op.out && !in.overlaps(target);
                if (fuse && next.kind == Silu) {
                    convolute_rdna<3, 2, 32, Epilogue::Silu><<<grid, conv_threads, 0, stream>>>(
                        act(next.out), a, w0, w1, o.h, o.w, stride, cin, o.channels, batch, nullptr);
                    ++i;
                } else if (fuse && next.kind == Span && !tensors[next.input[1]].overlaps(target)) {
                    convolute_rdna<3, 2, 32, Epilogue::Span>
                        <<<grid, conv_threads, 0, stream>>>(act(next.out), a, w0, w1, o.h, o.w, stride, cin,
                                                            o.channels, batch, act(next.input[1]));
                    ++i;
                } else {
                    convolute_rdna<3, 2, 32><<<grid, conv_threads, 0, stream>>>(
                        y, a, w0, w1, o.h, o.w, stride, cin, o.channels, batch, nullptr);
                }
            } else if (spatial && o.channels % 32 == 0) {
                convolute_rdna<3, 2><<<grid, conv_threads, 0, stream>>>(y, a, w0, w1, o.h, o.w, stride, cin,
                                                                        o.channels, batch, nullptr);
            } else if (spatial) {
                convolute_rdna<3, 1><<<dim3(bx, groups(o.channels, 16)), conv_threads, 0, stream>>>(
                    y, a, w0, w1, o.h, o.w, stride, cin, o.channels, batch, nullptr);
            } else if (o.channels % 32 == 0) {
                convolute_rdna<1, 2><<<grid, conv_threads, 0, stream>>>(
                    y, a + op.channel_offset, w0, w1, o.h, o.w, stride, cin, o.channels, batch, nullptr);
            } else {
                convolute_rdna<1, 1><<<dim3(bx, groups(o.channels, 16)), conv_threads, 0, stream>>>(
                    y, a + op.channel_offset, w0, w1, o.h, o.w, stride, cin, o.channels, batch, nullptr);
            }
            break;
        }
        case Rms:
#define RMS(C)                                                                                               \
    case C:                                                                                                  \
        LAUNCH(rms##C, norm_grid, pair(y), pair(a), pair(w0), pair(w1), sites);                              \
        break
            switch (o.channels) {
                RMS(32);
                RMS(64);
                RMS(128);
                RMS(256);
                RMS(512);
            }
#undef RMS
            break;
        case Local:
            if (o.channels == 32 && i + 1 < count && ops[i + 1].kind == MeanProject &&
                ops[i + 1].input[0] == op.out) {
                const int chunks = groups(pixels, 64);
                auto *partial = static_cast<float2 *>(scratch);
                if (o.h == 128 && o.w == 128) {
                    LAUNCH(gate_pool32, batch * chunks, pair(y), partial, pair(a), pair(w0), pair(w1));
                } else {
                    LAUNCH(gate_pool32_dynamic, batch * chunks, pair(y), partial, pair(a), pair(w0), pair(w1),
                           o.h, o.w, chunks);
                }
                const auto &next = ops[++i];
                LAUNCH(mean_project, batch, act(next.out), static_cast<float *>(scratch), wt(next.weight[0]),
                       wt(next.weight[1]), pixels, o.channels, chunks);
                break;
            }
#define LOCAL(C, W)                                                                                          \
    case C:                                                                                                  \
        if (o.h == W && o.w == W)                                                                            \
            LAUNCH(local_gate##C, groups(pairs), pair(y), pair(a), pair(w0), pair(w1), pairs);               \
        else                                                                                                 \
            LAUNCH(local_gate##C##_dynamic, groups(pairs), pair(y), pair(a), pair(w0), pair(w1), o.h, o.w,   \
                   pairs);                                                                                   \
        break
            switch (o.channels) {
                LOCAL(32, 128);
                LOCAL(64, 64);
                LOCAL(128, 32);
                LOCAL(256, 16);
            }
#undef LOCAL
            break;
        case MeanProject: {
            const int chunks = groups(in.pixels(), 256);
            auto *partial = static_cast<float *>(scratch);
            LAUNCH(mean_partial_dynamic, batch * (o.channels / 32) * chunks, partial, a, in.pixels(),
                   o.channels, chunks);
            LAUNCH(mean_project, batch, y, partial, w0, w1, in.pixels(), o.channels, chunks);
            break;
        }
        case LocalSkip:
        case GlobalSkip: {
            if (i + 1 == count || ops[i + 1].kind != Rms || ops[i + 1].input[1] < 0) {
                if (op.kind == LocalSkip) {
                    LAUNCH(local_skip, groups(pairs), pair(y), pair(a), pair(b), pair(c), pair(w0), pixels,
                           channels2, pairs);
                } else {
                    LAUNCH(global_skip, groups(pairs), pair(y), pair(a), pair(b), pair(w0), channels2, pairs);
                }
                break;
            }
            const auto &next = ops[++i];
            const auto *scale = pair(wt(next.weight[0]));
            const auto *offset = pair(wt(next.weight[1]));
            auto *normalized = pair(act(next.out));
#define NORM(C, NAME)                                                                                        \
    case C:                                                                                                  \
        LAUNCH(NAME##C, norm_grid, pair(y), normalized, pair(a), pair(b), pair(c), pair(w0), scale, offset,  \
               pixels, sites);                                                                               \
        break
            if (op.kind == LocalSkip) {
                switch (o.channels) {
                    NORM(32, local_norm);
                    NORM(64, local_norm);
                    NORM(128, local_norm);
                    NORM(256, local_norm);
                }
            } else {
                switch (o.channels) {
                    NORM(32, global_norm);
                    NORM(64, global_norm);
                    NORM(128, global_norm);
                    NORM(256, global_norm);
                    NORM(512, global_norm);
                }
            }
#undef NORM
            break;
        }
        case Inception:
#define INCEPTION(C, W)                                                                                      \
    case C:                                                                                                  \
        if (o.h == W && o.w == W) {                                                                          \
            const int blocks = groups(sites * (C * 3 / 4 - 3 * C / 16)) + 3 * groups(sites * (C / 16));      \
            inception_bands<C, W>                                                                            \
                <<<blocks, threads, 0, stream>>>(pair(y), pair(a), pair(w0), pair(w1), sites);               \
        } else                                                                                               \
            LAUNCH(inception##C##_dynamic, groups(pairs), pair(y), pair(a), pair(w0), pair(w1), o.h, o.w, 0, \
                   pairs);                                                                                   \
        break
            switch (2 * o.channels / 3) {
                INCEPTION(32, 128);
                INCEPTION(64, 64);
                INCEPTION(128, 32);
                INCEPTION(256, 16);
            }
#undef INCEPTION
            break;
        case Shuffle:
            LAUNCH(shuffle, groups(total), y, a, o.h, o.w, o.channels, 0, total);
            break;
        case Concat:
            LAUNCH(concat, groups(total / 8), reinterpret_cast<uint4 *>(y),
                   reinterpret_cast<const uint4 *>(a), reinterpret_cast<const uint4 *>(b),
                   reinterpret_cast<const uint4 *>(c), reinterpret_cast<const uint4 *>(d), in.channels / 8,
                   channels(op.input[1]) / 8, channels(op.input[2]) / 8, channels(op.input[3]) / 8,
                   o.channels / 8, total / 8);
            break;
        case Silu:
            LAUNCH(silu, groups(pairs), pair(y), pair(a), pairs);
            break;
        case Span:
            LAUNCH(span_gate, groups(pairs), pair(y), pair(a), pair(b), pairs);
            break;
        case Depthwise:
            if (o.h == 8 && o.w == 8) {
                LAUNCH(depthwise, groups(total), y, a, w0, w1, in.channels, total);
            } else {
                LAUNCH(depthwise_dynamic, groups(total), y, a, w0, w1, in.channels, o.h, o.w, total);
            }
            break;
        case Attention:
            // The package exporter requires spatial attention, as does the
            // Vulkan implementation. The packed legacy temperatures are unused.
            if (pixels == 64) {
                LAUNCH(attention, batch * 16, y, a);
            } else {
                attention_dynamic<<<batch * 16 * groups(pixels, 4), 128, 0, stream>>>(y, a, pixels);
            }
            break;
        case Gate:
            LAUNCH(gate, groups(total), y, a, b, in.channels, total);
            break;
        case Add:
            LAUNCH(add, groups(total), y, a, b, total);
            break;
        case Rgb:
            LAUNCH(rgb, groups(total), rgb_out, a, rgb_in, reinterpret_cast<const float *>(w0), pixels,
                   total);
            break;
        case ShuffleConcat:
            LAUNCH(shuffle_concat, groups(pairs), pair(y), pair(a), pair(b), o.h, o.w, channels2, pairs);
            break;
        }
        HIP_TRY(hipGetLastError());
    }
    if (pad_out) {
        int actual = batch * 3 * h * w;
        LAUNCH(crop_rgb, groups(actual), device_out, pad_out, h, w, ph, pw, actual);
    }
#undef LAUNCH
    return hipGetLastError();
}

} // namespace

extern "C" int pgrt_hip_check_device(int device, const char *arch) {
    hipDeviceProp_t properties{};
    HIP_TRY(hipGetDeviceProperties(&properties, device));
    return (std::strncmp(properties.gcnArchName, arch, std::strlen(arch)) == 0 &&
            std::strcspn(properties.gcnArchName, ":") == std::strlen(arch))
               ? hipSuccess
               : hipErrorNoBinaryForGpu;
}

extern "C" const char *pgrt_hip_get_error(int status) {
    return hipGetErrorString(static_cast<hipError_t>(status));
}

extern "C" int pgrt_hip_memory(int device, size_t *free, size_t *total) {
    HIP_TRY(hipSetDevice(device));
    return hipMemGetInfo(free, total);
}

extern "C" int pgrt_hip_upload(int device, const void *source, size_t bytes, void **out) {
    HIP_TRY(hipSetDevice(device));
    void *ptr{};
    HIP_TRY(hipMalloc(&ptr, bytes));
    auto status = hipMemcpy(ptr, source, bytes, hipMemcpyHostToDevice);
    if (status != hipSuccess)
        (void)hipFree(ptr);
    else
        *out = ptr;
    return status;
}

extern "C" void pgrt_hip_free(int device, void *ptr) {
    if (hipSetDevice(device) == hipSuccess)
        (void)hipFree(ptr);
}

extern "C" int pgrt_hip_capture(int device, const void *weights, size_t arena_bytes, size_t scratch_bytes,
                                int batch, int h, int w, const Tensor *tensors, const Op *ops, size_t count,
                                void **out) {
    HIP_TRY(hipSetDevice(device));
    auto plan = std::unique_ptr<Plan>(new (std::nothrow) Plan{device, batch, h, w, 0});
    if (!plan)
        return hipErrorOutOfMemory;
    HIP_TRY(plan->allocate(arena_bytes, scratch_bytes, tensors[0].h, tensors[0].w));
    HIP_TRY(hipStreamBeginCapture(plan->stream, hipStreamCaptureModeThreadLocal));
    const auto forward = plan->forward(weights, tensors, ops, count);
    hipGraph_t graph{};
    auto status = hipStreamEndCapture(plan->stream, &graph);
    if (forward != hipSuccess)
        status = forward;
    if (status == hipSuccess) {
        status = hipGraphInstantiate(&plan->exec, graph, nullptr, nullptr, 0);
    }
    if (graph)
        (void)hipGraphDestroy(graph);
    if (status == hipSuccess)
        *out = plan.release();
    return status;
}

extern "C" int pgrt_hip_run(void *handle, const void *input, void *output) {
    auto &plan = *static_cast<Plan *>(handle);
    HIP_TRY(hipSetDevice(plan.device));
    std::memcpy(plan.host_in, input, plan.bytes);
    HIP_TRY(hipMemcpyAsync(plan.device_in, plan.host_in, plan.bytes, hipMemcpyHostToDevice, plan.stream));
    auto status = hipGraphLaunch(plan.exec, plan.stream);
    if (status == hipSuccess) {
        status =
            hipMemcpyAsync(plan.host_out, plan.device_out, plan.bytes, hipMemcpyDeviceToHost, plan.stream);
    }
    const auto sync = hipStreamSynchronize(plan.stream);
    if (status != hipSuccess)
        return status;
    if (sync == hipSuccess)
        std::memcpy(output, plan.host_out, plan.bytes);
    return sync;
}

extern "C" void pgrt_hip_destroy(void *handle) { delete static_cast<Plan *>(handle); }
