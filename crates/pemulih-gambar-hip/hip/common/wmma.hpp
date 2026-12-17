#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <type_traits>

namespace pgrt_wmma {

using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));

#if defined(__GFX11__)
using Operand = _Float16 __attribute__((ext_vector_type(16)));
constexpr int operand_size = 16;
#else
using Operand = Half8;
constexpr int operand_size = 8;
#endif

__device__ inline int operand_start(int lane) {
    // RDNA3 supplies the full K dimension in each half of the wave.
    return operand_size == 16 ? 0 : lane / 16 * 8;
}

__device__ inline int result_row(int lane, int element) {
    return operand_size == 16 ? 2 * element + lane / 16 : element + lane / 16 * 8;
}

__device__ inline Half8 load_vector(const half *ptr) {
    return __builtin_bit_cast(Half8, *reinterpret_cast<const uint4 *>(ptr));
}

__device__ inline Float8 load8(const half *ptr) {
    return __builtin_convertvector(load_vector(ptr), Float8);
}

__device__ inline void store8(half *ptr, Float8 values) {
    *reinterpret_cast<uint4 *>(ptr) =
        __builtin_bit_cast(uint4, __builtin_convertvector(values, Half8));
}

__device__ inline Operand load_full(const half *ptr) {
#if defined(__GFX11__)
    const Half8 lo = load_vector(ptr);
    const Half8 hi = load_vector(ptr + 8);
    Operand values;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        values[i] = lo[i];
        values[8 + i] = hi[i];
    }
    return values;
#else
    return load_vector(ptr);
#endif
}

// XOR-swizzled 32-byte (16-half) weight panel rows. Each row has two
// 16-byte chunks; swapping the chunk order for every group of four rows
// keeps lane reads conflict-free with both RDNA3 32-byte operands and
// RDNA4 16-byte operands.
__device__ inline int panel_offset(int row, int chunk) {
    return row * 2 + (chunk ^ ((row >> 2) & 1));
}

__device__ inline void panel_store(uint4 *panel, int row, int chunk, uint4 value) {
    panel[panel_offset(row, chunk)] = value;
}

__device__ inline Operand panel_load(const uint4 *panel, int row, int chunk) {
#if defined(__GFX11__)
    const int bit = (row >> 2) & 1;
    const Half8 lo = __builtin_bit_cast(Half8, panel[row * 2 + bit]);
    const Half8 hi = __builtin_bit_cast(Half8, panel[row * 2 + (bit ^ 1)]);
    Operand values;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        values[i] = lo[i];
        values[8 + i] = hi[i];
    }
    return values;
#else
    return __builtin_bit_cast(Operand, panel[panel_offset(row, chunk)]);
#endif
}

__device__ inline Operand load(const half *ptr, int remaining) {
    Operand values{};
    if (remaining > 0) {
        const auto lo = load_vector(ptr);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            values[i] = lo[i];
    }
#if defined(__GFX11__)
    if (remaining > 8) {
        const auto hi = load_vector(ptr + 8);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            values[8 + i] = hi[i];
    }
#endif
    return values;
}

__device__ inline Float8 mma(Operand a, Operand b, Float8 accum) {
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, accum);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, accum);
#endif
}

__device__ inline Float8 contiguous_rows(Float8 accum, int lane) {
#if defined(__GFX11__)
    // The first half-wave owns even rows, and the second owns odd rows.
    // Exchange them in pairs to restore contiguous eight-channel stores.
    Float8 result;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo_odd = __shfl_xor(accum[i], 16, 32);
        const float hi_even = __shfl_xor(accum[i + 4], 16, 32);
        result[2 * i] = lane < 16 ? accum[i] : hi_even;
        result[2 * i + 1] = lane < 16 ? lo_odd : accum[i + 4];
    }
    return result;
#else
    return accum;
#endif
}

} // namespace pgrt_wmma

// The shared CUDA spatial-attention kernel uses these WMMA operations. HIP
// only instantiates its FP32-accumulation path.
namespace wmma {

enum Role { matrix_a, matrix_b, accumulator };
enum Layout { row_major, col_major };
constexpr auto mem_row_major = row_major;

template <Role R, int M, int N, int K, class T, Layout L = row_major> struct fragment {
    static_assert(M == 16 && N == 16 && K == 16);
    static_assert(R == accumulator ? std::is_same_v<T, float> : std::is_same_v<T, half>);
    std::conditional_t<R == accumulator, pgrt_wmma::Float8, pgrt_wmma::Operand> data;
};

using Accumulator = fragment<accumulator, 16, 16, 16, float>;

__device__ inline void fill_fragment(Accumulator &out, float value) {
    out.data = pgrt_wmma::Float8{} + value;
}

template <Role R, Layout L>
__device__ void load_matrix_sync(fragment<R, 16, 16, 16, half, L> &out, const half *ptr, int stride) {
    const int lane = threadIdx.x % 32;
    const int major = lane % 16, k = pgrt_wmma::operand_start(lane);
    if constexpr ((R == matrix_a && L == row_major) || (R == matrix_b && L == col_major)) {
        out.data = pgrt_wmma::load(ptr + major * stride + k, pgrt_wmma::operand_size);
    } else {
#pragma unroll
        for (int i = 0; i < pgrt_wmma::operand_size; ++i)
            out.data[i] = __builtin_bit_cast(_Float16, ptr[(k + i) * stride + major]);
    }
}

template <Layout A, Layout B>
__device__ void mma_sync(Accumulator &out, const fragment<matrix_a, 16, 16, 16, half, A> &a,
                         const fragment<matrix_b, 16, 16, 16, half, B> &b, const Accumulator &accum) {
    out.data = pgrt_wmma::mma(a.data, b.data, accum.data);
}

__device__ inline void store_matrix_sync(float *ptr, const Accumulator &accum, int stride, Layout) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        ptr[pgrt_wmma::result_row(lane, i) * stride + lane % 16] = accum.data[i];
}

} // namespace wmma
