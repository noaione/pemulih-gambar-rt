#pragma once

#include <cuda_fp16.h>

// Shared Tensor-Core / async-copy PTX helpers for sm_80+ (cp.async,
// m16n8k16) with Turing sm_75 fallbacks (synchronous uint4 copies, m16n8k8),
// plus ldmatrix, shared-memory XOR swizzling, and deterministic noise.

__device__ __forceinline__ unsigned shared_address(const void* pointer) {
    return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// 16-byte async copy; src_bytes 0 fills the destination with zeros.
__device__ __forceinline__ void copy_async(half* target, const half* source, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(shared_address(target)), "l"(source),
                 "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void copy_async_always(half* target, const half* source) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(shared_address(target)), "l"(source));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
    if constexpr (N == 0) {
        asm volatile("cp.async.wait_group 0;\n");
    } else if constexpr (N == 1) {
        asm volatile("cp.async.wait_group 1;\n");
    } else {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
    }
}
#else
__device__ __forceinline__ void copy_async(half* target, const half* source, bool valid) {
    *reinterpret_cast<uint4*>(target) = valid ? *reinterpret_cast<const uint4*>(source) : make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ void copy_async_always(half* target, const half* source) {
    *reinterpret_cast<uint4*>(target) = *reinterpret_cast<const uint4*>(source);
}

__device__ __forceinline__ void cp_async_commit() {}

template<int N>
__device__ __forceinline__ void cp_async_wait() {}
#endif

__device__ __forceinline__ int swizzle64(int row, int chunk) { return (row * 8 + (chunk ^ (row & 7))) * 8; }
__device__ __forceinline__ int swizzle32(int row, int chunk) { return (row * 4 + (chunk ^ ((row >> 1) & 3))) * 8; }
__device__ __forceinline__ int swizzle16(int row, int chunk) { return (row * 2 + (chunk ^ ((row >> 2) & 1))) * 8; }

__device__ __forceinline__ void load_matrix_x4(unsigned (&r)[4], const half* pointer) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(shared_address(pointer))
                 : "memory");
}

__device__ __forceinline__ void load_matrix_x2(unsigned (&r)[2], const half* pointer) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(shared_address(pointer))
                 : "memory");
}

template<bool HalfAccumulate> struct Accumulator;

template<> struct Accumulator<false> {
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    __device__ __forceinline__ void mma(const unsigned (&a)[4], unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
            "{%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, "
            "{%0, %1, %2, %3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(b0));
        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, "
            "{%0, %1, %2, %3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
    }
    __device__ __forceinline__ float2 pair(int half_row) const {
        return make_float2(c[2 * half_row], c[2 * half_row + 1]);
    }
    __device__ __forceinline__ unsigned packed_half2(int half_row) const {
        const half2 h = __floats2half2_rn(c[2 * half_row], c[2 * half_row + 1]);
        return *reinterpret_cast<const unsigned*>(&h);
    }
};

template<> struct Accumulator<true> {
    unsigned c[2] = {0u, 0u};
    __device__ __forceinline__ void mma(const unsigned (&a)[4], unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, "
            "{%0, %1};\n"
            : "+r"(c[0]), "+r"(c[1])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
        asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, "
            "{%0, %1};\n"
            : "+r"(c[0]), "+r"(c[1])
            : "r"(a[0]), "r"(a[1]), "r"(b0));
        asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, "
            "{%0, %1};\n"
            : "+r"(c[0]), "+r"(c[1])
            : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
    }
    __device__ __forceinline__ float2 pair(int half_row) const {
        const unsigned value = c[half_row];
        return __half22float2(*reinterpret_cast<const half2*>(&value));
    }
    __device__ __forceinline__ unsigned packed_half2(int half_row) const { return c[half_row]; }
};

// 4x4 transpose across a quad: lane q gets element q of each lane's (v0, v1, v2, v3).
__device__ __forceinline__ uint4 quad_transpose4(unsigned v0, unsigned v1, unsigned v2, unsigned v3, int q) {
    const unsigned s1 = __shfl_xor_sync(0xffffffff, (q & 1) ? v0 : v1, 1);
    if (q & 1) v0 = s1;
    else v1 = s1;
    const unsigned s3 = __shfl_xor_sync(0xffffffff, (q & 1) ? v2 : v3, 1);
    if (q & 1) v2 = s3;
    else v3 = s3;
    const unsigned t0 = __shfl_xor_sync(0xffffffff, (q & 2) ? v0 : v2, 2);
    if (q & 2) v0 = t0;
    else v2 = t0;
    const unsigned t1 = __shfl_xor_sync(0xffffffff, (q & 2) ? v1 : v3, 2);
    if (q & 2) v1 = t1;
    else v3 = t1;
    return make_uint4(v0, v1, v2, v3);
}

// Regroups one row of four n8 tiles, held two channels per lane, so quad lane q holds all 8 channels of tile q.
template<bool HalfAccumulate>
__device__ __forceinline__ void gather_n8(float2 (&v)[4], const Accumulator<HalfAccumulate>* acc, int half_row, int q) {
    if constexpr (HalfAccumulate) {
        const uint4 u = quad_transpose4(acc[0].c[half_row], acc[1].c[half_row], acc[2].c[half_row], acc[3].c[half_row], q);
        const half2* pairs = reinterpret_cast<const half2*>(&u);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half22float2(pairs[i]);
    } else {
        uint4 u[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = 2 * half_row + i;
            u[i] = quad_transpose4(__float_as_uint(acc[0].c[c]), __float_as_uint(acc[1].c[c]),
                                   __float_as_uint(acc[2].c[c]), __float_as_uint(acc[3].c[c]), q);
        }
        v[0] = make_float2(__uint_as_float(u[0].x), __uint_as_float(u[1].x));
        v[1] = make_float2(__uint_as_float(u[0].y), __uint_as_float(u[1].y));
        v[2] = make_float2(__uint_as_float(u[0].z), __uint_as_float(u[1].z));
        v[3] = make_float2(__uint_as_float(u[0].w), __uint_as_float(u[1].w));
    }
}

__device__ __forceinline__ float quad_sum(float value) {
    value += __shfl_xor_sync(0xffffffff, value, 1);
    value += __shfl_xor_sync(0xffffffff, value, 2);
    return value;
}

__device__ __forceinline__ float hash_noise_float(int index) {
    unsigned x = unsigned(index) * 2654435761u + 0x9e3779b9u;
    x ^= x >> 15;
    x *= 0x2c1b3c6du;
    x ^= x >> 12;
    return float(x & 0xffffu) / 32768.f - 1.f;
}
