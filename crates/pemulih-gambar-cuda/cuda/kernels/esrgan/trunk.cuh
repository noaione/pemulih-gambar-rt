// 2D-halo Direct 3x3 Tensor Core kernels for ESRGAN trunk:
// 1. `direct_3x3_strided_xy_leaky_{f32,f16}`: RDB conv1..4 (cin multiple of 32, cout = 32)
//    using 8x16 spatial tiles (128 pixels/CTA, 4 warps, 2 M16 tiles/warp).
// 2. `conv64_res_{f32,f16}`: fused Conv3x3(cin->64) + bias + scale * conv + residual (+ optional RRDB)
//    for RDB conv5 (192->64) and conv_body (64->64), eliminating conv5_buf DRAM traffic and 70 launches.

// Trunk features are groups of 32 channels, `group` elements apart: two residual groups at `x`,
// then up to four growth groups at `growth`.
__device__ __forceinline__ const half* group_ptr(
    const half* x, const half* growth, size_t group, int ks) {
    return ks < 2 ? x + ks * group : growth + (ks - 2) * group;
}

template<bool HalfAccumulate>
__device__ __forceinline__ void direct_3x3_strided_xy_leaky_impl(
    const half* x,
    const half* growth,
    half* dst,
    const half* __restrict__ w_packed,
    const float* __restrict__ bias,
    int n,
    int h,
    int w,
    int cin,
    int stride,
    size_t group) {
    constexpr int TILE_H = 8;
    constexpr int TILE_W = 16;
    constexpr int SMEM_W = TILE_W + 2; // 18
    constexpr int SMEM_PIX = (TILE_H + 2) * SMEM_W; // 180

    __shared__ struct {
        half x[2][SMEM_PIX * 32]; // 2 x 11,520 B = 23,040 B
        half w[2][32 * 32];       // 2 x 2,048 B  = 4,096 B (1 tap at a time)
    } smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx0 = blockIdx.x * TILE_W;
    const int by0 = blockIdx.y * TILE_H;
    const int batch = blockIdx.z;
    if (batch >= n) return;

    const size_t batch_off = size_t(batch) * h * w * stride;
    const int num_k32 = cin >> 5;
    const int total_taps = num_k32 * 9;

    auto load_x_stage = [&](int ks, int x_buf) {
        const half* src = group_ptr(x, growth, group, ks) + batch_off;
        for (int idx = tid; idx < SMEM_PIX * 4; idx += 128) {
            const int pix = idx >> 2;
            const int sy = pix / SMEM_W;
            const int sx = pix - sy * SMEM_W;
            const int c4 = idx & 3;
            const int gy = by0 + sy - 1;
            const int gx = bx0 + sx - 1;
            const bool valid = (gy >= 0 && gy < h && gx >= 0 && gx < w);
            const half* gptr =
                valid ? (src + (size_t(gy) * w + gx) * stride + c4 * 8) : src;
            half* sptr = &smem.x[x_buf][pix * 32 + (c4 ^ (pix & 3)) * 8];
            copy_async(sptr, gptr, valid);
        }
    };

    auto load_w_tap = [&](int stage_tap, int w_buf) {
        const half* w_src = w_packed + size_t(stage_tap) * 1024;
        copy_async_always(&smem.w[w_buf][tid * 8], w_src + tid * 8);
    };

    load_x_stage(0, 0);
    load_w_tap(0, 0);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    Accumulator<HalfAccumulate> acc[2][4]; // 2 M16 rows x 4 n8 tiles = 32 cout
    const int m = lane & 15;

    for (int ks = 0; ks < num_k32; ++ks) {
        const int x_buf = ks & 1;
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int ky = tap / 3;
            const int kx = tap - ky * 3;
            const int stage_tap = ks * 9 + tap;
            const int cur_w_buf = stage_tap & 1;
            const int next_stage = stage_tap + 1;

            if (next_stage < total_taps) {
                load_w_tap(next_stage, next_stage & 1);
                cp_async_commit();
            }
            if (tap == 6 && ks + 1 < num_k32) {
                load_x_stage(ks + 1, (ks + 1) & 1);
                cp_async_commit();
            }

            const int sy0 = warp_id * 2 + ky;
            const int pix_a0 = sy0 * SMEM_W + m + kx;
            const int pix_a1 = (sy0 + 1) * SMEM_W + m + kx;

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int c4 = kk * 2 + (lane >> 4);
                unsigned a0[4], a1[4];
                load_matrix_x4(a0, &smem.x[x_buf][pix_a0 * 32 + (c4 ^ (pix_a0 & 3)) * 8]);
                load_matrix_x4(a1, &smem.x[x_buf][pix_a1 * 32 + (c4 ^ (pix_a1 & 3)) * 8]);

                const int w_chunk = kk * 2 + ((lane >> 3) & 1);
                unsigned b0[4], b1[4];
                load_matrix_x4(b0, &smem.w[cur_w_buf][swizzle32((lane >> 4) * 8 + (lane & 7), w_chunk)]);
                load_matrix_x4(b1, &smem.w[cur_w_buf][swizzle32(16 + (lane >> 4) * 8 + (lane & 7), w_chunk)]);

                acc[0][0].mma(a0, b0[0], b0[1]);
                acc[0][1].mma(a0, b0[2], b0[3]);
                acc[0][2].mma(a0, b1[0], b1[1]);
                acc[0][3].mma(a0, b1[2], b1[3]);

                acc[1][0].mma(a1, b0[0], b0[1]);
                acc[1][1].mma(a1, b0[2], b0[3]);
                acc[1][2].mma(a1, b1[0], b1[1]);
                acc[1][3].mma(a1, b1[2], b1[3]);
            }

            if (next_stage < total_taps) {
                if (tap == 6 && ks + 1 < num_k32) {
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();
            }
        }
    }

    half* batch_dst = dst + batch_off;
#pragma unroll
    for (int m_tile = 0; m_tile < 2; ++m_tile) {
        const int gy = by0 + warp_id * 2 + m_tile;
        if (gy >= h) continue;
#pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row) {
            const int col = (lane >> 2) + 8 * half_row;
            const int gx = bx0 + col;
            if (gx < w) {
                half* dst_px = batch_dst + (size_t(gy) * w + gx) * stride;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int out_c = g * 8 + (lane & 3) * 2;
                    const float2 b_pair = *reinterpret_cast<const float2*>(bias + out_c);
                    float2 v = acc[m_tile][g].pair(half_row);
                    v.x += b_pair.x;
                    v.y += b_pair.y;
                    v.x = v.x >= 0.f ? v.x : v.x * 0.2f;
                    v.y = v.y >= 0.f ? v.y : v.y * 0.2f;
                    const half2 h2 = __floats2half2_rn(v.x, v.y);
                    *reinterpret_cast<unsigned*>(dst_px + out_c) =
                        *reinterpret_cast<const unsigned*>(&h2);
                }
            }
        }
    }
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

template<bool HalfAccumulate>
__device__ __forceinline__ void conv64_res_impl(
    const half* x,
    const half* growth,
    const half* res_in,
    half* dst,
    half* rrdb_buf,
    const half* __restrict__ w_packed,
    const float* __restrict__ bias,
    int n,
    int h,
    int w,
    int cin,
    int res_stride,
    size_t res_group,
    float conv_scale) {
    constexpr int TILE_H = 8;
    constexpr int TILE_W = 16;
    constexpr int SMEM_W = TILE_W + 2; // 18
    constexpr int SMEM_PIX = (TILE_H + 2) * SMEM_W; // 180

    __shared__ struct {
        half x[2][SMEM_PIX * 32]; // 2 x 11,520 B = 23,040 B
        half w[2][64 * 32];       // 2 x 4,096 B  = 8,192 B (1 tap at a time)
    } smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx0 = blockIdx.x * TILE_W;
    const int by0 = blockIdx.y * TILE_H;
    const int batch = blockIdx.z;
    if (batch >= n) return;

    const size_t plane = size_t(n) * h * w * 32;
    const size_t batch_off = size_t(batch) * h * w * 32;
    const int num_k32 = cin >> 5;
    const int total_taps = num_k32 * 9;

    auto load_x_stage = [&](int ks, int x_buf) {
        const half* src = group_ptr(x, growth, plane, ks) + batch_off;
        for (int idx = tid; idx < SMEM_PIX * 4; idx += 128) {
            const int pix = idx >> 2;
            const int sy = pix / SMEM_W;
            const int sx = pix - sy * SMEM_W;
            const int c4 = idx & 3;
            const int gy = by0 + sy - 1;
            const int gx = bx0 + sx - 1;
            const bool valid = (gy >= 0 && gy < h && gx >= 0 && gx < w);
            const half* gptr =
                valid ? (src + (size_t(gy) * w + gx) * 32 + c4 * 8) : src;
            half* sptr = &smem.x[x_buf][pix * 32 + (c4 ^ (pix & 3)) * 8];
            copy_async(sptr, gptr, valid);
        }
    };

    auto load_w_tap = [&](int stage_tap, int w_buf) {
        const half* w_src = w_packed + size_t(stage_tap) * 2048;
        copy_async_always(&smem.w[w_buf][tid * 8], w_src + tid * 8);
        copy_async_always(&smem.w[w_buf][(tid + 128) * 8], w_src + (tid + 128) * 8);
    };

    load_x_stage(0, 0);
    load_w_tap(0, 0);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    Accumulator<HalfAccumulate> acc[2][8]; // 2 M16 rows x 8 n8 tiles = 64 cout
    const int m = lane & 15;

    for (int ks = 0; ks < num_k32; ++ks) {
        const int x_buf = ks & 1;
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int ky = tap / 3;
            const int kx = tap - ky * 3;
            const int stage_tap = ks * 9 + tap;
            const int cur_w_buf = stage_tap & 1;
            const int next_stage = stage_tap + 1;

            if (next_stage < total_taps) {
                load_w_tap(next_stage, next_stage & 1);
                cp_async_commit();
            }
            if (tap == 6 && ks + 1 < num_k32) {
                load_x_stage(ks + 1, (ks + 1) & 1);
                cp_async_commit();
            }

            const int sy0 = warp_id * 2 + ky;
            const int pix_a0 = sy0 * SMEM_W + m + kx;
            const int pix_a1 = (sy0 + 1) * SMEM_W + m + kx;

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int c4 = kk * 2 + (lane >> 4);
                unsigned a0[4], a1[4];
                load_matrix_x4(a0, &smem.x[x_buf][pix_a0 * 32 + (c4 ^ (pix_a0 & 3)) * 8]);
                load_matrix_x4(a1, &smem.x[x_buf][pix_a1 * 32 + (c4 ^ (pix_a1 & 3)) * 8]);

                const int w_chunk = kk * 2 + ((lane >> 3) & 1);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    unsigned b[4];
                    const int row = p * 16 + (lane >> 4) * 8 + (lane & 7);
                    load_matrix_x4(b, &smem.w[cur_w_buf][swizzle32(row, w_chunk)]);
                    acc[0][p * 2 + 0].mma(a0, b[0], b[1]);
                    acc[0][p * 2 + 1].mma(a0, b[2], b[3]);
                    acc[1][p * 2 + 0].mma(a1, b[0], b[1]);
                    acc[1][p * 2 + 1].mma(a1, b[2], b[3]);
                }
            }

            if (next_stage < total_taps) {
                if (tap == 6 && ks + 1 < num_k32) {
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();
            }
        }
    }

    const size_t batch_pix = size_t(batch) * h * w;
    const int q = lane & 3;
#pragma unroll
    for (int m_tile = 0; m_tile < 2; ++m_tile) {
        const int gy = by0 + warp_id * 2 + m_tile;
#pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row) {
            const int gx = bx0 + (lane >> 2) + 8 * half_row;
            const size_t px_idx = batch_pix + size_t(gy) * w + gx;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                float2 v[4];
                gather_n8<HalfAccumulate>(v, acc[m_tile] + p * 4, half_row, q);
                if (gy >= h || gx >= w) continue;
                const size_t res_off = px_idx * res_stride + p * res_group + q * 8;
                const uint4 r_raw = *reinterpret_cast<const uint4*>(res_in + res_off);
                const half2* r = reinterpret_cast<const half2*>(&r_raw);
                const float2* b8 = reinterpret_cast<const float2*>(bias + p * 32 + q * 8);
                float2 y[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 bi = b8[i], ri = __half22float2(r[i]);
                    y[i] = make_float2((v[i].x + bi.x) * conv_scale + ri.x, (v[i].y + bi.y) * conv_scale + ri.y);
                }
                half2 out[4];
                if (rrdb_buf == nullptr) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) out[i] = __floats2half2_rn(y[i].x, y[i].y);
                } else {
                    uint4* rrdb_px = reinterpret_cast<uint4*>(rrdb_buf + px_idx * 32 + p * plane + q * 8);
                    const uint4 rr_raw = *rrdb_px;
                    const half2* rr = reinterpret_cast<const half2*>(&rr_raw);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 s = __half22float2(rr[i]);
                        out[i] = __floats2half2_rn(s.x + 0.2f * y[i].x, s.y + 0.2f * y[i].y);
                    }
                    *rrdb_px = *reinterpret_cast<const uint4*>(out);
                }
                if (dst != nullptr) *reinterpret_cast<uint4*>(dst + res_off) = *reinterpret_cast<const uint4*>(out);
            }
        }
    }
}

extern "C" __global__ void direct_3x3_strided_xy_leaky_f32(
    const half* x,
    const half* growth,
    half* dst,
    const half* __restrict__ w_packed,
    const float* __restrict__ bias,
    int n,
    int h,
    int w,
    int cin,
    int stride,
    size_t group) {
    direct_3x3_strided_xy_leaky_impl<false>(x, growth, dst, w_packed, bias, n, h, w, cin, stride, group);
}

extern "C" __global__ void direct_3x3_strided_xy_leaky_f16(
    const half* x,
    const half* growth,
    half* dst,
    const half* __restrict__ w_packed,
    const float* __restrict__ bias,
    int n,
    int h,
    int w,
    int cin,
    int stride,
    size_t group) {
    direct_3x3_strided_xy_leaky_impl<true>(x, growth, dst, w_packed, bias, n, h, w, cin, stride, group);
}

extern "C" __global__ void conv64_res_f32(
    const half* x,
    const half* growth,
    const half* res_in,
    half* dst,
    half* rrdb_buf,
    const half* __restrict__ w_packed,
    const float* __restrict__ bias,
    int n,
    int h,
    int w,
    int cin,
    int res_stride,
    size_t res_group,
    float conv_scale) {
    conv64_res_impl<false>(x, growth, res_in, dst, rrdb_buf, w_packed, bias, n, h, w, cin, res_stride, res_group, conv_scale);
}

extern "C" __global__ void conv64_res_f16(
    const half* x,
    const half* growth,
    const half* res_in,
    half* dst,
    half* rrdb_buf,
    const half* __restrict__ w_packed,
    const float* __restrict__ bias,
    int n,
    int h,
    int w,
    int cin,
    int res_stride,
    size_t res_group,
    float conv_scale) {
    conv64_res_impl<true>(x, growth, res_in, dst, rrdb_buf, w_packed, bias, n, h, w, cin, res_stride, res_group, conv_scale);
}
