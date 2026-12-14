// 2D-halo Direct 3x3 StridedXyLeaky Tensor Core kernel for RDB conv1..4 (cout = 32).
//
// Reads cat_buf[N, H, W, s_cat] at channel offset 0 (cin in {64, 96, 128, 160}),
// computes 3x3 conv + bias + LeakyReLU(0.2), and writes to cat_buf[N, H, W, dst_off..dst_off+32].
// Each CTA computes a 4x16 spatial tile (64 pixels, 4 warps = 128 threads, M=16 per warp, N=32).

template<bool HalfAccumulate>
__device__ __forceinline__ void direct_3x3_strided_xy_leaky_impl(
    half* __restrict__ cat_buf,
    const half* __restrict__ w_packed,
    const float* __restrict__ bias,
    int n,
    int h,
    int w,
    int cin,
    int s_cat,
    int dst_off) {
    constexpr int TILE_H = 4;
    constexpr int TILE_W = 16;
    constexpr int SMEM_W = TILE_W + 2; // 18
    constexpr int SMEM_PIX = (TILE_H + 2) * SMEM_W; // 108

    __shared__ struct {
        half x[2][SMEM_PIX * 32]; // 2 x 6,912 B = 13,824 B (align 16 -> multiple of 16)
        half w[2][3 * 32 * 32];   // 2 x 6,144 B = 12,288 B (3 kx taps of [32][32] pre-swizzled)
    } smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx0 = blockIdx.x * TILE_W;
    const int by0 = blockIdx.y * TILE_H;
    const int batch = blockIdx.z;
    if (batch >= n) return;

    const half* batch_cat = cat_buf + size_t(batch) * h * w * s_cat;
    const int num_k32 = cin >> 5;
    const int total_stages = num_k32 * 3;

    auto load_x_stage = [&](int ks, int x_buf) {
        const int k_base = ks * 32;
        for (int idx = tid; idx < SMEM_PIX * 4; idx += 128) {
            const int pix = idx >> 2;
            const int sy = pix / SMEM_W;
            const int sx = pix - sy * SMEM_W;
            const int c4 = idx & 3;
            const int gy = by0 + sy - 1;
            const int gx = bx0 + sx - 1;
            const bool valid = (gy >= 0 && gy < h && gx >= 0 && gx < w);
            const half* gptr =
                valid ? (batch_cat + (size_t(gy) * w + gx) * s_cat + k_base + c4 * 8) : batch_cat;
            half* sptr = &smem.x[x_buf][pix * 32 + (c4 ^ (pix & 3)) * 8];
            copy_async(sptr, gptr, valid);
        }
    };

    auto load_w_stage = [&](int stage, int w_buf) {
        const half* w_src = w_packed + size_t(stage) * (3 * 1024);
        for (int idx = tid; idx < (3 * 1024) / 8; idx += 128) {
            copy_async_always(&smem.w[w_buf][idx * 8], w_src + idx * 8);
        }
    };

    // Prologue: load x[0] and w[0]
    load_x_stage(0, 0);
    load_w_stage(0, 0);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    Accumulator<HalfAccumulate> acc[4]; // N = 32 = 4 x n8
    const int m = lane & 15;

    for (int ks = 0; ks < num_k32; ++ks) {
        const int x_buf = ks & 1;
#pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const int stage = ks * 3 + ky;
            const int cur_w_buf = stage & 1;
            const int next_stage = stage + 1;

            // At ky == 0: commit next weight stage first (older group) then x[ks+1] (newer group)
            // so cp_async_wait<1>() completes w[stage+1] while keeping x[ks+1] streaming.
            if (next_stage < total_stages) {
                load_w_stage(next_stage, next_stage & 1);
                cp_async_commit();
            }
            if (ky == 0 && ks + 1 < num_k32) {
                load_x_stage(ks + 1, (ks + 1) & 1);
                cp_async_commit();
            }

            const int sy = warp_id + ky;
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int pix_a = sy * SMEM_W + m + kx;
                const half* w_tap = &smem.w[cur_w_buf][kx * 1024];
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int c4 = kk * 2 + (lane >> 4);
                    unsigned a[4];
                    load_matrix_x4(a, &smem.x[x_buf][pix_a * 32 + (c4 ^ (pix_a & 3)) * 8]);

                    const int w_chunk = kk * 2 + ((lane >> 3) & 1);
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        unsigned b[4];
                        const int row = p * 16 + (lane >> 4) * 8 + (lane & 7);
                        load_matrix_x4(b, w_tap + swizzle32(row, w_chunk));
                        acc[p * 2 + 0].mma(a, b[0], b[1]);
                        acc[p * 2 + 1].mma(a, b[2], b[3]);
                    }
                }
            }

            if (next_stage < total_stages) {
                if (ky == 0 && ks + 1 < num_k32) {
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();
            }
        }
    }

    half* batch_dst = cat_buf + size_t(batch) * h * w * s_cat + dst_off;
#pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
        const int col = (lane >> 2) + 8 * half_row;
        const int gy = by0 + warp_id;
        const int gx = bx0 + col;
        if (gy < h && gx < w) {
            half* dst_px = batch_dst + (size_t(gy) * w + gx) * s_cat;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int out_c = g * 8 + (lane & 3) * 2;
                const float2 b_pair = *reinterpret_cast<const float2*>(bias + out_c);
                float2 v = acc[g].pair(half_row);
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

extern "C" __global__ void direct_3x3_strided_xy_leaky_f32(
    half* __restrict__ cat_buf,
    const half* __restrict__ w_packed,
    const float* __restrict__ bias,
    int n,
    int h,
    int w,
    int cin,
    int s_cat,
    int dst_off) {
    direct_3x3_strided_xy_leaky_impl<false>(cat_buf, w_packed, bias, n, h, w, cin, s_cat, dst_off);
}

extern "C" __global__ void direct_3x3_strided_xy_leaky_f16(
    half* __restrict__ cat_buf,
    const half* __restrict__ w_packed,
    const float* __restrict__ bias,
    int n,
    int h,
    int w,
    int cin,
    int s_cat,
    int dst_off) {
    direct_3x3_strided_xy_leaky_impl<true>(cat_buf, w_packed, bias, n, h, w, cin, s_cat, dst_off);
}
