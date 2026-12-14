// Fused Tensor Core tail kernels for NHWC FP16 ESRGAN (nf = 64).
//
// 1. `upconv_nearest2x_leaky_f16`: folds Nearest2x + Conv3x3 + Bias + LeakyReLU(0.2)
//    into 4 quadrants x 4 taps of 2x2 LR convolutions on [N, H, W, 64] -> [N, 2*H, 2*W, 64],
//    eliminating intermediate 2x nearest upsampling memory traffic and reducing MACs 2.25x.
// 2. `hr_conv1_unpack_f16` / `hr_conv1_unpack_f32`: fuses Conv3x3(64 -> 3) + Bias + planar NCHW
//    crop/unpack directly to [N, 3, out_h, out_w], eliminating `tail_a` write and `unpack_rgb`.

extern "C" __global__ void upconv_nearest2x_leaky_f16(
    half* __restrict__ dst,
    const half* __restrict__ src,
    const half* __restrict__ w_up,
    const float* __restrict__ bias,
    int n,
    int h,
    int w) {
    constexpr int TILE_H = 8;
    constexpr int TILE_W = 8;
    constexpr int SMEM_W = TILE_W + 2;
    constexpr int SMEM_PIX = (TILE_H + 2) * SMEM_W; // 100

    __shared__ struct {
        half x[SMEM_PIX * 64]; // 12,800 B
        half w[2][64 * 32];    // 8,192 B (two 4 KB stages, pre-swizzled via swizzle32)
    } smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx0 = blockIdx.x * TILE_W;
    const int by0 = blockIdx.y * TILE_H;
    const int batch = blockIdx.z;
    if (batch >= n) return;

    const half* src_batch = src + size_t(batch) * h * w * 64;
    for (int idx = tid; idx < SMEM_PIX * 8; idx += 128) {
        const int pix = idx >> 3;
        const int sy = pix / SMEM_W;
        const int sx = pix - sy * SMEM_W;
        const int k8 = idx & 7;
        const int gy = by0 + sy - 1;
        const int gx = bx0 + sx - 1;
        const bool valid = (gy >= 0 && gy < h && gx >= 0 && gx < w);
        const half* gptr = valid ? (src_batch + (size_t(gy) * w + gx) * 64 + k8 * 8) : src_batch;
        half* sptr = &smem.x[pix * 64 + (k8 ^ (pix & 7)) * 8];
        copy_async(sptr, gptr, valid);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int m = lane & 15;
    const int ly = warp_id * 2 + (m >> 3);
    const int lx = m & 7;

    half* dst_batch = dst + size_t(batch) * (2 * h) * (2 * w) * 64;

    for (int q = 0; q < 4; ++q) {
        const int dy = q >> 1;
        const int dx = q & 1;
        const half* w_q = w_up + size_t(q) * (8 * 2048);

        for (int j = 0; j < 2; ++j) {
            const int u = tid + j * 128;
            copy_async_always(&smem.w[0][u * 8], w_q + u * 8);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        Accumulator<false> acc[8];

        for (int s = 0; s < 8; ++s) {
            const int cur_buf = s & 1;
            if (s + 1 < 8) {
                const half* w_next = w_q + (s + 1) * 2048;
                const int next_buf = (s + 1) & 1;
                for (int j = 0; j < 2; ++j) {
                    const int u = tid + j * 128;
                    copy_async_always(&smem.w[next_buf][u * 8], w_next + u * 8);
                }
                cp_async_commit();
            }

            const int tap = s >> 1;
            const int ty = tap >> 1;
            const int tx = tap & 1;
            const int ko_half = s & 1;
            const int pix_a = (ly + dy + ty) * SMEM_W + (lx + dx + tx);

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int k8 = (ko_half * 2 + kk) * 2 + (lane >> 4);
                unsigned a[4];
                load_matrix_x4(a, &smem.x[pix_a * 64 + (k8 ^ (pix_a & 7)) * 8]);

                const int w_chunk = kk * 2 + ((lane >> 3) & 1);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    unsigned b[4];
                    const int row = p * 16 + (lane >> 4) * 8 + (lane & 7);
                    load_matrix_x4(b, &smem.w[cur_buf][swizzle32(row, w_chunk)]);
                    acc[p * 2 + 0].mma(a, b[0], b[1]);
                    acc[p * 2 + 1].mma(a, b[2], b[3]);
                }
            }

            if (s + 1 < 8) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }

#pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row) {
            const int m_out = (lane >> 2) + 8 * half_row;
            const int ly_out = warp_id * 2 + (m_out >> 3);
            const int lx_out = m_out & 7;
            const int hy = (by0 + ly_out) * 2 + dy;
            const int hx = (bx0 + lx_out) * 2 + dx;
            if (hy < 2 * h && hx < 2 * w) {
                half* dst_px = dst_batch + (size_t(hy) * (2 * w) + hx) * 64;
#pragma unroll
                for (int g = 0; g < 8; ++g) {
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

        if (q < 3) {
            __syncthreads();
        }
    }
}

template<typename T>
__device__ __forceinline__ void hr_conv1_unpack_impl(
    T* __restrict__ out,
    const half* __restrict__ src,
    const half* __restrict__ w_hr1,
    const float* __restrict__ bias,
    int n,
    int out_h,
    int out_w,
    int full_h,
    int full_w) {
    constexpr int TILE_H = 4;
    constexpr int TILE_W = 16;
    constexpr int SMEM_W = TILE_W + 2; // 18
    constexpr int SMEM_PIX = (TILE_H + 2) * SMEM_W; // 108

    __shared__ struct {
        half x[SMEM_PIX * 64]; // 13,824 B
        half w[9 * 4 * 128];   // 9,216 B (also staged for 3x64 scalar outputs in epilogue)
    } smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx0 = blockIdx.x * TILE_W;
    const int by0 = blockIdx.y * TILE_H;
    const int batch = blockIdx.z;
    if (batch >= n) return;

    const half* src_batch = src + size_t(batch) * full_h * full_w * 64;
    for (int idx = tid; idx < SMEM_PIX * 8; idx += 128) {
        const int pix = idx >> 3;
        const int sy = pix / SMEM_W;
        const int sx = pix - sy * SMEM_W;
        const int k8 = idx & 7;
        const int gy = by0 + sy - 1;
        const int gx = bx0 + sx - 1;
        const bool valid = (gy >= 0 && gy < full_h && gx >= 0 && gx < full_w);
        const half* gptr =
            valid ? (src_batch + (size_t(gy) * full_w + gx) * 64 + k8 * 8) : src_batch;
        half* sptr = &smem.x[pix * 64 + (k8 ^ (pix & 7)) * 8];
        copy_async(sptr, gptr, valid);
    }
    for (int idx = tid; idx < (9 * 4 * 128) / 8; idx += 128) {
        copy_async_always(&smem.w[idx * 8], w_hr1 + idx * 8);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    Accumulator<false> acc;
    const int m = lane & 15;

#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
#pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int tap = ky * 3 + kx;
            const int pix_a = (warp_id + ky) * SMEM_W + (m + kx);
#pragma unroll
            for (int ko = 0; ko < 4; ++ko) {
                const int k8 = ko * 2 + (lane >> 4);
                unsigned a[4];
                load_matrix_x4(a, &smem.x[pix_a * 64 + (k8 ^ (pix_a & 7)) * 8]);
                unsigned b[2];
                load_matrix_x2(
                    b,
                    &smem.w[(tap * 4 + ko) * 128 + swizzle16(lane & 7, (lane >> 3) & 1)]);
                acc.mma(a, b[0], b[1]);
            }
        }
    }

    __syncthreads();
    T* smem_out = reinterpret_cast<T*>(&smem.w[0]);
    const float b0 = bias != nullptr ? bias[0] : 0.f;
    const float b1 = bias != nullptr ? bias[1] : 0.f;
    const float b2 = bias != nullptr ? bias[2] : 0.f;
    const int t = lane & 3;

#pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
        const int col = (lane >> 2) + 8 * half_row;
        const int local_pix = warp_id * 16 + col;
        if (t == 0) {
            const float2 rg = acc.pair(half_row);
            if constexpr (sizeof(T) == 2) {
                smem_out[0 * 64 + local_pix] = __float2half_rn(rg.x + b0);
                smem_out[1 * 64 + local_pix] = __float2half_rn(rg.y + b1);
            } else {
                smem_out[0 * 64 + local_pix] = rg.x + b0;
                smem_out[1 * 64 + local_pix] = rg.y + b1;
            }
        } else if (t == 1) {
            const float2 bv = acc.pair(half_row);
            if constexpr (sizeof(T) == 2) {
                smem_out[2 * 64 + local_pix] = __float2half_rn(bv.x + b2);
            } else {
                smem_out[2 * 64 + local_pix] = bv.x + b2;
            }
        }
    }
    __syncthreads();

    const size_t hw_out = size_t(out_h) * out_w;
    T* out_batch = out + size_t(batch) * 3 * hw_out;
    for (int idx = tid; idx < 3 * 64; idx += 128) {
        const int c = idx >> 6;
        const int local_pix = idx & 63;
        const int ly = local_pix >> 4;
        const int lx = local_pix & 15;
        const int gy = by0 + ly;
        const int gx = bx0 + lx;
        if (gy < out_h && gx < out_w) {
            out_batch[size_t(c) * hw_out + size_t(gy) * out_w + gx] = smem_out[idx];
        }
    }
}

extern "C" __global__ void hr_conv1_unpack_f16(
    half* __restrict__ out,
    const half* __restrict__ src,
    const half* __restrict__ w_hr1,
    const float* __restrict__ bias,
    int n,
    int out_h,
    int out_w,
    int full_h,
    int full_w) {
    hr_conv1_unpack_impl<half>(out, src, w_hr1, bias, n, out_h, out_w, full_h, full_w);
}

extern "C" __global__ void hr_conv1_unpack_f32(
    float* __restrict__ out,
    const half* __restrict__ src,
    const half* __restrict__ w_hr1,
    const float* __restrict__ bias,
    int n,
    int out_h,
    int out_w,
    int full_h,
    int full_w) {
    hr_conv1_unpack_impl<float>(out, src, w_hr1, bias, n, out_h, out_w, full_h, full_w);
}
