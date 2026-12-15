#pragma once

#include <cuda_fp16.h>
#include "../../common/tensor_core.cuh"

enum EsrganWinoOp {
    WINO_OP_LEAKY = 0,
    WINO_OP_RDB_RESIDUAL = 1,
    WINO_OP_RRDB_RESIDUAL = 2,
    WINO_OP_BODY_SHORTCUT = 3,
};

template<int TILE_TH, int TILE_TW, int COUT, int OP_KIND, bool NEAREST2X, bool HALF_ACCUM>
__device__ void winograd_f2x2_3x3_device(half* dst, const half* src, const half* winograd_w, const float* bias,
                                         half* aux0, int n, int h, int w, int cin, int src_stride, int dst_stride,
                                         int dst_offset, int aux_stride) {
    constexpr int M_TILES = TILE_TH * TILE_TW;
    constexpr int IN_H = 2 * TILE_TH + 2;
    constexpr int IN_W = 2 * TILE_TW + 2;
    constexpr int IN_PIX = IN_H * IN_W;
    constexpr int V_SLICE = M_TILES * 16;
    constexpr int U_SLICE = COUT * 16;
    constexpr int N_GROUPS = (COUT == 64 && TILE_TW == 8) ? 2 : 1;

    struct SharedStorage {
        alignas(16) half x_smem[2][IN_PIX * 16];
        alignas(16) half v_smem[16][V_SLICE];
        alignas(16) half u_smem[2][4][U_SLICE];
    };
    __shared__ SharedStorage smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int bx = int(blockIdx.x) * (2 * TILE_TW);
    const int by = int(blockIdx.y) * (2 * TILE_TH);
    const int batch = int(blockIdx.z);
    if (batch >= n) return;

    const int m_base = (TILE_TW == 8) ? ((warp >> 2) * 16) : 0;
    const int n_base = (TILE_TW == 8) ? ((warp & 3) * (8 * N_GROUPS)) : (warp * 8);

    const int in_h = NEAREST2X ? (h >> 1) : h;
    const int in_w = NEAREST2X ? (w >> 1) : w;

    auto load_x_async = [&](int buf, int k_base) {
        constexpr int total_chunks = IN_PIX * 2;
        for (int i = tid; i < total_chunks; i += 256) {
            const int pix = i >> 1;
            const int chunk = i & 1;
            const int ly = pix / IN_W;
            const int lx = pix - ly * IN_W;
            const int gy = by - 1 + ly;
            const int gx = bx - 1 + lx;
            const bool valid = (unsigned(gy) < unsigned(h)) && (unsigned(gx) < unsigned(w));
            const int sy = NEAREST2X ? (gy >> 1) : gy;
            const int sx = NEAREST2X ? (gx >> 1) : gx;
            const half* ptr = valid
                ? (src + ((size_t(batch) * in_h + sy) * in_w + sx) * src_stride + k_base + chunk * 8)
                : src;
            copy_async(smem.x_smem[buf] + i * 8, ptr, valid);
        }
    };

    auto load_u_sync = [&](int buf, int k_outer, int fg) {
        constexpr int total_chunks = 4 * COUT * 2;
        const int f_base = fg * 4;
        for (int i = tid; i < total_chunks; i += 256) {
            const int df = i / (COUT * 2);
            const int rem = i - df * (COUT * 2);
            const int o = rem >> 1;
            const int chunk = rem & 1;
            const half* gptr =
                winograd_w + (((size_t(k_outer) * 16 + (f_base + df)) * COUT + o) * 16 + chunk * 8);
            *reinterpret_cast<uint4*>(smem.u_smem[buf][df] + swizzle16(o, chunk)) =
                *reinterpret_cast<const uint4*>(gptr);
        }
    };

    auto transform_x = [&](int buf) {
        constexpr int items = M_TILES * 8;
        if (tid < items) {
            const int tile = tid >> 3;
            const int k2 = tid & 7;
            const int ty = tile / TILE_TW;
            const int tx = tile - ty * TILE_TW;
            const int y0 = ty * 2;
            const int x0 = tx * 2;
            const int chunk = k2 >> 2;
            const int k_off = (k2 & 3) * 2;

            float2 d[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int pix = (y0 + r) * IN_W + (x0 + c);
                    const half2 hv = *reinterpret_cast<const half2*>(smem.x_smem[buf] + pix * 16 + k2 * 2);
                    d[r][c] = __half22float2(hv);
                }
            }

            float2 tmp[4][4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                tmp[0][c] = make_float2(d[0][c].x - d[2][c].x, d[0][c].y - d[2][c].y);
                tmp[1][c] = make_float2(d[1][c].x + d[2][c].x, d[1][c].y + d[2][c].y);
                tmp[2][c] = make_float2(d[2][c].x - d[1][c].x, d[2][c].y - d[1][c].y);
                tmp[3][c] = make_float2(d[1][c].x - d[3][c].x, d[1][c].y - d[3][c].y);
            }

            const int v_col = swizzle16(tile, chunk) + k_off;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const half2 v0 = __floats2half2_rn(tmp[r][0].x - tmp[r][2].x, tmp[r][0].y - tmp[r][2].y);
                const half2 v1 = __floats2half2_rn(tmp[r][1].x + tmp[r][2].x, tmp[r][1].y + tmp[r][2].y);
                const half2 v2 = __floats2half2_rn(tmp[r][2].x - tmp[r][1].x, tmp[r][2].y - tmp[r][1].y);
                const half2 v3 = __floats2half2_rn(tmp[r][1].x - tmp[r][3].x, tmp[r][1].y - tmp[r][3].y);
                *reinterpret_cast<half2*>(smem.v_smem[r * 4 + 0] + v_col) = v0;
                *reinterpret_cast<half2*>(smem.v_smem[r * 4 + 1] + v_col) = v1;
                *reinterpret_cast<half2*>(smem.v_smem[r * 4 + 2] + v_col) = v2;
                *reinterpret_cast<half2*>(smem.v_smem[r * 4 + 3] + v_col) = v3;
            }
        }
    };

    Accumulator<HALF_ACCUM> acc[16][N_GROUPS];

    load_x_async(0, 0);
    cp_async_commit();
    load_u_sync(0, 0, 0);
    cp_async_wait<0>();
    __syncthreads();
    transform_x(0);
    __syncthreads();

    int x_buf = 0;
    int u_buf = 0;
    const int k_chunks = cin >> 4;
    for (int k_outer = 0; k_outer < k_chunks; ++k_outer) {
        const bool next_x = (k_outer + 1 < k_chunks);
        if (next_x) {
            load_x_async(x_buf ^ 1, (k_outer + 1) * 16);
            cp_async_commit();
        }
#pragma unroll
        for (int fg = 0; fg < 4; ++fg) {
            const int f_base = fg * 4;
#pragma unroll
            for (int df = 0; df < 4; ++df) {
                const int f = f_base + df;
                unsigned a[4];
                load_matrix_x4(a, smem.v_smem[f] + swizzle16(m_base + (lane & 15), lane >> 4));
#pragma unroll
                for (int g = 0; g < N_GROUPS; ++g) {
                    unsigned b[2];
                    load_matrix_x2(
                        b, smem.u_smem[u_buf][df] + swizzle16(n_base + g * 8 + (lane & 7), (lane >> 3) & 1));
                    acc[f][g].mma(a, b[0], b[1]);
                }
            }
            const int next_u_buf = u_buf ^ 1;
            if (fg + 1 < 4) {
                load_u_sync(next_u_buf, k_outer, fg + 1);
                __syncthreads();
            } else if (next_x) {
                load_u_sync(next_u_buf, k_outer + 1, 0);
                cp_async_wait<0>();
                __syncthreads();
            }
            u_buf = next_u_buf;
        }
        if (next_x) {
            x_buf ^= 1;
            transform_x(x_buf);
            __syncthreads();
        }
    }

#pragma unroll
    for (int g = 0; g < N_GROUPS; ++g) {
        const int out_c = n_base + g * 8 + (lane & 3) * 2;
        const float2 b_pair =
            (bias != nullptr) ? *reinterpret_cast<const float2*>(bias + out_c) : make_float2(0.f, 0.f);

#pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row) {
            const int tile = m_base + (lane >> 2) + 8 * half_row;
            const int ty = tile / TILE_TW;
            const int tx = tile - ty * TILE_TW;
            const int py0 = by + ty * 2;
            const int px0 = bx + tx * 2;

            float2 t0[4], t1[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 m0 = acc[0 * 4 + c][g].pair(half_row);
                const float2 m1 = acc[1 * 4 + c][g].pair(half_row);
                const float2 m2 = acc[2 * 4 + c][g].pair(half_row);
                const float2 m3 = acc[3 * 4 + c][g].pair(half_row);
                t0[c] = make_float2(m0.x + m1.x + m2.x, m0.y + m1.y + m2.y);
                t1[c] = make_float2(m1.x - m2.x - m3.x, m1.y - m2.y - m3.y);
            }

            const float2 y[2][2] = {
                {
                    make_float2(t0[0].x + t0[1].x + t0[2].x, t0[0].y + t0[1].y + t0[2].y),
                    make_float2(t0[1].x - t0[2].x - t0[3].x, t0[1].y - t0[2].y - t0[3].y),
                },
                {
                    make_float2(t1[0].x + t1[1].x + t1[2].x, t1[0].y + t1[1].y + t1[2].y),
                    make_float2(t1[1].x - t1[2].x - t1[3].x, t1[1].y - t1[2].y - t1[3].y),
                },
            };

#pragma unroll
            for (int dy = 0; dy < 2; ++dy) {
                const int py = py0 + dy;
                if (py >= h) continue;
#pragma unroll
                for (int dx = 0; dx < 2; ++dx) {
                    const int px = px0 + dx;
                    if (px >= w) continue;
                    const size_t pix = (size_t(batch) * h + py) * w + px;
                    const float v0 = y[dy][dx].x + b_pair.x;
                    const float v1 = y[dy][dx].y + b_pair.y;
                    if constexpr (OP_KIND == WINO_OP_LEAKY) {
                        const float l0 = v0 >= 0.0f ? v0 : 0.2f * v0;
                        const float l1 = v1 >= 0.0f ? v1 : 0.2f * v1;
                        *reinterpret_cast<half2*>(dst + pix * dst_stride + dst_offset + out_c) =
                            __floats2half2_rn(l0, l1);
                    } else if constexpr (OP_KIND == WINO_OP_RDB_RESIDUAL) {
                        const float2 rx =
                            __half22float2(*reinterpret_cast<const half2*>(src + pix * src_stride + out_c));
                        const half2 out_h2 = __floats2half2_rn(fmaf(0.2f, v0, rx.x), fmaf(0.2f, v1, rx.y));
                        *reinterpret_cast<half2*>(aux0 + pix * aux_stride + out_c) = out_h2;
                        if (dst != nullptr) {
                            *reinterpret_cast<half2*>(dst + pix * dst_stride + out_c) = out_h2;
                        }
                    } else if constexpr (OP_KIND == WINO_OP_RRDB_RESIDUAL) {
                        const float2 rx =
                            __half22float2(*reinterpret_cast<const half2*>(src + pix * src_stride + out_c));
                        const float2 rrx =
                            __half22float2(*reinterpret_cast<const half2*>(aux0 + pix * aux_stride + out_c));
                        const float rdb0 = fmaf(0.2f, v0, rx.x);
                        const float rdb1 = fmaf(0.2f, v1, rx.y);
                        const half2 out_h2 = __floats2half2_rn(fmaf(0.2f, rdb0, rrx.x), fmaf(0.2f, rdb1, rrx.y));
                        *reinterpret_cast<half2*>(aux0 + pix * aux_stride + out_c) = out_h2;
                        if (dst != nullptr) {
                            *reinterpret_cast<half2*>(dst + pix * dst_stride + out_c) = out_h2;
                        }
                    } else if constexpr (OP_KIND == WINO_OP_BODY_SHORTCUT) {
                        const float2 f =
                            __half22float2(*reinterpret_cast<const half2*>(aux0 + pix * aux_stride + out_c));
                        *reinterpret_cast<half2*>(dst + pix * dst_stride + dst_offset + out_c) =
                            __floats2half2_rn(f.x + v0, f.y + v1);
                    }
                }
            }
        }
    }
}

extern "C" __global__ void winograd_f2x2_leaky_32(half* dst, const half* src, const half* wino_w, const float* bias,
                                                  half* aux0, int n, int h, int w, int cin, int src_stride,
                                                  int dst_stride, int dst_offset, int aux_stride) {
    winograd_f2x2_3x3_device<4, 8, 32, WINO_OP_LEAKY, false, true>(dst, src, wino_w, bias, aux0, n, h, w, cin,
                                                                   src_stride, dst_stride, dst_offset, aux_stride);
}

extern "C" __global__ void winograd_f2x2_rdb_res_64(half* dst, const half* src, const half* wino_w, const float* bias,
                                                    half* aux0, int n, int h, int w, int cin, int src_stride,
                                                    int dst_stride, int dst_offset, int aux_stride) {
    winograd_f2x2_3x3_device<4, 8, 64, WINO_OP_RDB_RESIDUAL, false, true>(
        dst, src, wino_w, bias, aux0, n, h, w, cin, src_stride, dst_stride, dst_offset, aux_stride);
}

extern "C" __global__ void winograd_f2x2_rrdb_res_64(half* dst, const half* src, const half* wino_w, const float* bias,
                                                     half* aux0, int n, int h, int w, int cin, int src_stride,
                                                     int dst_stride, int dst_offset, int aux_stride) {
    winograd_f2x2_3x3_device<4, 8, 64, WINO_OP_RRDB_RESIDUAL, false, true>(
        dst, src, wino_w, bias, aux0, n, h, w, cin, src_stride, dst_stride, dst_offset, aux_stride);
}

extern "C" __global__ void winograd_f2x2_body_64(half* dst, const half* src, const half* wino_w, const float* bias,
                                                 half* aux0, int n, int h, int w, int cin, int src_stride,
                                                 int dst_stride, int dst_offset, int aux_stride) {
    winograd_f2x2_3x3_device<4, 8, 64, WINO_OP_BODY_SHORTCUT, false, true>(
        dst, src, wino_w, bias, aux0, n, h, w, cin, src_stride, dst_stride, dst_offset, aux_stride);
}

extern "C" __global__ void winograd_f2x2_leaky_64(half* dst, const half* src, const half* wino_w, const float* bias,
                                                  half* aux0, int n, int h, int w, int cin, int src_stride,
                                                  int dst_stride, int dst_offset, int aux_stride) {
    winograd_f2x2_3x3_device<4, 8, 64, WINO_OP_LEAKY, false, true>(dst, src, wino_w, bias, aux0, n, h, w, cin,
                                                                   src_stride, dst_stride, dst_offset, aux_stride);
}

extern "C" __global__ void winograd_f2x2_upconv_64(half* dst, const half* src, const half* wino_w, const float* bias,
                                                   half* aux0, int n, int h, int w, int cin, int src_stride,
                                                   int dst_stride, int dst_offset, int aux_stride) {
    winograd_f2x2_3x3_device<4, 8, 64, WINO_OP_LEAKY, true, true>(dst, src, wino_w, bias, aux0, n, h, w, cin,
                                                                  src_stride, dst_stride, dst_offset, aux_stride);
}
