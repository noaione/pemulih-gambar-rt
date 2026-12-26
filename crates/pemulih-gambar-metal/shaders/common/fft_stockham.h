#pragma once

#include "math.h"

// Shared Stockham radix-2/3/4/8/generic-r FFT engine over ping-pong threadgroup memory
// `s_fft[2][528]` where each float4 packs 2 complex numbers: .xy = re[0..1], .zw = im[0..1].
// Reused by FFT-based model kernels (FiGSR, GFISRv2).

constant float FFT_TWO_PI = 6.283185307179586f;
constant float FFT_INV_SQRT2 = 0.7071067811865475f;
constant float FFT_SIN_PI3 = 0.8660254037844386f;

static inline float4 fft_cmul(float4 v, float2 w) {
    return float4(
        fma(v.xy, float2(w.x), -v.zw * w.y),
        fma(v.xy, float2(w.y), v.zw * w.x)
    );
}

static inline float4 fft_mul_dir_i(float4 v, float dir) {
    return float4(-v.zw * dir, v.xy * dir);
}

static inline int fft_run_stockham(
    threadgroup float4 s_fft[2][528],
    int tid,
    int N,
    int cols,
    int packed_factors,
    float dir
) {
    int m = 1;
    int in_buf = 0;
    for (int st = 0; st < 4; ++st) {
        int r = (packed_factors >> (st * 8)) & 255;
        if (r <= 1) break;
        int L = N / (m * r);
        int B = L * m;
        int out_buf = 1 - in_buf;

        for (int idx = tid; idx < B * cols; idx += 128) {
            int col = idx % cols;
            int b = idx / cols;
            int q = b / m;
            int j = b - q * m;
            int stride = L * m * cols;
            int in_base = (q * m + j) * cols + col;
            float2 tw_step = float2(1.0f, 0.0f);
            if (j != 0) {
                float angle_j = dir * FFT_TWO_PI * float(j) / float(r * m);
                tw_step = float2(cos(angle_j), sin(angle_j));
            }

            if (r == 2) {
                float4 a0 = s_fft[in_buf][in_base];
                float4 a1 = s_fft[in_buf][in_base + stride];
                if (j != 0) a1 = fft_cmul(a1, tw_step);
                s_fft[out_buf][(q * 2 * m + j) * cols + col] = a0 + a1;
                s_fft[out_buf][((q * 2 + 1) * m + j) * cols + col] = a0 - a1;
            } else if (r == 3) {
                float4 a0 = s_fft[in_buf][in_base];
                float4 a1 = s_fft[in_buf][in_base + stride];
                float4 a2 = s_fft[in_buf][in_base + 2 * stride];
                if (j != 0) {
                    a1 = fft_cmul(a1, tw_step);
                    float2 tw2 = float2(fma(tw_step.x, tw_step.x, -tw_step.y * tw_step.y), 2.0f * tw_step.x * tw_step.y);
                    a2 = fft_cmul(a2, tw2);
                }
                float4 t1 = a1 + a2;
                float4 m1 = a0 - 0.5f * t1;
                float4 m2 = fft_mul_dir_i(a1 - a2, dir) * FFT_SIN_PI3;
                s_fft[out_buf][(q * 3 * m + j) * cols + col] = a0 + t1;
                s_fft[out_buf][((q * 3 + 1) * m + j) * cols + col] = m1 + m2;
                s_fft[out_buf][((q * 3 + 2) * m + j) * cols + col] = m1 - m2;
            } else if (r == 4) {
                float4 a0 = s_fft[in_buf][in_base];
                float4 a1 = s_fft[in_buf][in_base + stride];
                float4 a2 = s_fft[in_buf][in_base + 2 * stride];
                float4 a3 = s_fft[in_buf][in_base + 3 * stride];
                if (j != 0) {
                    a1 = fft_cmul(a1, tw_step);
                    float2 tw2 = float2(fma(tw_step.x, tw_step.x, -tw_step.y * tw_step.y), 2.0f * tw_step.x * tw_step.y);
                    a2 = fft_cmul(a2, tw2);
                    float2 tw3 = float2(fma(tw2.x, tw_step.x, -tw2.y * tw_step.y), fma(tw2.x, tw_step.y, tw2.y * tw_step.x));
                    a3 = fft_cmul(a3, tw3);
                }
                float4 e0 = a0 + a2;
                float4 e1 = a0 - a2;
                float4 o0 = a1 + a3;
                float4 o1 = fft_mul_dir_i(a1 - a3, dir);
                s_fft[out_buf][(q * 4 * m + j) * cols + col] = e0 + o0;
                s_fft[out_buf][((q * 4 + 1) * m + j) * cols + col] = e1 + o1;
                s_fft[out_buf][((q * 4 + 2) * m + j) * cols + col] = e0 - o0;
                s_fft[out_buf][((q * 4 + 3) * m + j) * cols + col] = e1 - o1;
            } else if (r == 8) {
                float4 a0 = s_fft[in_buf][in_base];
                float4 a1 = s_fft[in_buf][in_base + stride];
                float4 a2 = s_fft[in_buf][in_base + 2 * stride];
                float4 a3 = s_fft[in_buf][in_base + 3 * stride];
                float4 a4 = s_fft[in_buf][in_base + 4 * stride];
                float4 a5 = s_fft[in_buf][in_base + 5 * stride];
                float4 a6 = s_fft[in_buf][in_base + 6 * stride];
                float4 a7 = s_fft[in_buf][in_base + 7 * stride];
                if (j != 0) {
                    float2 tw = tw_step;
                    a1 = fft_cmul(a1, tw);
                    tw = float2(fma(tw.x, tw_step.x, -tw.y * tw_step.y), fma(tw.x, tw_step.y, tw.y * tw_step.x));
                    a2 = fft_cmul(a2, tw);
                    tw = float2(fma(tw.x, tw_step.x, -tw.y * tw_step.y), fma(tw.x, tw_step.y, tw.y * tw_step.x));
                    a3 = fft_cmul(a3, tw);
                    tw = float2(fma(tw.x, tw_step.x, -tw.y * tw_step.y), fma(tw.x, tw_step.y, tw.y * tw_step.x));
                    a4 = fft_cmul(a4, tw);
                    tw = float2(fma(tw.x, tw_step.x, -tw.y * tw_step.y), fma(tw.x, tw_step.y, tw.y * tw_step.x));
                    a5 = fft_cmul(a5, tw);
                    tw = float2(fma(tw.x, tw_step.x, -tw.y * tw_step.y), fma(tw.x, tw_step.y, tw.y * tw_step.x));
                    a6 = fft_cmul(a6, tw);
                    tw = float2(fma(tw.x, tw_step.x, -tw.y * tw_step.y), fma(tw.x, tw_step.y, tw.y * tw_step.x));
                    a7 = fft_cmul(a7, tw);
                }
                float4 e0 = a0 + a4;
                float4 e1 = a0 - a4;
                float4 e2 = a2 + a6;
                float4 e3 = fft_mul_dir_i(a2 - a6, dir);
                float4 o0 = a1 + a5;
                float4 o1 = a1 - a5;
                float4 o2 = a3 + a7;
                float4 o3 = fft_mul_dir_i(a3 - a7, dir);
                float4 s0 = e0 + e2;
                float4 s1 = e1 + e3;
                float4 s2 = e0 - e2;
                float4 s3 = e1 - e3;
                float4 d0 = o0 + o2;
                float4 d1 = o1 + o3;
                float4 d2 = fft_mul_dir_i(o0 - o2, dir);
                float4 d3 = o1 - o3;
                float4 c1 = fft_cmul(d1, float2(FFT_INV_SQRT2, dir * FFT_INV_SQRT2));
                float4 c3 = fft_cmul(d3, float2(-FFT_INV_SQRT2, dir * FFT_INV_SQRT2));
                s_fft[out_buf][(q * 8 * m + j) * cols + col] = s0 + d0;
                s_fft[out_buf][((q * 8 + 4) * m + j) * cols + col] = s0 - d0;
                s_fft[out_buf][((q * 8 + 2) * m + j) * cols + col] = s2 + d2;
                s_fft[out_buf][((q * 8 + 6) * m + j) * cols + col] = s2 - d2;
                s_fft[out_buf][((q * 8 + 1) * m + j) * cols + col] = s1 + c1;
                s_fft[out_buf][((q * 8 + 5) * m + j) * cols + col] = s1 - c1;
                s_fft[out_buf][((q * 8 + 3) * m + j) * cols + col] = s3 + c3;
                s_fft[out_buf][((q * 8 + 7) * m + j) * cols + col] = s3 - c3;
            } else {
                float step_u = dir * FFT_TWO_PI / float(r);
                float2 d_wu = float2(cos(step_u), sin(step_u));
                float2 wu = float2(1.0f, 0.0f);
                for (int u = 0; u < r; ++u) {
                    float4 acc = s_fft[in_buf][in_base];
                    float2 d_w = float2(fma(wu.x, tw_step.x, -wu.y * tw_step.y), fma(wu.x, tw_step.y, wu.y * tw_step.x));
                    float2 w = d_w;
                    for (int p = 1; p < r; ++p) {
                        acc += fft_cmul(s_fft[in_buf][in_base + p * stride], w);
                        w = float2(fma(w.x, d_w.x, -w.y * d_w.y), fma(w.x, d_w.y, w.y * d_w.x));
                    }
                    s_fft[out_buf][((q * r + u) * m + j) * cols + col] = acc;
                    wu = float2(fma(wu.x, d_wu.x, -wu.y * d_wu.y), fma(wu.x, d_wu.y, wu.y * d_wu.x));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        in_buf = out_buf;
        m *= r;
    }
    return in_buf;
}
