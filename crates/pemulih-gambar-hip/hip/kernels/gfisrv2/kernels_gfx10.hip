// GFISRv2 scalar/non-matmul HIP kernels for gfx10 and PGRT_HIP_VARIANT=no-matmul.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "common.hpp"
#include "../../common/non_matmul.hpp"

extern "C" __global__ void __launch_bounds__(256) gfisrv2_conv3(half *output, const half *input, const half *weight, int h, int w,
                                          int cin, int cout, int batch) {
    pgrt_non_matmul::convolve_halo(output, input, weight, h, w, batch, cin, cin, cout, cout, 0, 3, 3);
}

extern "C" __global__ void __launch_bounds__(256) gfisrv2_conv3_w(half *output, const half *input, const half *weight, int h, int w,
                                            int cin, int cout, int batch) {
    pgrt_non_matmul::convolve_halo_w64(output, input, weight, h, w, batch, cin, cin, cout, cout, 0, 3, 3);
}

extern "C" __global__ void __launch_bounds__(256) gfisrv2_conv3_n16(half *output, const half *input, const half *weight, int h, int w,
                                              int cin, int cout, int batch) {
    pgrt_non_matmul::convolve_halo_n16(output, input, weight, h, w, batch, cin, cin, cout, cout, 0, 3, 3);
}

extern "C" __global__ void __launch_bounds__(256) gfisrv2_spectral_proj_unpack_f16(float2 *spectrum, const half *in, const half *weight,
                                                             const float *bias, int bins, int tiles_per_image,
                                                             int batch) {
    (void)tiles_per_image;
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(batch) * bins * 30;
    if (idx >= total)
        return;
    const int kpair = static_cast<int>(idx % 30);
    const long long pixel = idx / 30;
    const int image = static_cast<int>(pixel / bins);
    const int bin = static_cast<int>(pixel % bins);
    const half2 *inp = reinterpret_cast<const half2 *>(in + pixel * 64);
    float re = 0.0f, im = 0.0f;
#pragma unroll
    for (int which = 0; which < 2; ++which) {
        const int oc = 2 * kpair + which;
        const half2 *row = reinterpret_cast<const half2 *>(weight + static_cast<long long>(oc) * 64);
        float acc = 0.0f;
#pragma unroll 4
        for (int k = 0; k < 30; ++k)
            acc = amd_mixed_dot(row[k], inp[k], acc, false);
        const float v = gfisrv2::gelu(acc + bias[oc]);
        if (which == 0)
            re = v;
        else
            im = v;
    }
    spectrum[(static_cast<long long>(image) * 30 + kpair) * bins + bin] = make_float2(re, im);
}

#include "../../tiling/kernels.hip"
#include "fp32.hip"
