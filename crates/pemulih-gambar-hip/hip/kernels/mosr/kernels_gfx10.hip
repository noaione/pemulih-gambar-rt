// MoSR scalar/non-matmul HIP kernels for gfx10 and PGRT_HIP_VARIANT=no-matmul.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "common.hpp"
#include "../../common/non_matmul.hpp"

#define MOSR_CONV(N)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256) mosr_conv_##N(half *output, const half *input, const half *weight,       \
                                             int h, int w, int batch, int in_stride, int cin, int cout, \
                                             int out_stride, int out_offset, int ksize) {               \
        pgrt_non_matmul::convolve_halo(output, input, weight, h, w, batch, in_stride, cin, cout,         \
                                       out_stride, out_offset, ksize, ksize);                           \
    }
MOSR_CONV(1)
MOSR_CONV(2)
MOSR_CONV(3)
MOSR_CONV(4)
#undef MOSR_CONV

#define MOSR_CONV_W(N)                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) mosr_conv_w_##N(half *output, const half *input, const half *weight,     \
                                               int h, int w, int batch, int in_stride, int cin, int cout, \
                                               int out_stride, int out_offset, int ksize) {             \
        pgrt_non_matmul::convolve_halo_w64(output, input, weight, h, w, batch, in_stride, cin, cout,     \
                                           out_stride, out_offset, ksize, ksize);                       \
    }
MOSR_CONV_W(1)
MOSR_CONV_W(2)
MOSR_CONV_W(3)
MOSR_CONV_W(4)
#undef MOSR_CONV_W

#include "../../tiling/kernels.hip"
#include "fp32.hip"
