#pragma once

#include "../common/math.h"

// Buffer layout across all GateRV3 kernels:
//   buffer(0): activation arena (T = float or half)
//   buffer(1): packed weights (uint*, FP16 or FP32)
//   buffer(2): auxiliary input FP32 buffer (input RGB for Pack / Rgb)
//   buffer(3): auxiliary output FP32 buffer (output RGB for Rgb, FP32 partials for MeanProject)
//   buffer(4): Push constants
