// Four-channel access to NHWC activations in either storage precision, and FP32 parameters.
#include "schedule.glsl"

#ifdef HALF_STORAGE
layout(set = 0, binding = 0, std430) buffer ActivationQuartets { f16vec4 quartets[]; };
vec4 load4(int index) { return vec4(quartets[index >> 2]); }
void store4(int index, vec4 v) { quartets[index >> 2] = f16vec4(v); }
#else
layout(set = 0, binding = 0, std430) buffer ActivationQuartets { vec4 quartets[]; };
vec4 load4(int index) { return quartets[index >> 2]; }
void store4(int index, vec4 v) { quartets[index >> 2] = v; }
#endif

float paramF32(int byteOffset, int i) { return uintBitsToFloat(packed[(byteOffset >> 2) + i]); }

vec4 silu4(vec4 x) { return x / (1.0 + exp(-x)); }

// Exact (erf) GELU. The erfc approximation is from Numerical Recipes, with a relative error of 1.2e-7.
vec4 gelu4(vec4 x) {
    vec4 z = abs(x) * 0.70710678118;
    vec4 t = 1.0 / (1.0 + 0.5 * z);
    vec4 p = t * (-0.82215223 + t * 0.17087277);
    p = t * (-1.13520398 + t * (1.48851587 + p));
    p = t * (-0.18628806 + t * (0.27886807 + p));
    p = t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + p)));
    vec4 tail = 0.5 * t * exp(-z * z - 1.26551223 + p);
    return mix(x * (1.0 - tail), x * tail, lessThan(x, vec4(0)));
}
