#include "../common/schedule.glsl"

#ifdef HALF_STORAGE
#define ACT_VEC4 f16vec4
layout(set = 0, binding = 0, std430) buffer ActivationQuartets { f16vec4 quartets[]; };

vec4 load4(int index) { return vec4(quartets[index >> 2]); }

void store4(int index, vec4 v) { quartets[index >> 2] = f16vec4(v); }
#else
#define ACT_VEC4 vec4
vec4 load4(int index) { return vec4(data[index], data[index + 1], data[index + 2], data[index + 3]); }

void store4(int index, vec4 v) {
    data[index] = rounded(v.x);
    data[index + 1] = rounded(v.y);
    data[index + 2] = rounded(v.z);
    data[index + 3] = rounded(v.w);
}
#endif

float paramF32(int byteOffset, int i) { return uintBitsToFloat(packed[(byteOffset >> 2) + i]); }

vec4 param4(int byteOffset, int c) {
    int base = (byteOffset >> 2) + c;
    return vec4(uintBitsToFloat(packed[base]), uintBitsToFloat(packed[base + 1]),
                uintBitsToFloat(packed[base + 2]), uintBitsToFloat(packed[base + 3]));
}

// FP32 spectral tensors live in the arena as floats (aliased binding in HALF_STORAGE mode).
vec4 loadRgb4(int idx) { return vec4(rgb[idx], rgb[idx + 1], rgb[idx + 2], rgb[idx + 3]); }

void storeRgb4(int idx, vec4 v) {
    rgb[idx] = v.x;
    rgb[idx + 1] = v.y;
    rgb[idx + 2] = v.z;
    rgb[idx + 3] = v.w;
}

vec4 silu4(vec4 x) { return x / (vec4(1.0) + exp(-x)); }
