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

// FP32 parameters start 16-byte aligned and are read in quads (c % 4 == 0).
layout(set = 0, binding = 1, std430) readonly buffer WeightQuads { vec4 packedQuads[]; };

vec4 param4(int byteOffset, int c) { return packedQuads[(byteOffset >> 4) + (c >> 2)]; }

// FP32 spectral tensors live in the arena as floats (aliased binding in HALF_STORAGE mode).
// Their float offsets are 16-byte aligned, so quads go through a vec4 view.
#ifdef HALF_STORAGE
layout(set = 0, binding = 2, std430) buffer PlanarRgbQuads { vec4 rgb4[]; };
#else
layout(set = 0, binding = 0, std430) buffer ActivationFloatQuads { vec4 rgb4[]; };
#endif

vec4 loadRgb4(int idx) { return rgb4[idx >> 2]; }

void storeRgb4(int idx, vec4 v) { rgb4[idx >> 2] = v; }

vec4 silu4(vec4 x) { return x / (vec4(1.0) + exp(-x)); }
