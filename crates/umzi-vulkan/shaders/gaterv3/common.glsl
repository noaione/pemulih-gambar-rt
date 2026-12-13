#include "../common/schedule.glsl"

// GateRV3 parameters keep the schedule's layout: FP16, or FP32 at twice the offsets
// (FLOAT_WEIGHTS, FP32 sessions). The attention temperature and output gamma are FP32 in both.
#ifdef HALF_STORAGE
layout(set = 0, binding = 0, std430) buffer ActivationQuartets { f16vec4 quartets[]; };

vec4 load4(int index) { return vec4(quartets[index >> 2]); }

void store4(int index, vec4 v) { quartets[index >> 2] = f16vec4(v); }
#else
vec4 load4(int index) { return vec4(data[index], data[index + 1], data[index + 2], data[index + 3]); }

void store4(int index, vec4 v) {
    data[index] = rounded(v.x);
    data[index + 1] = rounded(v.y);
    data[index + 2] = rounded(v.z);
    data[index + 3] = rounded(v.w);
}
#endif

float paramF32(int byteOffset, int i) { return uintBitsToFloat(packed[(byteOffset >> 2) + i]); }

float param(int byteOffset, int i) {
    if (byteOffset < 0) return 0.0;
#ifdef FLOAT_WEIGHTS
    return paramF32(byteOffset, i);
#else
    return weight(byteOffset, i);
#endif
}

vec4 param4(int byteOffset, int c) {
    if (byteOffset < 0) return vec4(0.0);
#ifdef FLOAT_WEIGHTS
    int base = (byteOffset >> 2) + c;
    return vec4(uintBitsToFloat(packed[base]), uintBitsToFloat(packed[base + 1]),
                uintBitsToFloat(packed[base + 2]), uintBitsToFloat(packed[base + 3]));
#else
    int base = (byteOffset >> 2) + (c >> 1);
    return vec4(unpackHalf2x16(packed[base]), unpackHalf2x16(packed[base + 1]));
#endif
}

// Rounds a value the way storing it as an activation does.
vec4 stored4(vec4 v) {
#ifdef HALF_STORAGE
    return vec4(f16vec4(v));
#else
    return vec4(rounded(v.x), rounded(v.y), rounded(v.z), rounded(v.w));
#endif
}
vec4 mish4(vec4 v) { return vec4(mish(v.x), mish(v.y), mish(v.z), mish(v.w)); }
vec4 sigmoid4(vec4 x) { return vec4(sigmoid(x.x), sigmoid(x.y), sigmoid(x.z), sigmoid(x.w)); }
