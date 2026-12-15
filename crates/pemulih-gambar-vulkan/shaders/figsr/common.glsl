#include "../common/schedule.glsl"

#ifdef HALF_STORAGE
#define ACT_VEC4 f16vec4
layout(set = 0, binding = 0, std430) buffer ActivationQuartets { f16vec4 quartets[]; };

vec4 load4(int index) { return vec4(quartets[index >> 2]); }

void store4(int index, vec4 v) { quartets[index >> 2] = f16vec4(v); }

vec4 weight4(int byteOffset, int v4Idx) {
    int word = (byteOffset >> 2) + (v4Idx << 1);
    return vec4(unpackHalf2x16(packed[word]), unpackHalf2x16(packed[word + 1]));
}
#else
#define ACT_VEC4 vec4
vec4 load4(int index) { return vec4(data[index], data[index + 1], data[index + 2], data[index + 3]); }

void store4(int index, vec4 v) {
    data[index] = v.x;
    data[index + 1] = v.y;
    data[index + 2] = v.z;
    data[index + 3] = v.w;
}

vec4 weight4(int byteOffset, int v4Idx) {
    int base = (byteOffset >> 2) + (v4Idx << 2);
    return vec4(uintBitsToFloat(packed[base]), uintBitsToFloat(packed[base + 1]),
                uintBitsToFloat(packed[base + 2]), uintBitsToFloat(packed[base + 3]));
}
#endif

float paramF32(int byteOffset, int i) { return uintBitsToFloat(packed[(byteOffset >> 2) + i]); }

float convBias(int byteOffset, int index) { return paramF32(byteOffset, index); }

vec4 param4(int byteOffset, int c) {
    int base = (byteOffset >> 2) + c;
    return vec4(uintBitsToFloat(packed[base]), uintBitsToFloat(packed[base + 1]),
                uintBitsToFloat(packed[base + 2]), uintBitsToFloat(packed[base + 3]));
}

vec4 convBias4(int byteOffset, int c) {
    return vec4(convBias(byteOffset, c), convBias(byteOffset, c + 1), convBias(byteOffset, c + 2),
                convBias(byteOffset, c + 3));
}
