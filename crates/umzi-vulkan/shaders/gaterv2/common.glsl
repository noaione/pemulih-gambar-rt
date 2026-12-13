#include "../common/schedule.glsl"

#ifdef HALF_STORAGE
layout(set = 0, binding = 0, std430) buffer ActivationQuartets { f16vec4 quartets[]; };

vec4 load4(int index) { return vec4(quartets[index / 4]); }

void store4(int index, vec4 v) { quartets[index / 4] = f16vec4(v); }
#else
vec4 load4(int index) { return vec4(data[index], data[index + 1], data[index + 2], data[index + 3]); }

void store4(int index, vec4 v) {
    data[index] = v.x;
    data[index + 1] = v.y;
    data[index + 2] = v.z;
    data[index + 3] = v.w;
}
#endif

float paramF32(int byteOffset, int i) { return uintBitsToFloat(packed[(byteOffset >> 2) + i]); }

vec4 param4(int byteOffset, int c) {
    int base = (byteOffset >> 2) + c;
    return vec4(uintBitsToFloat(packed[base]), uintBitsToFloat(packed[base + 1]),
                uintBitsToFloat(packed[base + 2]), uintBitsToFloat(packed[base + 3]));
}
