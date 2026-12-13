#include "../common/schedule.glsl"

#ifdef HALF_STORAGE
#define ACT_VEC4 f16vec4
layout(set = 0, binding = 0, std430) buffer ActivationQuartets { f16vec4 quartets[]; };

vec4 load4(int index) { return vec4(quartets[index >> 2]); }

float loadScalar(int index) { return float(quartets[index >> 2][index & 3]); }

void store4(int index, vec4 v) { quartets[index >> 2] = f16vec4(v); }

void storeScalar(int index, float v) { quartets[index >> 2][index & 3] = float16_t(v); }

vec4 weight4(int byteOffset, int v4Idx) {
    int word = (byteOffset >> 2) + (v4Idx << 1);
    return vec4(unpackHalf2x16(packed[word]), unpackHalf2x16(packed[word + 1]));
}
#else
#define ACT_VEC4 vec4
vec4 load4(int index) { return vec4(data[index], data[index + 1], data[index + 2], data[index + 3]); }

float loadScalar(int index) { return data[index]; }

void store4(int index, vec4 v) {
    data[index] = v.x;
    data[index + 1] = v.y;
    data[index + 2] = v.z;
    data[index + 3] = v.w;
}

void storeScalar(int index, float v) { data[index] = v; }

vec4 weight4(int byteOffset, int v4Idx) {
    int base = (byteOffset >> 2) + (v4Idx << 2);
    return vec4(uintBitsToFloat(packed[base]), uintBitsToFloat(packed[base + 1]),
                uintBitsToFloat(packed[base + 2]), uintBitsToFloat(packed[base + 3]));
}
#endif

float paramF32(int byteOffset, int i) { return uintBitsToFloat(packed[(byteOffset >> 2) + i]); }

vec4 param4(int byteOffset, int c) {
    int base = (byteOffset >> 2) + c;
    return vec4(uintBitsToFloat(packed[base]), uintBitsToFloat(packed[base + 1]),
                uintBitsToFloat(packed[base + 2]), uintBitsToFloat(packed[base + 3]));
}

float mish1(float x) {
    float e = exp(-abs(x));
    float sq = e * e;
    bool nonNeg = x >= 0.0;
    float num = 2.0 * e + (nonNeg ? 1.0 : sq);
    return x * num / (num + (nonNeg ? 2.0 * sq : 2.0));
}

vec4 mish4(vec4 x) {
    vec4 e = exp(-abs(x));
    vec4 sq = e * e;
    bvec4 nonNeg = greaterThanEqual(x, vec4(0.0));
    vec4 num = 2.0 * e + mix(sq, vec4(1.0), nonNeg);
    return x * num / (num + mix(vec4(2.0), 2.0 * sq, nonNeg));
}

float sigmoid1(float x) { return 1.0 / (1.0 + exp(-x)); }
