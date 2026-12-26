#pragma once

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Exact same layout as Push in ../common/math.h (128 bytes).
struct Push {
    int4 offsets;
    int4 channels;
    int4 weights;
    int output_offset;
    int output_channels;
    int h;
    int w;
    int batch;
    int kind;
    int input_h;
    int input_w;
    int kernel_size;
    int channel_offset;
    int mixed;
    int scratch;
    int4 more[2];
};

inline float round_binary16(float value) {
    uint bits = as_type<uint>(value);
    uint sign_bit = bits & 0x80000000u;
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) return value;
    if (magnitude < 0x38800000u) {
        float subnormal = rint(as_type<float>(magnitude) * 16777216.0f) * (1.0f / 16777216.0f);
        return as_type<float>(sign_bit | as_type<uint>(subnormal));
    }
    magnitude = (magnitude + 0xfffu + ((magnitude >> 13) & 1u)) & 0xffffe000u;
    return as_type<float>(sign_bit | (magnitude >= 0x47800000u ? 0x7f800000u : magnitude));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + fast::exp(-x));
}

inline float mish_f(float x) {
    float e = fast::exp(-fabs(x));
    float square = e * e;
    float numerator = 2.0f * e + (x >= 0.0f ? 1.0f : square);
    return x * numerator / (numerator + (x >= 0.0f ? 2.0f * square : 2.0f));
}

inline float load_bias_f32(device const uint* packed, int byte_offset, int col) {
    return as_type<float>(packed[(byte_offset >> 2) + col]);
}

inline float load_bias_f16(device const uint* packed, int byte_offset, int col) {
    uint word = packed[(byte_offset >> 2) + (col >> 1)];
    half2 h = as_type<half2>(word);
    return float((col & 1) == 0 ? h.x : h.y);
}
