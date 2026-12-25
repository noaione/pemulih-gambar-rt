#pragma once

#include <metal_stdlib>
using namespace metal;

// Exact same layout as Push in pemulih-gambar-rt/src/kernels/vulkan/nhwc.rs (128 bytes).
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

// Exact same field order as TileGrid in tiling.rs and tiling.comp (27 ints).
struct TileGrid {
    int width, height, input_channels, output_channels;
    int tile_h, tile_w, batch, overlap, context, scale, step_x, step_y, columns, rows;
    int background, input_half, output_half, raw;
    int row, column, page_rows, page_columns, replicate, strip_height, centered, flush_edges, even;
};

struct Record {
    TileGrid grid;
    int a[13];
};

// Keep the binary16 rounding boundary explicit.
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
    return 1.0f / (1.0f + precise::exp(-x));
}

inline float mish_f(float x) {
    float e = precise::exp(-fabs(x));
    float square = e * e;
    float numerator = 2.0f * e + (x >= 0.0f ? 1.0f : square);
    return x * numerator / (numerator + (x >= 0.0f ? 2.0f * square : 2.0f));
}

inline float4 mish4(float4 v) {
    return float4(mish_f(v.x), mish_f(v.y), mish_f(v.z), mish_f(v.w));
}

inline float4 sigmoid4(float4 v) {
    return float4(sigmoid_f(v.x), sigmoid_f(v.y), sigmoid_f(v.z), sigmoid_f(v.w));
}

// Reflect padding that falls back to edge replication when the pad exceeds the image.
inline int pad_index(int i, int size, int padded) {
    if (i < size) return i;
    return padded - size < size ? 2 * size - 2 - i : size - 1;
}

inline float param_f32(device const uint* packed, int byte_offset, int i) {
    return as_type<float>(packed[(byte_offset >> 2) + i]);
}

inline float param_f16(device const uint* packed, int byte_offset, int i) {
    uint word = packed[(byte_offset >> 2) + (i >> 1)];
    half2 h = as_type<half2>(word);
    return float((i & 1) == 0 ? h.x : h.y);
}

template <bool FloatWeights>
inline float param(device const uint* packed, int byte_offset, int i) {
    if (byte_offset < 0) return 0.0f;
    if constexpr (FloatWeights) {
        return param_f32(packed, byte_offset, i);
    } else {
        return param_f16(packed, byte_offset, i);
    }
}

template <bool FloatWeights>
inline float4 param4(device const uint* packed, int byte_offset, int c) {
    if (byte_offset < 0) return float4(0.0f);
    if constexpr (FloatWeights) {
        int base = (byte_offset >> 2) + c;
        return float4(
            as_type<float>(packed[base]),
            as_type<float>(packed[base + 1]),
            as_type<float>(packed[base + 2]),
            as_type<float>(packed[base + 3])
        );
    } else {
        int base = (byte_offset >> 2) + (c >> 1);
        half2 lo = as_type<half2>(packed[base]);
        half2 hi = as_type<half2>(packed[base + 1]);
        return float4(float(lo.x), float(lo.y), float(hi.x), float(hi.y));
    }
}

inline float rounded_if_mixed(float v, int mixed) {
    return mixed == 0 ? v : round_binary16(v);
}

template <typename T>
inline float load_act(device const T* data, int index) {
    return float(data[index]);
}

template <typename T>
inline void store_act(device T* data, int index, float v, int mixed) {
    if constexpr (is_same_v<T, half>) {
        data[index] = half(v);
    } else {
        data[index] = rounded_if_mixed(v, mixed);
    }
}

template <typename T>
inline float4 load4(device const T* data, int index) {
    return float4(
        float(data[index]),
        float(data[index + 1]),
        float(data[index + 2]),
        float(data[index + 3])
    );
}

template <typename T>
inline void store4(device T* data, int index, float4 v, int mixed) {
    if constexpr (is_same_v<T, half>) {
        data[index] = half(v.x);
        data[index + 1] = half(v.y);
        data[index + 2] = half(v.z);
        data[index + 3] = half(v.w);
    } else {
        data[index] = rounded_if_mixed(v.x, mixed);
        data[index + 1] = rounded_if_mixed(v.y, mixed);
        data[index + 2] = rounded_if_mixed(v.z, mixed);
        data[index + 3] = rounded_if_mixed(v.w, mixed);
    }
}

template <typename T>
inline float4 stored4(float4 v, int mixed) {
    if constexpr (is_same_v<T, half>) {
        return float4(half4(v));
    } else {
        return float4(
            rounded_if_mixed(v.x, mixed),
            rounded_if_mixed(v.y, mixed),
            rounded_if_mixed(v.z, mixed),
            rounded_if_mixed(v.w, mixed)
        );
    }
}
