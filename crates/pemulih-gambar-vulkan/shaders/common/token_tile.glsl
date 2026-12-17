// Fused kernels on one tile of 64 tokens with HEADS heads of 30 channels, each in 32 slots, on KHR
// cooperative matrices. Define HEADS, the tile's TILE_W x TILE_H, and optionally
// FULL_HALF_ACCUMULATION (FP16 sums) or FLOAT_RESIDUAL (an FP32 residual stream).
//
// Shared memory holds two FP16 tiles, A and B, as [16-channel plane][token][16 channels], so each matrix
// is contiguous and its loads have no bank conflicts. In a product, subgroup 2 * head + half computes
// 32 of the rows for the channels of one head. In work on single tokens, a subgroup has one token at a
// time, spread over its invocations as PAIRS pairs of channels each.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require
#pragma use_vulkan_memory_model
#define MORE_BUFFERS
#include "gelu.glsl"
#include "schedule.glsl"

// The compiler unrolls loops at the cost of registers. With up to 80 per invocation, NVIDIA GPUs run two
// six-head or three four-head workgroups per core, so the variants choose the loops that stay rolled.
#ifdef ROLL_PLANES
#define PLANE_LOOP [[dont_unroll]]
#else
#define PLANE_LOOP [[unroll]]
#endif
#ifdef ROLL_ROWS
#define ROW_LOOP [[dont_unroll]]
#else
#define ROW_LOOP [[unroll]]
#endif
#ifdef ROLL_STAGING
#define STAGE_LOOP [[dont_unroll]]
#else
#define STAGE_LOOP [[unroll]]
#endif
#ifdef ROLL_PARTS
#define PART_LOOP [[dont_unroll]]
#else
#define PART_LOOP [[unroll]]
#endif
#ifdef ROLL_GROUPS
#define GROUP_LOOP [[dont_unroll]]
#else
#define GROUP_LOOP [[unroll]]
#endif

const int S = 32 * HEADS;
const int THREADS = 64 * HEADS;
const int SUBGROUPS = 2 * HEADS;
const int PAIRS = HEADS / 2;
const int ROWS = (64 + SUBGROUPS - 1) / SUBGROUPS;
const int M = 16;
const int BLOCKS = S / 8;     // per token, of 8 channels
const int SQUARE = S * S * 2; // bytes of an FP16 matrix
const int VECTOR = S * 4;     // bytes of an FP32 vector
const int TILE_A = 0;
const int TILE_B = 64 * BLOCKS;

layout(local_size_x = THREADS) in;
layout(set = 0, binding = 0, std430) buffer ActivationBlocks { uvec4 blocks[]; };
layout(set = 0, binding = 0, std430) workgroupcoherent buffer ParkedBlocks { uvec4 parked[]; };
layout(set = 0, binding = 0, std430) buffer ActivationPairs { uint halfPairs[]; };
layout(set = 0, binding = 0, std430) buffer ActivationFloats { vec2 floatPairs[]; };
layout(set = 0, binding = 1, std430) readonly buffer FilterBlocks { uvec4 filters[]; };
layout(set = 0, binding = 1, std430) readonly buffer FilterPairs { vec2 params2[]; };
layout(set = 0, binding = 1, std430) readonly buffer FilterQuads { vec4 params4[]; };
shared uvec4 tile[128 * BLOCKS];

#ifdef FULL_HALF_ACCUMULATION
#define ACCUMULATOR float16_t
#else
#define ACCUMULATOR float
#endif
#define MATRIX(type, use) coopmat<type, gl_ScopeSubgroup, M, M, use>
#define LEFT MATRIX(float16_t, gl_MatrixUseA)
#define RIGHT MATRIX(float16_t, gl_MatrixUseB)
#define SUM MATRIX(ACCUMULATOR, gl_MatrixUseAccumulator)
#define HALF_SUM MATRIX(float16_t, gl_MatrixUseAccumulator)
#define FLOAT_SUM MATRIX(float, gl_MatrixUseAccumulator)
#define ROW_MAJOR gl_CooperativeMatrixLayoutRowMajor
#define COLUMN_MAJOR gl_CooperativeMatrixLayoutColumnMajor

int lane() { return int(gl_SubgroupInvocationID); }
int subgroup() { return int(gl_SubgroupID); }
int head() { return subgroup() / 2; }
int firstRow() { return subgroup() % 2 * 32; }

struct Window {
    int batch, y, x;
};

// Tile number `index` of the batch item.
Window windowAt(int batch, int index) {
    int columns = (op.w + TILE_W - 1) / TILE_W;
    return Window(batch, index / columns * TILE_H, index % columns * TILE_W);
}
int windowCount() { return ((op.w + TILE_W - 1) / TILE_W) * ((op.h + TILE_H - 1) / TILE_H); }
bool valid(Window w, int row) { return w.y + row / TILE_W < op.h && w.x + row % TILE_W < op.w; }
int tokenAt(Window w, int row) { return (w.batch * op.h + w.y + row / TILE_W) * op.w + w.x + row % TILE_W; }

vec2 loadPair(int offset, int token, int pair) {
    return unpackHalf2x16(halfPairs[offset / 2 + token * (S / 2) + pair]);
}
void storePair(int offset, int token, int pair, vec2 v) {
    halfPairs[offset / 2 + token * (S / 2) + pair] = packHalf2x16(v);
}
#ifdef FLOAT_RESIDUAL
vec2 loadResidual(int offset, int token, int pair) { return floatPairs[offset / 4 + token * (S / 2) + pair]; }
void storeResidual(int offset, int token, int pair, vec2 v) {
    floatPairs[offset / 4 + token * (S / 2) + pair] = v;
}
#else
#define loadResidual loadPair
#define storeResidual storePair
#endif
// Where a block of 8 channels, or the matrix of 16 rows from `row` on, is in a tile.
int tileBlock(int base, int row, int block) { return base + block / 2 * 128 + row * 2 + block % 2; }
uint tileMatrix(int base, int row, int plane) { return uint(base + plane * 128 + row * 2); }
const uint TILE_STRIDE = 2u;
vec2 tilePair(int base, int row, int pair) {
    return unpackHalf2x16(tile[tileBlock(base, row, pair / 4)][pair % 4]);
}
void storeTilePair(int base, int row, int pair, vec2 v) {
    tile[tileBlock(base, row, pair / 4)][pair % 4] = packHalf2x16(v);
}
vec2 param(int byteOffset, int pair) { return params2[byteOffset / 8 + pair]; }
float scalar(int byteOffset, int i) { return uintBitsToFloat(packed[byteOffset / 4 + i]); }

// Copies the tile of an FP16 plane to shared memory, with zeros outside the image, and back. The parking
// forms are for planes that the same workgroup reads again, after BUFFER_BARRIER.
#define STAGE_PLANE(name, buffer_)                                                                           \
    void name(int base, int offset, Window w) {                                                              \
        STAGE_LOOP for (int i = int(gl_LocalInvocationIndex); i < 64 * BLOCKS; i += THREADS) {               \
            int row = i / 2 % 64, block = i / 128 * 2 + i % 2;                                               \
            uvec4 v = buffer_[offset / 8 + (valid(w, row) ? tokenAt(w, row) : 0) * BLOCKS + block];          \
            tile[base + i] = valid(w, row) ? v : uvec4(0);                                                   \
        }                                                                                                    \
    }
#define WRITE_PLANE(name, buffer_)                                                                           \
    void name(int base, int offset, Window w) {                                                              \
        STAGE_LOOP for (int i = int(gl_LocalInvocationIndex); i < 64 * BLOCKS; i += THREADS) {               \
            int row = i / 2 % 64, block = i / 128 * 2 + i % 2;                                               \
            if (valid(w, row)) buffer_[offset / 8 + tokenAt(w, row) * BLOCKS + block] = tile[base + i];      \
        }                                                                                                    \
    }
STAGE_PLANE(stagePlane, blocks)
WRITE_PLANE(writePlane, blocks)
STAGE_PLANE(unparkPlane, parked)
WRITE_PLANE(parkPlane, parked)
#define BUFFER_BARRIER                                                                                       \
    controlBarrier(gl_ScopeWorkgroup, gl_ScopeWorkgroup,                                                     \
                   gl_StorageSemanticsBuffer | gl_StorageSemanticsShared,                                    \
                   gl_SemanticsAcquireRelease | gl_SemanticsMakeAvailable | gl_SemanticsMakeVisible)

#define CLEAR(sum)                                                                                           \
    [[unroll]] for (int i = 0; i < 2; ++i) [[unroll]]                                                        \
        for (int j = 0; j < 2; ++j) sum[i][j] = SUM(0.0);

// sum += this subgroup's part of tile A times the [S][S] weight at byte `weight`, which is stored as
// [16-input plane][output][16 inputs].
#define MULTIPLY(sum, weight)                                                                                \
    PLANE_LOOP for (int p = 0; p < S / M; ++p) {                                                             \
        LEFT a[2];                                                                                           \
        [[unroll]] for (int i = 0; i < 2; ++i)                                                               \
            coopMatLoad(a[i], tile, tileMatrix(TILE_A, firstRow() + M * i, p), TILE_STRIDE, ROW_MAJOR);      \
        [[unroll]] for (int j = 0; j < 2; ++j) {                                                             \
            RIGHT b;                                                                                         \
            coopMatLoad(b, filters, uint((weight) / 16 + (p * (S / M) + 2 * head() + j) * 2 * M), 2u,        \
                        COLUMN_MAJOR);                                                                       \
            [[unroll]] for (int i = 0; i < 2; ++i)                                                           \
                sum[i][j] = coopMatMulAdd(a[i], b, sum[i][j]);                                               \
        }                                                                                                    \
    }

// Stores the matrices of a product in a tile.
#define STORE_TILE(base, value)                                                                              \
    [[unroll]] for (int i = 0; i < 2; ++i) [[unroll]]                                                        \
        for (int j = 0; j < 2; ++j)                                                                          \
            coopMatStore(HALF_SUM(value[i][j]), tile, tileMatrix(base, firstRow() + M * i, 2 * head() + j),  \
                         TILE_STRIDE, ROW_MAJOR);

// The same for GELU(sum).
#define STORE_GELU(base, sum)                                                                                \
    [[unroll]] for (int i = 0; i < 2; ++i) [[unroll]]                                                        \
        for (int j = 0; j < 2; ++j) {                                                                        \
            HALF_SUM v;                                                                                      \
            [[unroll]] for (int e = 0; e < v.length(); ++e)                                                  \
                v[e] = float16_t(fastGelu(float(sum[i][j][e])));                                             \
            coopMatStore(v, tile, tileMatrix(base, firstRow() + M * i, 2 * head() + j), TILE_STRIDE,         \
                         ROW_MAJOR);                                                                         \
        }

// o = each head's values in tile A times its channel attention matrix, from the tensor at `offset`.
#define APPLY_ATTENTION(o, offset)                                                                           \
    [[unroll]] for (int j = 0; j < 2; ++j) {                                                                 \
        o[0][j] = FLOAT_SUM(0.0);                                                                            \
        o[1][j] = FLOAT_SUM(0.0);                                                                            \
        [[unroll]] for (int k = 0; k < 2; ++k) {                                                             \
            RIGHT b;                                                                                         \
            coopMatLoad(b, blocks,                                                                           \
                        uint((offset) / 8 + ((w.batch * HEADS + head()) * 32 + M * j) * 4 + 2 * k), 4u,      \
                        COLUMN_MAJOR);                                                                       \
            [[unroll]] for (int i = 0; i < 2; ++i) {                                                         \
                LEFT a;                                                                                      \
                coopMatLoad(a, tile, tileMatrix(TILE_A, firstRow() + M * i, 2 * head() + k), TILE_STRIDE,    \
                            ROW_MAJOR);                                                                      \
                o[i][j] = coopMatMulAdd(a, b, o[i][j]);                                                      \
            }                                                                                                \
        }                                                                                                    \
    }

// LayerNorm of one token over this subgroup, without and with scale and shift.
void normalizeToken(inout vec2 v[PAIRS], float epsilon) {
    const float n = float(30 * HEADS);
    bool spare = lane() % 16 == 15; // the two unused slots of a head
    float sum = 0.0, squares = 0.0;
    [[unroll]] for (int k = 0; k < PAIRS; ++k)
        sum += v[k].x + v[k].y;
    float mean = subgroupAdd(sum) / n;
    [[unroll]] for (int k = 0; k < PAIRS; ++k) {
        v[k] = spare ? vec2(0) : v[k] - mean;
        squares += dot(v[k], v[k]);
    }
    float norm = inversesqrt(subgroupAdd(squares) / n + epsilon);
    [[unroll]] for (int k = 0; k < PAIRS; ++k)
        v[k] *= norm;
}
void layerNorm(inout vec2 v[PAIRS], int scale, int shift, float epsilon) {
    normalizeToken(v, epsilon);
    [[unroll]] for (int k = 0; k < PAIRS; ++k)
        v[k] = v[k] * param(scale, 32 * k + lane()) + param(shift, 32 * k + lane());
}

// 3x3 depthwise convolution of the 64 channels from `64 * group` on, for this subgroup's tokens.
// `stageHalo` puts the tile and its halo at `base`; `weight` holds [tap][S] FP32 filters.
const int HALO_W = TILE_W + 2;
const int HALO_SIZE = (TILE_H + 2) * HALO_W * 8;
void stageHalo(int base, int offset, int group, Window w) {
    STAGE_LOOP for (int start = 0; start < HALO_SIZE; start += THREADS) {
        int i = start + int(gl_LocalInvocationIndex);
        int y = w.y + i / 8 / HALO_W - 1, x = w.x + i / 8 % HALO_W - 1;
        bool inside = y >= 0 && y < op.h && x >= 0 && x < op.w;
        int token = inside ? (w.batch * op.h + y) * op.w + x : 0;
        uvec4 v = blocks[offset / 8 + token * BLOCKS + group * 8 + i % 8];
        if (i < HALO_SIZE) tile[base + i] = inside ? v : uvec4(0);
    }
}
void depthwise(out vec2 sums[ROWS], int base, int group, int weight) {
    vec2 taps[9];
    [[unroll]] for (int tap = 0; tap < 9; ++tap)
        taps[tap] = param(weight, tap * (S / 2) + group * 32 + lane());
    ROW_LOOP for (int i = 0; i < ROWS; ++i) {
        int row = min(subgroup() + i * SUBGROUPS, 63), corner = row / TILE_W * HALO_W + row % TILE_W;
        vec2 sum = vec2(0);
        [[unroll]] for (int tap = 0; tap < 9; ++tap) {
            uint v = tile[base + (corner + tap / 3 * HALO_W + tap % 3) * 8 + lane() / 4][lane() % 4];
            sum += unpackHalf2x16(v) * taps[tap];
        }
        sums[i] = sum;
    }
}
