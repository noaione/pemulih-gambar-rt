// 3x3 convolution of one TW x TH-pixel NHWC FP16 tile on KHR cooperative matrices, for kernels that
// fuse the pointwise work after it. Define CIN, COUT (multiples of 16) and optionally TH, THREADS, STAGED and
// FULL_HALF_ACCUMULATION, then include this file. To compute COUT of more output channels per workgroup,
// define OUT_CHANNELS, the total, and OUT_FIRST, the first one. FLOAT_OUTPUT makes the output FP32.
//
// The tile and its halo are staged in shared memory, STAGED channels at a time (all of them by
// default). Weights load straight from the storage buffer as [tap][16-channel plane][output][16 inputs], so
// the main loop has no barriers. Results stay in matrices: elementwise work may index their components, whose
// order is up to the driver.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_control_flow_attributes : require
#pragma use_vulkan_memory_model
#include "schedule.glsl"

#ifdef FULL_HALF_ACCUMULATION
#define ACCUMULATOR float16_t
#else
#define ACCUMULATOR float
#endif
#ifndef TH
#define TH 16
#endif
#ifndef STAGED
#define STAGED CIN
#endif
// Index of 8-channel block `part` of a pixel in `blocks`; NHWC input at offsets.x by default.
#ifndef SOURCE_BLOCK
#define SOURCE_BLOCK(pixel, part) (op.offsets.x / 8 + (pixel) * (CIN / 8) + (part))
#endif
#ifndef THREADS
#define THREADS 128
#endif
#ifndef OUT_CHANNELS
#define OUT_CHANNELS COUT
#define OUT_FIRST 0
#endif
#ifdef FLOAT_OUTPUT
#define OUT_COMPONENT float
const int OUT_BLOCK = 4; // channels per uvec4
#else
#define OUT_COMPONENT float16_t
const int OUT_BLOCK = 8;
#endif
layout(local_size_x = THREADS) in;
layout(set = 0, binding = 0, std430) buffer ActivationBlocks { uvec4 blocks[]; };
layout(set = 0, binding = 0, std430) buffer ActivationQuartets { f16vec4 quartets[]; };
layout(set = 0, binding = 1, std430) readonly buffer FilterBlocks { uvec4 filters[]; };

const int M = 16;
const int TW = 16;
const int ROWS = TH / (THREADS / 32); // runs of 16 pixels per subgroup
const int COLS = COUT / M;
const int PLANES = CIN / M;
const int HW = TW + 2;
const int STRIDE = STAGED / 8 + 1; // blocks of 8 channels; odd strides avoid shared-memory bank conflicts
shared uvec4 halo[(TH + 2) * HW * STRIDE];

#define SUM_MATRIX coopmat<ACCUMULATOR, gl_ScopeSubgroup, M, M, gl_MatrixUseAccumulator>
#define HALF_MATRIX coopmat<float16_t, gl_ScopeSubgroup, M, M, gl_MatrixUseAccumulator>
#define FLOAT_MATRIX coopmat<float, gl_ScopeSubgroup, M, M, gl_MatrixUseAccumulator>
#define OUT_MATRIX coopmat<OUT_COMPONENT, gl_ScopeSubgroup, M, M, gl_MatrixUseAccumulator>

struct ConvTile {
    int batch, y, x;
};

// Tile number `group`; `batch` is out of range for surplus workgroups.
ConvTile convTile(int group) {
    int tilesX = (op.w + TW - 1) / TW, tilesY = (op.h + TH - 1) / TH;
    return ConvTile(group / (tilesX * tilesY), group / tilesX % tilesY * TH, group % tilesX * TW);
}

// First pixel of matrix row block `i` of this subgroup.
ivec2 rowOrigin(ConvTile t, int i) { return ivec2(t.x, t.y + ROWS * int(gl_SubgroupID) + i); }

// Stages channel blocks `first` to `first + count` of the tile. Callers add a barrier before restaging.
// Element `i` of the staged tile for channel blocks `first` to `first + count`.
uvec4 loadHalo(ConvTile t, int first, int count, int i) {
    int pixel = i / count;
    int y = t.y + pixel / HW - 1, x = t.x + pixel % HW - 1;
    bool inside = x >= 0 && x < op.w && y >= 0 && y < op.h;
    // Loads without a branch, so that several can overlap.
    int source = inside ? (t.batch * op.h + y) * op.w + x : 0;
    uvec4 v = blocks[SOURCE_BLOCK(source, first + i % count)];
    return inside ? v : uvec4(0);
}

// Stages channel blocks `first` to `first + count` of the tile. Callers add a barrier before restaging.
void stageHalo(ConvTile t, int first, int count) {
    for (int i = int(gl_LocalInvocationIndex); i < (TH + 2) * HW * count; i += THREADS)
        halo[i / count * STRIDE + i % count] = loadHalo(t, first, count, i);
    barrier();
}

// Index of the matrix at row block `i` and channel block `j` of a whole-tile read from an NHWC tensor.
// Rows past an edge read other memory of the arena, and their results must not be stored.
uint tileBlock(ConvTile t, int offset, int c, int i, int j) {
    ivec2 at = rowOrigin(t, i);
    return uint((offset + ((t.batch * op.h + min(at.y, op.h - 1)) * op.w + at.x) * c) / 8 + 2 * j);
}

int outputBlock(ConvTile t, int offset, ivec2 at, int s, ivec2 phase) {
    at = at * s + phase;
    int pixel = (t.batch * op.h * s + at.y) * op.w * s + at.x;
    return offset / 8 + (pixel * OUT_CHANNELS + OUT_FIRST) / OUT_BLOCK;
}

#define LOAD_FILTER(b, tap, p, j)                                                                            \
    coopMatLoad(b, filters,                                                                                  \
                uint(op.weights.x / 16 +                                                                     \
                     (((tap) * PLANES + (p)) * (OUT_CHANNELS / M) + OUT_FIRST / M + (j)) * 2 * M),           \
                2u, gl_CooperativeMatrixLayoutColumnMajor);

// Adds the products of filter tap `tap`, whose input pixels sit at (dx, dy) in the halo, for `count`
// staged planes that start at input plane `first` and staged plane `slot`.
#define ACCUMULATE_TAP(sum, tap, dy, dx, first, count, slot)                                                 \
    [[unroll]] for (int p = 0; p < (count); ++p) {                                                           \
        coopmat<float16_t, gl_ScopeSubgroup, M, M, gl_MatrixUseA> a[ROWS];                                   \
        [[unroll]] for (int i = 0; i < ROWS; ++i)                                                            \
            coopMatLoad(                                                                                     \
                a[i], halo,                                                                                  \
                uint(((ROWS * int(gl_SubgroupID) + i + (dy)) * HW + (dx)) * STRIDE + 2 * ((slot) + p)),      \
                uint(STRIDE), gl_CooperativeMatrixLayoutRowMajor);                                           \
        [[unroll]] for (int j = 0; j < COLS; ++j) {                                                          \
            coopmat<float16_t, gl_ScopeSubgroup, M, M, gl_MatrixUseB> b;                                     \
            LOAD_FILTER(b, tap, (first) + p, j)                                                              \
            [[unroll]] for (int i = 0; i < ROWS; ++i)                                                        \
                sum[i][j] = coopMatMulAdd(a[i], b, sum[i][j]);                                               \
        }                                                                                                    \
    }

#define CLEAR(sum)                                                                                           \
    [[unroll]] for (int i = 0; i < ROWS; ++i) [[unroll]]                                                     \
        for (int j = 0; j < COLS; ++j) sum[i][j] = SUM_MATRIX(0.0);

#define CONVOLVE(sum)                                                                                        \
    CLEAR(sum)                                                                                               \
    [[unroll]] for (int tap = 0; tap < 9; ++tap) { ACCUMULATE_TAP(sum, tap, tap / 3, tap % 3, 0, PLANES, 0) }

// Biases are stored as M equal rows of OUT_CHANNELS floats, ready to load as matrices.
#ifndef BIAS_AT
#define BIAS_AT op.weights.y
#endif
#define LOAD_BIAS(bias, j)                                                                                   \
    coopMatLoad(bias, filters, uint(BIAS_AT / 16 + OUT_FIRST / 4 + 4 * (j)), uint(OUT_CHANNELS / 4),         \
                gl_CooperativeMatrixLayoutRowMajor);

// Convolves the tile over `taps` filter taps from `firstTap` on, reading the halo at (dy, dx) for each
// `tap`. Two chunks of 32 channels are staged: while one is convolved, the next one loads.
const int CHUNK = min(CIN / 8, 4); // in blocks of 8 channels
const int CHUNKS = (CIN / 8) / CHUNK;
const int CHUNK_SIZE = (TH + 2) * HW * CHUNK;
#define CONVOLVE_CHUNKS(sum, firstTap, taps, dy, dx)                                                         \
    CLEAR(sum)                                                                                               \
    stageHalo(t, 0, CHUNK);                                                                                  \
    CHUNK_LOOP for (int c = 0; c < CHUNKS; ++c) {                                                            \
        const int LOADS = (CHUNK_SIZE + (taps) * THREADS - 1) / ((taps) * THREADS);                          \
        int slot = c % 2;                                                                                    \
        bool more = c + 1 < CHUNKS;                                                                          \
        TAP_LOOP for (int tap = 0; tap < (taps); ++tap) {                                                    \
            int i = tap * LOADS * THREADS + int(gl_LocalInvocationIndex);                                    \
            uvec4 next[LOADS];                                                                               \
            if (more) {                                                                                      \
                [[unroll]] for (int k = 0; k < LOADS; ++k)                                                   \
                    next[k] = loadHalo(t, (c + 1) * CHUNK, CHUNK, min(i + k * THREADS, CHUNK_SIZE - 1));     \
            }                                                                                                \
            ACCUMULATE_TAP(sum, (firstTap) + tap, dy, dx, c * CHUNK / 2, CHUNK / 2, slot * CHUNK / 2)        \
            if (more) {                                                                                      \
                [[unroll]] for (int k = 0; k < LOADS; ++k) {                                                 \
                    int at = i + k * THREADS;                                                                \
                    if (at < CHUNK_SIZE)                                                                     \
                        halo[at / CHUNK * STRIDE + CHUNK * (1 - slot) + at % CHUNK] = next[k];               \
                }                                                                                            \
            }                                                                                                \
        }                                                                                                    \
        if (more) barrier();                                                                                 \
    }

// Writes row blocks of `value` to the NHWC tensor at `offset`, whose size is `s` times the tile's
// tensor: pixel (x, y) goes to (x, y) * s + phase. Rows past the right edge go through shared memory,
// which must be restaged after. Every subgroup must call this once per tile.
#define STORE_PHASE(value, t, offset, s, phase)                                                              \
    if ((t).x + TW <= op.w) {                                                                                \
        [[unroll]] for (int i = 0; i < ROWS; ++i) {                                                          \
            ivec2 at = rowOrigin(t, i);                                                                      \
            if (at.y < op.h) {                                                                               \
                int base = outputBlock(t, offset, at, s, phase);                                             \
                [[unroll]] for (int j = 0; j < COLS; ++j)                                                    \
                    coopMatStore(value[i][j], blocks, uint(base + M / OUT_BLOCK * j),                        \
                                 uint((s) * OUT_CHANNELS / OUT_BLOCK), gl_CooperativeMatrixLayoutRowMajor);  \
            }                                                                                                \
        }                                                                                                    \
    } else {                                                                                                 \
        [[unroll]] for (int i = 0; i < ROWS; ++i) {                                                          \
            barrier();                                                                                       \
            [[unroll]] for (int j = 0; j < COLS; ++j)                                                        \
                coopMatStore(value[i][j], halo,                                                              \
                             uint(int(gl_SubgroupID) * TW * (COUT / OUT_BLOCK) + M / OUT_BLOCK * j),         \
                             uint(COUT / OUT_BLOCK), gl_CooperativeMatrixLayoutRowMajor);                    \
            barrier();                                                                                       \
            for (int k = int(gl_LocalInvocationIndex); k < THREADS / 32 * TW * (COUT / OUT_BLOCK);           \
                 k += THREADS) {                                                                             \
                int pixel = k / (COUT / OUT_BLOCK);                                                          \
                ivec2 at = ivec2((t).x + pixel % TW, (t).y + pixel / TW * ROWS + i);                         \
                if (at.x < op.w && at.y < op.h)                                                              \
                    blocks[outputBlock(t, offset, at, s, phase) + k % (COUT / OUT_BLOCK)] = halo[k];         \
            }                                                                                                \
        }                                                                                                    \
    }

#define STORE_TILE(value, t, offset) STORE_PHASE(value, t, offset, 1, ivec2(0))
