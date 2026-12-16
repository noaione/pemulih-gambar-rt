// 3x3 convolution of one TW x TH-pixel NHWC FP16 tile on KHR cooperative matrices, for kernels that
// fuse the pointwise work after it. Define CIN, COUT (multiples of 16) and optionally TH and
// FULL_HALF_ACCUMULATION, then include this file.
//
// The tile and its halo are staged in shared memory once. Weights load straight from the storage
// buffer as [tap][16-channel plane][output][16 inputs], so the main loop has no barriers. Results
// stay in matrices: elementwise work may index their components, whose order is up to the driver.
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
layout(local_size_x = 128) in;
layout(set = 0, binding = 0, std430) buffer ActivationBlocks { uvec4 blocks[]; };
layout(set = 0, binding = 0, std430) buffer ActivationQuartets { f16vec4 quartets[]; };
layout(set = 0, binding = 1, std430) readonly buffer FilterBlocks { uvec4 filters[]; };

const int M = 16;
const int TW = 16;
const int ROWS = TH / 4; // runs of 16 pixels per subgroup
const int COLS = COUT / M;
const int PLANES = CIN / M;
const int HW = TW + 2;
const int STRIDE = CIN / 8 + 1; // blocks of 8 channels; odd strides avoid shared-memory bank conflicts
shared uvec4 halo[(TH + 2) * HW * STRIDE];

#define SUM_MATRIX coopmat<ACCUMULATOR, gl_ScopeSubgroup, M, M, gl_MatrixUseAccumulator>
#define HALF_MATRIX coopmat<float16_t, gl_ScopeSubgroup, M, M, gl_MatrixUseAccumulator>
#define FLOAT_MATRIX coopmat<float, gl_ScopeSubgroup, M, M, gl_MatrixUseAccumulator>

struct ConvTile {
    int batch, y, x;
};

// The workgroup's tile; `batch` is out of range for surplus workgroups.
ConvTile convTile() {
    int tilesX = (op.w + TW - 1) / TW, tilesY = (op.h + TH - 1) / TH;
    int group = groupIndex();
    return ConvTile(group / (tilesX * tilesY), group / tilesX % tilesY * TH, group % tilesX * TW);
}

// First pixel of matrix row block `i` of this subgroup.
ivec2 rowOrigin(ConvTile t, int i) { return ivec2(t.x, t.y + ROWS * int(gl_SubgroupID) + i); }

void stageHalo(ConvTile t, int offset, int stride) {
    for (int i = int(gl_LocalInvocationIndex); i < (TH + 2) * HW * (CIN / 8); i += 128) {
        int pixel = i / (CIN / 8), part = i % (CIN / 8);
        int y = t.y + pixel / HW - 1, x = t.x + pixel % HW - 1;
        bool inside = x >= 0 && x < op.w && y >= 0 && y < op.h;
        halo[pixel * STRIDE + part] =
            inside ? blocks[(offset + ((t.batch * op.h + y) * op.w + x) * stride) / 8 + part] : uvec4(0);
    }
    barrier();
}

#define LOAD_FILTER(b, tap, p, j)                                                                            \
    coopMatLoad(b, filters, uint(op.weights.x / 16 + (((tap) * PLANES + (p)) * COLS + (j)) * 2 * M), 2u,     \
                gl_CooperativeMatrixLayoutColumnMajor);

// Adds the products of filter tap `tap`, whose input pixels sit at (dx, dy) in the halo.
#define ACCUMULATE_TAP(sum, tap, dy, dx)                                                                     \
    [[unroll]] for (int p = 0; p < PLANES; ++p) {                                                            \
        coopmat<float16_t, gl_ScopeSubgroup, M, M, gl_MatrixUseA> a[ROWS];                                   \
        [[unroll]] for (int i = 0; i < ROWS; ++i)                                                            \
            coopMatLoad(a[i], halo,                                                                          \
                        uint(((ROWS * int(gl_SubgroupID) + i + (dy)) * HW + (dx)) * STRIDE + 2 * p),         \
                        uint(STRIDE), gl_CooperativeMatrixLayoutRowMajor);                                   \
        [[unroll]] for (int j = 0; j < COLS; ++j) {                                                          \
            coopmat<float16_t, gl_ScopeSubgroup, M, M, gl_MatrixUseB> b;                                     \
            LOAD_FILTER(b, tap, p, j)                                                                        \
            [[unroll]] for (int i = 0; i < ROWS; ++i)                                                        \
                sum[i][j] = coopMatMulAdd(a[i], b, sum[i][j]);                                               \
        }                                                                                                    \
    }

#define CONVOLVE(sum)                                                                                        \
    [[unroll]] for (int i = 0; i < ROWS; ++i) [[unroll]]                                                     \
        for (int j = 0; j < COLS; ++j) sum[i][j] = SUM_MATRIX(0.0);                                          \
    [[unroll]] for (int tap = 0; tap < 9; ++tap) { ACCUMULATE_TAP(sum, tap, tap / 3, tap % 3) }

// Biases are stored as M equal rows of COUT floats, ready to load as matrices.
#define LOAD_BIAS(bias, j)                                                                                   \
    coopMatLoad(bias, filters, uint(op.weights.y / 16 + 4 * (j)), uint(COUT / 4),                            \
                gl_CooperativeMatrixLayoutRowMajor);

// Writes row blocks of `value` to the NHWC tensor at `offset`. Rows past the right edge go through
// shared memory, which the caller no longer needs; every subgroup must call this once per tile.
#define STORE_TILE(value, t, offset)                                                                         \
    if ((t).x + TW <= op.w) {                                                                                \
        [[unroll]] for (int i = 0; i < ROWS; ++i) {                                                          \
            ivec2 at = rowOrigin(t, i);                                                                      \
            if (at.y < op.h) {                                                                               \
                int base = ((offset) + (((t).batch * op.h + at.y) * op.w + at.x) * COUT) / 8;                \
                [[unroll]] for (int j = 0; j < COLS; ++j)                                                    \
                    coopMatStore(value[i][j], blocks, uint(base + 2 * j), uint(COUT / 8),                    \
                                 gl_CooperativeMatrixLayoutRowMajor);                                        \
            }                                                                                                \
        }                                                                                                    \
    } else {                                                                                                 \
        barrier();                                                                                           \
        [[unroll]] for (int i = 0; i < ROWS; ++i) [[unroll]]                                                 \
            for (int j = 0; j < COLS; ++j)                                                                   \
                coopMatStore(value[i][j], halo,                                                              \
                             uint((ROWS * int(gl_SubgroupID) + i) * TW * (COUT / 8) + 2 * j),                \
                             uint(COUT / 8), gl_CooperativeMatrixLayoutRowMajor);                            \
        barrier();                                                                                           \
        for (int i = int(gl_LocalInvocationIndex); i < TH * TW * (COUT / 8); i += 128) {                     \
            int pixel = i / (COUT / 8);                                                                      \
            int y = (t).y + pixel / TW, x = (t).x + pixel % TW;                                              \
            if (x < op.w && y < op.h)                                                                        \
                blocks[((offset) + (((t).batch * op.h + y) * op.w + x) * COUT) / 8 + i % (COUT / 8)] =       \
                    halo[i];                                                                                 \
        }                                                                                                    \
    }
