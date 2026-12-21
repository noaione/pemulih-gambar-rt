#ifdef __HIPCC__
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif
#include "grid.h"

using Index = unsigned long long;

#ifdef __HIPCC__
#pragma clang fp contract(off)
#endif

__device__ Index thread_index() { return Index(blockIdx.x) * blockDim.x + threadIdx.x; }
__device__ Index thread_stride() { return Index(gridDim.x) * blockDim.x; }

__device__ int page_coordinate(long long offset, int length, bool mirror) {
    if (offset >= 0 && offset < length) return int(offset);
    if (!mirror) return offset < 0 ? 0 : length - 1;
    const long long period = 2LL * length;
    long long folded = offset % period;
    if (folded < 0) folded += period;
    return int(folded < length ? folded : period - 1 - folded);
}

extern "C" __global__ void extract_tiles(TileGrid grid, const unsigned char* page, void* tiles,
                                         int first_column, int first_row, int real) {
    const Index plane = Index(grid.tile_h) * grid.tile_w;
    const bool edge_padding = grid.overlap || grid.context || grid.replicate;
    for (Index slot = blockIdx.y; slot < grid.batch; slot += gridDim.y) {
        const unsigned tile = unsigned(first_column) + min(int(slot), real - 1);
        const int left = tile_origin(grid.column + int(tile % grid.columns), grid.page_columns, grid.width,
                                     grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges, grid.even) - grid.context;
        const int top = tile_origin(grid.row + first_row + int(tile / grid.columns), grid.page_rows, grid.height,
                                    grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges, grid.even) - grid.context;
        const int width = grid.tile_w;
        for (Index pixel = thread_index(); pixel < plane; pixel += thread_stride()) {
            const long long x = (long long)left + int(pixel % width);
            const long long y = (long long)top + int(pixel / grid.tile_w);
            const int sx = page_coordinate(x, grid.width, grid.flush_edges);
            const int sy = page_coordinate(y, grid.height, grid.flush_edges);
            const bool read_page = edge_padding || (sx == x && sy == y);
            const Index source = (Index(sy) * grid.width + sx) * grid.input_channels;
            const Index target = slot * grid.input_channels * plane + pixel;
            for (int channel = 0; channel < grid.input_channels; ++channel) {
                const unsigned char value = read_page ? page[source + channel] : grid.background;
                const float normalized = __fdiv_rn(float(value), 255.0f);
                const Index index = target + channel * plane;
                if (grid.input_half) static_cast<__half*>(tiles)[index] = __float2half_rn(normalized);
                else static_cast<float*>(tiles)[index] = normalized;
            }
        }
    }
}

__device__ float feather(int offset, int length, int overlap, bool previous, bool next) {
    const int ramp = min(overlap, length);
    float value = 1.0f;
    if (previous && offset < ramp) value = __fdiv_rn(float(offset + 1), float(ramp + 1));
    if (next && offset >= length - ramp) value *= __fdiv_rn(float(length - offset), float(ramp + 1));
    return value;
}

__device__ float centered_ramp(int distance, int overlap, int scale) {
    const int band = scale > overlap / 16 ? overlap : 16 * scale;
    const int start = (overlap - band) / 2;
    if (distance < start) return 0.0f;
    if (distance - start >= band) return 1.0f;
    return __fdiv_rn(float(distance - start) + 0.5f, float(band));
}

__device__ float centered_feather(int offset, int core, int overlap, int last_overlap, int scale,
                                  int tile, int count) {
    float weight = 1.0f;
    if (tile > 0) weight = centered_ramp(offset, tile == count - 1 ? last_overlap : overlap, scale);
    if (tile + 1 < count)
        weight = min(weight, centered_ramp(core - 1 - offset, tile == count - 2 ? last_overlap : overlap, scale));
    return weight;
}

__device__ float even_feather(int position, int origin, int tile, int count, int length, int core,
                             int scale, bool centered) {
    const auto ramp = [=](int offset, int overlap) {
        return centered ? centered_ramp(offset, overlap, scale)
                        : min(1.f, __fdiv_rn(float(offset + 1), float(overlap + 1)));
    };
    float before = 1.f, after = 1.f;
    if (tile > 0) {
        const int previous = tile_origin(tile - 1, count, length, core, 0, false, scale);
        before = ramp(position - origin, core - (origin - previous));
    }
    if (tile + 1 < count) {
        const int next = tile_origin(tile + 1, count, length, core, 0, false, scale);
        after = ramp(core - 1 - (position - origin), core - (next - origin));
    }
    return centered ? min(before, after) : before * after;
}

__device__ void store_pixel(void* output, Index index, float value, bool raw) {
    if (raw) static_cast<float*>(output)[index] = value;
#ifdef __HIPCC__
    else
        static_cast<unsigned char*>(output)[index] =
            static_cast<unsigned char>(rintf(fminf(fmaxf(value, 0.0f), 1.0f) * 255.0f));
#else
    else static_cast<unsigned char*>(output)[index] = __float2uint_rn(__saturatef(value) * 255.0f);
#endif
}

__device__ float load_tile(const void* tiles, Index index, bool half) {
    return half ? __half2float(static_cast<const __half*>(tiles)[index]) : static_cast<const float*>(tiles)[index];
}

// `ring_rows` > 0 keeps the 8-bit output in a ring of that many rows (CUDA's page tiler); 0 is the
// whole page.
__device__ int output_row(int y, int ring_rows) { return ring_rows ? y % ring_rows : y; }

__device__ void copy_tiles_impl(const TileGrid& grid, const void* tiles, void* output,
                                int first_column, int first_row, int real, int ring_rows) {
    const int width = grid.width * grid.scale, height = grid.height * grid.scale;
    const int core_w = (grid.tile_w - 2 * grid.context) * grid.scale;
    const int core_h = (grid.tile_h - 2 * grid.context) * grid.scale;
    const Index plane = Index(core_w) * core_h;
    for (Index slot = blockIdx.y; slot < real; slot += gridDim.y) {
        const unsigned tile = unsigned(first_column) + unsigned(slot);
        const int left = (grid.column + int(tile % grid.columns)) * grid.step_x * grid.scale;
        const int top = (grid.row + first_row + int(tile / grid.columns)) * grid.step_y * grid.scale;
        const int valid_width = min(core_w, width - left), valid_height = min(core_h, height - top);
        for (Index pixel = thread_index(); pixel < plane; pixel += thread_stride()) {
            const int x = pixel % core_w, y = pixel / core_w;
            if (x >= valid_width || y >= valid_height) continue;
            const Index source = slot * grid.output_channels * plane + pixel;
            const Index target = (Index(output_row(top + y, ring_rows)) * width + left + x) * grid.output_channels;
            for (int channel = 0; channel < grid.output_channels; ++channel) {
                const float value = load_tile(tiles, source + channel * plane, grid.output_half);
                store_pixel(output, target + channel, value, grid.raw);
            }
        }
    }
}

extern "C" __global__ void copy_tiles(TileGrid grid, const void* tiles, void* output,
                                      int first_column, int first_row, int real) {
    copy_tiles_impl(grid, tiles, output, first_column, first_row, real, 0);
}

extern "C" __global__ void copy_tiles_ring(TileGrid grid, const void* tiles, void* output,
                                           int first_column, int first_row, int real, int ring_rows) {
    copy_tiles_impl(grid, tiles, output, first_column, first_row, real, ring_rows);
}

// Rows per blend_tiles block; `blend` in tiler.rs sizes its grid with this. A thread waits on memory
// once per row, so short blocks are faster.
constexpr int blend_rows = 16;

// One tile's share of an output position along one axis. `alone` means that every other tile has
// zero weight there, so a pixel that is alone on both axes needs no accumulation.
struct AxisWeight {
    int offset;
    float weight;
    bool alone;
};

__device__ AxisWeight axis_weight(const TileGrid& grid, int position, int tile, int count, int length, int core,
                                  int step, int overlap, int last_overlap) {
    const int even_scale = grid.even ? grid.scale : 0;
    const auto origin_of = [=](int index) {
        return tile_origin(index, count, length, core, step, grid.flush_edges, even_scale);
    };
    const int origin = origin_of(tile), offset = position - origin;
    const float weight = grid.even
        ? even_feather(position, origin, tile, count, length, core, grid.scale, grid.centered)
        : grid.centered ? centered_feather(offset, core, overlap, last_overlap, grid.scale, tile, count)
                        : feather(offset, min(core, length - origin), overlap, tile > 0, tile + 1 < count);
    // `distance` counts from the edge inside the area that two neighbors share.
    const auto clear = [=](int distance, int shared) {
        return distance >= shared || (grid.centered && centered_ramp(shared - 1 - distance, shared, grid.scale) == 0.f);
    };
    const bool alone = weight == 1.f
        && (tile == 0 || clear(offset, core - (origin - origin_of(tile - 1))))
        && (tile + 1 >= count || clear(core - 1 - offset, core - (origin_of(tile + 1) - origin)));
    return {offset, weight, alone};
}

// Adds a batch to the weighted sums. 8-bit pages (`strip_height`) get their unshared pixels straight
// in `output`, and finish_strip fills in the rest.
__device__ void blend_tiles_impl(const TileGrid& grid, const void* tiles, float* sums, float* weights, void* output,
                                 Index first, int real, int left, int top,
                                 int region_width, int region_height, int ring_rows) {
    const int width = grid.width * grid.scale, height = grid.height * grid.scale;
    const int core_w = (grid.tile_w - 2 * grid.context) * grid.scale;
    const int core_h = (grid.tile_h - 2 * grid.context) * grid.scale;
    const int overlap = grid.overlap * grid.scale;
    const int step_x = grid.step_x * grid.scale, step_y = grid.step_y * grid.scale;
    const int even_scale = grid.even ? grid.scale : 0;
    const int last_left = tile_origin(grid.page_columns - 1, grid.page_columns, width, core_w, step_x, grid.flush_edges);
    const int last_top = tile_origin(grid.page_rows - 1, grid.page_rows, height, core_h, step_y, grid.flush_edges);
    const int last_overlap_x = grid.flush_edges && grid.page_columns > 1
        ? core_w - (last_left - (grid.page_columns - 2) * step_x) : overlap;
    const int last_overlap_y = grid.flush_edges && grid.page_rows > 1
        ? core_h - (last_top - (grid.page_rows - 2) * step_y) : overlap;
    const Index plane = Index(core_w) * core_h;
    __shared__ AxisWeight row_weights[blend_rows];
    // This block's part of the region: blockDim.x columns of blend_rows rows.
    const int block_x = left + int(blockIdx.x) * blockDim.x, x = block_x + threadIdx.x;
    const int block_y = top + int(blockIdx.y) * blend_rows;
    const int block_right = min(block_x + int(blockDim.x), left + region_width);
    const int block_bottom = min(block_y + blend_rows, top + region_height);
    for (int slot = 0; slot < real; ++slot) {
        const int column = grid.column + int((first + slot) % grid.columns);
        const int row = grid.row + int((first + slot) / grid.columns);
        const int tile_left = tile_origin(column, grid.page_columns, width, core_w, step_x, grid.flush_edges, even_scale);
        const int tile_top = tile_origin(row, grid.page_rows, height, core_h, step_y, grid.flush_edges, even_scale);
        const int y_begin = max(block_y, tile_top), y_end = min(block_bottom, tile_top + core_h);
        if (y_begin >= y_end || tile_left >= block_right || tile_left + core_w <= block_x) continue;
        // Each thread works out one row's weight for the whole block.
        __syncthreads();
        if (y_begin + int(threadIdx.x) < y_end)
            row_weights[threadIdx.x] = axis_weight(grid, y_begin + threadIdx.x, row, grid.page_rows, height, core_h,
                                                   step_y, overlap, last_overlap_y);
        __syncthreads();
        if (x >= block_right || x < tile_left || x >= tile_left + core_w) continue;
        const AxisWeight wx = axis_weight(grid, x, column, grid.page_columns, width, core_w, step_x, overlap, last_overlap_x);
        if (wx.weight == 0.f) continue;
        for (int y = y_begin; y < y_end; ++y) {
            const AxisWeight wy = row_weights[y - y_begin];
            const float weight = wy.weight * wx.weight;
            if (weight == 0.f) continue;
            const bool direct = grid.strip_height && wx.alone && wy.alone;
            const Index pixel = Index(direct ? output_row(y, ring_rows)
                                             : grid.strip_height ? y % grid.strip_height : y) * width + x;
            const Index source = slot * grid.output_channels * plane + Index(wy.offset) * core_w + wx.offset;
            for (int channel = 0; channel < grid.output_channels; ++channel) {
                const float value = load_tile(tiles, source + plane * channel, grid.output_half);
                const Index to = pixel * grid.output_channels + channel;
                if (direct) store_pixel(output, to, value, false);
                else sums[to] = __fadd_rn(sums[to], __fmul_rn(value, weight));
            }
            if (!direct) weights[pixel] += weight;
        }
    }
}

extern "C" __global__ void blend_tiles(TileGrid grid, const void* tiles, float* sums, float* weights, void* output,
                                      Index first, int real, int left, int top,
                                      int region_width, int region_height) {
    blend_tiles_impl(grid, tiles, sums, weights, output, first, real, left, top, region_width, region_height, 0);
}

extern "C" __global__ void blend_tiles_ring(TileGrid grid, const void* tiles, float* sums, float* weights,
                                           void* output, Index first, int real, int left, int top,
                                           int region_width, int region_height, int ring_rows) {
    blend_tiles_impl(grid, tiles, sums, weights, output, first, real, left, top, region_width, region_height,
                     ring_rows);
}

extern "C" __global__ void finish_page(TileGrid grid, const float* sums, const float* weights, void* output) {
    const Index pixels = Index(grid.width) * grid.height * grid.scale * grid.scale;
    for (Index pixel = thread_index(); pixel < pixels; pixel += thread_stride()) {
        const float weight = weights[pixel];
        for (int channel = 0; channel < grid.output_channels; ++channel) {
            const Index index = pixel * grid.output_channels + channel;
            store_pixel(output, index, weight > 0.f ? sums[index] / weight : 0.f, grid.raw); // uncovered pixel: 0, not 0/0
        }
    }
}

__device__ void finish_strip_impl(const TileGrid& grid, float* sums, float* weights, void* output,
                                  int y_start, int rows, int ring_rows) {
    const int width = grid.width * grid.scale;
    const int x0 = int(blockIdx.x) * blockDim.x + threadIdx.x;
    const int x_stride = int(gridDim.x) * blockDim.x;
    for (int local_y = int(blockIdx.y); local_y < rows; local_y += int(gridDim.y)) {
        const int y = y_start + local_y;
        const int ring_y = grid.strip_height ? (y % grid.strip_height) : y;
        const Index ring_row = Index(ring_y) * width;
        const Index out_row = Index(output_row(y, ring_rows)) * width;
        for (int x = x0; x < width; x += x_stride) {
            const Index ring_pixel = ring_row + x;
            const Index out_pixel = out_row + x;
            const float weight = weights[ring_pixel];
            if (weight == 0.f) continue;  // written by blend_tiles, or left at 0 if uncovered
            weights[ring_pixel] = 0.f;
            for (int channel = 0; channel < grid.output_channels; ++channel) {
                const Index from = ring_pixel * grid.output_channels + channel;
                store_pixel(output, out_pixel * grid.output_channels + channel, sums[from] / weight, grid.raw);
                sums[from] = 0.f;
            }
        }
    }
}

extern "C" __global__ void finish_strip(TileGrid grid, float* sums, float* weights, void* output,
                                        int y_start, int rows) {
    finish_strip_impl(grid, sums, weights, output, y_start, rows, 0);
}

extern "C" __global__ void finish_strip_ring(TileGrid grid, float* sums, float* weights, void* output,
                                             int y_start, int rows, int ring_rows) {
    finish_strip_impl(grid, sums, weights, output, y_start, rows, ring_rows);
}

#ifdef __HIPCC__
#pragma clang fp contract(on)
#endif
