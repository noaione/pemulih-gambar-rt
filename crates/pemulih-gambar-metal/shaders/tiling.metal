#include "common/math.h"

// Direct port of crates/pemulih-gambar-vulkan/shaders/tiling.comp.
// Buffer bindings:
//   buffer(0): args (float table[256], int header[8], Record records[])
//   buffer(1): tiler arena as bytes (uchar*)
//   buffer(2): tiler arena as floats (float*, same MTLBuffer)
//   buffer(3): model I/O buffer (float*)
//   buffer(4): record index (int)

constant int BLEND_ROWS = 16;

struct ArgsHeader {
    float table[256];
    int header[8];
};

static inline device const Record& get_record(device const uint* args_raw, int record_index) {
    device const Record* records = reinterpret_cast<device const Record*>(
        args_raw + (256 + 8)
    );
    return records[record_index];
}

static inline int tile_origin(int index, int count, int length, int core, int step, bool flush_edges, int even_scale) {
    if (even_scale != 0 && count > 1) {
        return index * ((length - core) / even_scale) / (count - 1) * even_scale;
    }
    if (flush_edges && index == count - 1) return length > core ? length - core : 0;
    return index * step;
}

static inline int page_coordinate(int offset, int length, bool mirror) {
    if (offset >= 0 && offset < length) return offset;
    if (!mirror) return offset < 0 ? 0 : length - 1;
    int period = 2 * length;
    int folded = offset >= 0 ? offset % period : (period - (-offset) % period) % period;
    return folded < length ? folded : period - 1 - folded;
}

static inline float feather(int offset, int length, int overlap, bool previous, bool next) {
    int ramp = min(overlap, length);
    float value = 1.0f;
    if (previous && offset < ramp) value = float(offset + 1) / float(ramp + 1);
    if (next && offset >= length - ramp) value *= float(length - offset) / float(ramp + 1);
    return value;
}

static inline float centered_ramp(int distance, int overlap, int scale) {
    int band = scale > overlap / 16 ? overlap : 16 * scale;
    int start = (overlap - band) / 2;
    if (distance < start) return 0.0f;
    if (distance - start >= band) return 1.0f;
    return (float(distance - start) + 0.5f) / float(band);
}

static inline float even_ramp(int offset, int overlap, int scale, bool centered) {
    if (centered) return centered_ramp(offset, overlap, scale);
    return min(1.0f, float(offset + 1) / float(overlap + 1));
}

static inline float even_feather(int position, int origin, int tile, int count, int length, int core, int scale, bool centered) {
    float before = 1.0f, after = 1.0f;
    if (tile > 0) {
        int previous = tile_origin(tile - 1, count, length, core, 0, false, scale);
        before = even_ramp(position - origin, core - (origin - previous), scale, centered);
    }
    if (tile + 1 < count) {
        int next = tile_origin(tile + 1, count, length, core, 0, false, scale);
        after = even_ramp(core - 1 - (position - origin), core - (next - origin), scale, centered);
    }
    return centered ? min(before, after) : (before * after);
}

static inline float centered_feather(int offset, int core, int overlap, int last_overlap, int scale, int tile, int count) {
    float weight = 1.0f;
    if (tile > 0) weight = centered_ramp(offset, tile == count - 1 ? last_overlap : overlap, scale);
    if (tile + 1 < count) {
        weight = min(weight, centered_ramp(core - 1 - offset, tile == count - 2 ? last_overlap : overlap, scale));
    }
    return weight;
}

static inline void store_pixel(
    device const ArgsHeader* hdr,
    device uchar* bytes,
    device float* floats,
    uint index,
    float value,
    bool raw
) {
    if (raw) {
        floats[uint(hdr->header[3]) + index] = value;
    } else {
        float scaled = (value > 0.0f ? min(value, 1.0f) : 0.0f) * 255.0f;
        bytes[uint(hdr->header[3]) + index] = uchar(uint(rint(scaled)));
    }
}

kernel void tiling_extract(
    device const uint* args_raw [[buffer(0)]],
    device uchar* bytes [[buffer(1)]],
    device float* floats [[buffer(2)]],
    device float* model [[buffer(3)]],
    constant int& record_index [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 num_tg [[threadgroups_per_grid]]
) {
    (void)floats;
    device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
    const Record rec = get_record(args_raw, record_index);
    const TileGrid grid = rec.grid;
    int first_column = rec.a[0], first_row = rec.a[1], real = rec.a[2];
    int input_offset = rec.a[9], model_w = rec.a[11], model_h = rec.a[12];
    uint plane = uint(model_h * model_w);
    bool edge_padding = grid.overlap != 0 || grid.context != 0 || grid.replicate != 0;
    uint channels = uint(grid.input_channels);
    uint local_x = gid.x & 255u;
    threadgroup float lut[256];
    lut[local_x] = hdr->table[local_x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint slot = tg.y; slot < uint(grid.batch); slot += num_tg.y) {
        uint tile = uint(first_column) + uint(min(int(slot), real - 1));
        int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, grid.width,
                               grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even) -
                   grid.context;
        int top = tile_origin(grid.row + first_row + int(tile / uint(grid.columns)), grid.page_rows, grid.height,
                              grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even) -
                  grid.context;
        for (uint pixel = gid.x; pixel < plane; pixel += num_tg.x * 256u) {
            int x = left + pad_index(int(pixel % uint(model_w)), grid.tile_w, model_w);
            int y = top + pad_index(int(pixel / uint(model_w)), grid.tile_h, model_h);
            int sx = page_coordinate(x, grid.width, grid.flush_edges != 0);
            int sy = page_coordinate(y, grid.height, grid.flush_edges != 0);
            bool read_page = edge_padding || (sx == x && sy == y);
            uint target = uint(input_offset) + slot * channels * plane + pixel;
            if (channels == 3u) {
                if (read_page) {
                    uint source = uint(hdr->header[0]) + (uint(sy) * uint(grid.width) + uint(sx)) * 3u;
                    model[target] = lut[uint(bytes[source])];
                    model[target + plane] = lut[uint(bytes[source + 1u])];
                    model[target + 2u * plane] = lut[uint(bytes[source + 2u])];
                } else {
                    float bg = lut[uint(grid.background)];
                    model[target] = bg;
                    model[target + plane] = bg;
                    model[target + 2u * plane] = bg;
                }
            } else {
                uint source = uint(hdr->header[0]) + (uint(sy) * uint(grid.width) + uint(sx)) * channels;
                for (uint channel = 0; channel < channels; ++channel) {
                    uint value = read_page ? uint(bytes[source + channel]) : uint(grid.background);
                    model[target + channel * plane] = lut[value];
                }
            }
        }
    }
}

kernel void tiling_copy(
    device const uint* args_raw [[buffer(0)]],
    device uchar* bytes [[buffer(1)]],
    device float* floats [[buffer(2)]],
    device const float* model [[buffer(3)]],
    constant int& record_index [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 num_tg [[threadgroups_per_grid]]
) {
    device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
    const Record rec = get_record(args_raw, record_index);
    const TileGrid grid = rec.grid;
    int first_column = rec.a[0], first_row = rec.a[1], real = rec.a[2];
    int tiles = rec.a[10], model_w = rec.a[11], model_h = rec.a[12];
    int width = grid.width * grid.scale, height = grid.height * grid.scale;
    int core_w = (grid.tile_w - 2 * grid.context) * grid.scale;
    int core_h = (grid.tile_h - 2 * grid.context) * grid.scale;
    int stride = (model_w - 2 * grid.context) * grid.scale;
    uint plane = uint(stride * (model_h - 2 * grid.context) * grid.scale);
    int even_scale = grid.even != 0 ? grid.scale : 0;
    bool flush = grid.flush_edges != 0;
    uint channels = uint(grid.output_channels);
    for (uint slot = tg.y; slot < uint(real); slot += num_tg.y) {
        uint tile = uint(first_column) + slot;
        int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, width,
                               core_w, grid.step_x * grid.scale, flush, even_scale);
        int top = tile_origin(grid.row + first_row + int(tile / uint(grid.columns)), grid.page_rows, height,
                              core_h, grid.step_y * grid.scale, flush, even_scale);
        int valid_width = min(core_w, width - left), valid_height = min(core_h, height - top);
        uint core_pixels = uint(core_w * core_h);
        for (uint pixel = gid.x; pixel < core_pixels; pixel += num_tg.x * 256u) {
            int x = int(pixel % uint(core_w)), y = int(pixel / uint(core_w));
            if (x >= valid_width || y >= valid_height) continue;
            uint source = uint(tiles) + slot * channels * plane + uint(y * stride + x);
            uint target = (uint(top + y) * uint(width) + uint(left + x)) * channels;
            if (channels == 3u && grid.raw == 0) {
                uint out_off = uint(hdr->header[3]) + target;
                float r = clamp(model[source], 0.0f, 1.0f) * 255.0f;
                float g = clamp(model[source + plane], 0.0f, 1.0f) * 255.0f;
                float b = clamp(model[source + 2u * plane], 0.0f, 1.0f) * 255.0f;
                bytes[out_off] = uchar(uint(rint(r)));
                bytes[out_off + 1u] = uchar(uint(rint(g)));
                bytes[out_off + 2u] = uchar(uint(rint(b)));
            } else {
                for (uint channel = 0; channel < channels; ++channel) {
                    store_pixel(hdr, bytes, floats, target + channel, model[source + channel * plane], grid.raw != 0);
                }
            }
        }
    }
}

struct AxisWeight {
    int offset;
    float weight;
    bool alone;
};

static inline bool is_clear(int distance, int shared_pixels, const TileGrid grid) {
    return distance >= shared_pixels ||
           (grid.centered != 0 &&
            centered_ramp(shared_pixels - 1 - distance, shared_pixels, grid.scale) == 0.0f);
}

static inline AxisWeight axis_weight(
    const TileGrid grid,
    int position,
    int tile,
    int count,
    int length,
    int core,
    int step,
    int overlap,
    int last_overlap
) {
    bool flush = grid.flush_edges != 0;
    int even_scale = grid.even != 0 ? grid.scale : 0;
    int origin = tile_origin(tile, count, length, core, step, flush, even_scale);
    int offset = position - origin;
    float weight =
        grid.even != 0
            ? even_feather(position, origin, tile, count, length, core, grid.scale, grid.centered != 0)
        : grid.centered != 0
            ? centered_feather(offset, core, overlap, last_overlap, grid.scale, tile, count)
            : feather(offset, min(core, length - origin), overlap, tile > 0, tile + 1 < count);
    int previous = tile_origin(tile - 1, count, length, core, step, flush, even_scale);
    int next = tile_origin(tile + 1, count, length, core, step, flush, even_scale);
    bool alone = weight == 1.0f &&
                 (tile == 0 || is_clear(offset, core - (origin - previous), grid)) &&
                 (tile + 1 >= count || is_clear(core - 1 - offset, core - (next - origin), grid));
    return AxisWeight{offset, weight, alone};
}

kernel void tiling_blend(
    device const uint* args_raw [[buffer(0)]],
    device uchar* bytes [[buffer(1)]],
    device float* floats [[buffer(2)]],
    device const float* model [[buffer(3)]],
    constant int& record_index [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup AxisWeight row_weights[BLEND_ROWS];
    device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
    const Record rec = get_record(args_raw, record_index);
    const TileGrid grid = rec.grid;
    int first = rec.a[0], real = rec.a[1];
    int left = rec.a[2], top = rec.a[3], region_width = rec.a[4], region_height = rec.a[5];
    int tiles_offset = rec.a[10], model_w = rec.a[11], model_h = rec.a[12];
    int width = grid.width * grid.scale, height = grid.height * grid.scale;
    int core_w = (grid.tile_w - 2 * grid.context) * grid.scale;
    int core_h = (grid.tile_h - 2 * grid.context) * grid.scale;
    int overlap = grid.overlap * grid.scale;
    int step_x = grid.step_x * grid.scale, step_y = grid.step_y * grid.scale;
    bool flush = grid.flush_edges != 0, strips = grid.strip_height != 0;
    int even_scale = grid.even != 0 ? grid.scale : 0;
    int stride = (model_w - 2 * grid.context) * grid.scale;
    int last_left = tile_origin(grid.page_columns - 1, grid.page_columns, width, core_w, step_x, flush, 0);
    int last_top = tile_origin(grid.page_rows - 1, grid.page_rows, height, core_h, step_y, flush, 0);
    int last_overlap_x = flush && grid.page_columns > 1 ? core_w - (last_left - (grid.page_columns - 2) * step_x) : overlap;
    int last_overlap_y = flush && grid.page_rows > 1 ? core_h - (last_top - (grid.page_rows - 2) * step_y) : overlap;
    uint plane = uint(stride * (model_h - 2 * grid.context) * grid.scale);
    uint channels = uint(grid.output_channels);
    uint sums = uint(hdr->header[1]), weights = uint(hdr->header[2]);
    int me = int(lane);
    int block_x = left + int(tg.x) * 256, x = block_x + me;
    int block_y = top + int(tg.y) * BLEND_ROWS;
    int block_right = min(block_x + 256, left + region_width);
    int block_bottom = min(block_y + BLEND_ROWS, top + region_height);

    for (int slot = 0; slot < real; ++slot) {
        int column = grid.column + (first + slot) % grid.columns;
        int row = grid.row + (first + slot) / grid.columns;
        int tile_left = tile_origin(column, grid.page_columns, width, core_w, step_x, flush, even_scale);
        int tile_top = tile_origin(row, grid.page_rows, height, core_h, step_y, flush, even_scale);
        int y_begin = max(block_y, tile_top), y_end = min(block_bottom, tile_top + core_h);
        if (y_begin >= y_end || tile_left >= block_right || tile_left + core_w <= block_x) continue;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (y_begin + me < y_end) {
            row_weights[me] = axis_weight(grid, y_begin + me, row, grid.page_rows, height, core_h, step_y,
                                          overlap, last_overlap_y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (x >= block_right || x < tile_left || x >= tile_left + core_w) continue;
        AxisWeight wx = axis_weight(grid, x, column, grid.page_columns, width, core_w, step_x, overlap, last_overlap_x);
        if (wx.weight == 0.0f) continue;
        for (int y = y_begin; y < y_end; ++y) {
            AxisWeight wy = row_weights[y - y_begin];
            float weight = wy.weight * wx.weight;
            if (weight == 0.0f) continue;
            bool direct = strips && wx.alone && wy.alone;
            uint pixel = uint(strips && !direct ? y % grid.strip_height : y) * uint(width) + uint(x);
            uint source = uint(tiles_offset) + uint(slot) * channels * plane + uint(wy.offset * stride + wx.offset);
            for (uint channel = 0; channel < channels; ++channel) {
                float value = model[source + plane * channel];
                uint to = pixel * channels + channel;
                if (direct) {
                    store_pixel(hdr, bytes, floats, to, value, false);
                } else {
                    floats[sums + to] = floats[sums + to] + value * weight;
                }
            }
            if (!direct) {
                floats[weights + pixel] = floats[weights + pixel] + weight;
            }
        }
    }
}

kernel void tiling_finish(
    device const uint* args_raw [[buffer(0)]],
    device uchar* bytes [[buffer(1)]],
    device float* floats [[buffer(2)]],
    device const float* model [[buffer(3)]],
    constant int& record_index [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 num_tg [[threadgroups_per_grid]]
) {
    (void)model;
    device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
    const Record rec = get_record(args_raw, record_index);
    const TileGrid grid = rec.grid;
    uint pixels = uint(grid.width * grid.height * grid.scale * grid.scale);
    uint channels = uint(grid.output_channels);
    uint sums = uint(hdr->header[1]), weights = uint(hdr->header[2]);
    for (uint pixel = gid.x; pixel < pixels; pixel += num_tg.x * 256u) {
        float weight = floats[weights + pixel];
        for (uint channel = 0; channel < channels; ++channel) {
            uint index = pixel * channels + channel;
            store_pixel(hdr, bytes, floats, index, weight > 0.0f ? floats[sums + index] / weight : 0.0f, grid.raw != 0);
        }
    }
}

kernel void tiling_finish_strip(
    device const uint* args_raw [[buffer(0)]],
    device uchar* bytes [[buffer(1)]],
    device float* floats [[buffer(2)]],
    device const float* model [[buffer(3)]],
    constant int& record_index [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 num_tg [[threadgroups_per_grid]]
) {
    (void)model;
    device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
    const Record rec = get_record(args_raw, record_index);
    const TileGrid grid = rec.grid;
    int y_start = rec.a[0], rows = rec.a[1];
    int width = grid.width * grid.scale;
    uint channels = uint(grid.output_channels);
    uint sums = uint(hdr->header[1]), weights = uint(hdr->header[2]);
    int x0 = int(gid.x);
    int x_stride = int(num_tg.x) * 256;
    for (int local_y = int(tg.y); local_y < rows; local_y += int(num_tg.y)) {
        int y = y_start + local_y;
        int ring_y = grid.strip_height != 0 ? y % grid.strip_height : y;
        uint ring_row = uint(ring_y) * uint(width);
        uint out_row = uint(y) * uint(width);
        for (int x = x0; x < width; x += x_stride) {
            uint ring_pixel = ring_row + uint(x);
            uint out_pixel = out_row + uint(x);
            float weight = floats[weights + ring_pixel];
            if (weight == 0.0f) continue;
            floats[weights + ring_pixel] = 0.0f;
            for (uint channel = 0; channel < channels; ++channel) {
                uint from = sums + ring_pixel * channels + channel;
                store_pixel(hdr, bytes, floats, out_pixel * channels + channel, floats[from] / weight, grid.raw != 0);
                floats[from] = 0.0f;
            }
        }
    }
}
