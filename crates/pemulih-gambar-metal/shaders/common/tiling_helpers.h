#pragma once

#include "math.h"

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
