// Main function of the kernels that end with the sums for channel attention: after `ffn(w)` left the
// normalized tokens in tile A, stores V at outputOffset and adds up Q^T K and the squared norms of Q and K
// at offsets.w. Define QUERY_WEIGHTS, KEY_WEIGHTS and VALUE_WEIGHTS, the byte offsets of the [S][S]
// matrices. VALUE_SUMS puts the sums of V in the last row of the Gram matrix, whose channel is a spare slot.
const int SPLITS = 128;   // partial sums per head, as in token_ops.comp
const int PARTIAL = 1088; // floats each

// Adds to `norms` this invocation's share of the squared norms of the head's channels in tile B.
void addNorms(inout vec2 norms) {
    vec2 sum = vec2(0);
    [[unroll]] for (int i = 0; i < 32; ++i) {
        vec2 v = tilePair(TILE_B, lane() / 16 * 32 + i, 16 * head() + lane() % 16);
        sum += v * v;
    }
    norms += sum + subgroupShuffleXor(sum, 16u);
}

#ifdef VALUE_SUMS
void addValues(inout vec2 values) {
    vec2 sum = vec2(0);
    [[unroll]] for (int i = 0; i < 32; ++i)
        sum += tilePair(TILE_B, lane() / 16 * 32 + i, 16 * head() + lane() % 16);
    values += sum + subgroupShuffleXor(sum, 16u);
}
#endif

// A workgroup handles every SPLITS-th tile and adds to one set of partial sums. The Gram matrix stays in
// the buffer between tiles to free registers.
void main() {
    int batch = groupIndex() / SPLITS, split = groupIndex() % SPLITS;
    if (batch >= op.batch) return;
    int side = subgroup() % 2;
    int to = op.offsets.w / 8 + ((batch * HEADS + head()) * SPLITS + split) * (PARTIAL / 4);
    vec2 norms = vec2(0); // of Q in the first subgroup of a head, and of K in the second
#ifdef VALUE_SUMS
    vec2 values = vec2(0);
#endif
    if (split >= windowCount()) {
        [[unroll]] for (int j = 0; j < 2; ++j)
            coopMatStore(FLOAT_SUM(0.0), parked, uint(to + side * M * 8 + 4 * j), 8u, ROW_MAJOR);
    }
    for (int index = split; index < windowCount(); index += SPLITS) {
        Window w = windowAt(batch, index);
        ffn(w);
        SUM sum[2][2];
        CLEAR(sum)
        MULTIPLY(sum, VALUE_WEIGHTS)
        STORE_TILE(TILE_B, sum)
        barrier();
        writePlane(TILE_B, op.outputOffset, w);
#ifdef VALUE_SUMS
        if (side == 0) addValues(values);
#endif
        CLEAR(sum)
        MULTIPLY(sum, QUERY_WEIGHTS)
        barrier();
        STORE_TILE(TILE_B, sum)
        barrier();
        if (side == 0) addNorms(norms);
        // The columns of 16 channels, for this subgroup's rows of Q^T K.
        LEFT q[4];
        [[unroll]] for (int step = 0; step < 4; ++step)
            coopMatLoad(q[step], tile, tileMatrix(TILE_B, M * step, 2 * head() + side), TILE_STRIDE,
                        COLUMN_MAJOR);
        CLEAR(sum)
        MULTIPLY(sum, KEY_WEIGHTS)
        barrier();
        STORE_TILE(TILE_B, sum)
        barrier();
        if (side == 1) addNorms(norms);
        [[unroll]] for (int j = 0; j < 2; ++j) {
            uint at = uint(to + side * M * 8 + 4 * j);
            FLOAT_SUM gram = FLOAT_SUM(0.0);
            if (index != split) coopMatLoad(gram, parked, at, 8u, ROW_MAJOR);
            [[unroll]] for (int step = 0; step < 4; ++step) {
                RIGHT k;
                coopMatLoad(k, tile, tileMatrix(TILE_B, M * step, 2 * head() + j), TILE_STRIDE, ROW_MAJOR);
                gram = coopMatMulAdd(q[step], k, gram);
            }
            coopMatStore(gram, parked, at, 8u, ROW_MAJOR);
        }
        BUFFER_BARRIER;
    }
    if (lane() < 16) floatPairs[to * 2 + 512 + 16 * side + lane()] = norms;
#ifdef VALUE_SUMS
    BUFFER_BARRIER;
    if (side == 0 && lane() < 16) floatPairs[to * 2 + 31 * 16 + lane()] = values;
#endif
}
