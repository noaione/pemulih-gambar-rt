// The windows of DAT2's spatial attention: 256 tokens, 8x32 for the first three heads and 32x8 for the
// others. `kernelSize` is the window width, `channelOffset` the first head of the dispatch, and `scratch` is
// 1 if the windows are shifted by half their size. Work goes over the windows, then three heads, then
// `parts` workgroups each.
const int TOKENS = 256;
const int SIDE = 32;                               // the image is padded to multiples of this
const float ATTENTION_SCALE = 0.18257418583505536; // 30^-0.5
const float MASKED = -100.0;

int batch, head;
ivec2 window, origin, padded;

void setWindow(int group, int parts) {
    window = ivec2(op.kernelSize, TOKENS / op.kernelSize);
    padded = (ivec2(op.w, op.h) + SIDE - 1) / SIDE * SIDE;
    ivec2 count = padded / window;
    int index = group / (3 * parts);
    head = op.channelOffset + group / parts % 3;
    batch = index / (count.x * count.y);
    origin = ivec2(index % count.x, index / count.x % count.y) * window;
}
ivec2 cellOf(int token) { return ivec2(token % window.x, token / window.x); }
// Image position of a token. Those outside the image are zero, but keep their share of the softmax.
ivec2 position(int token) {
    ivec2 at = origin + cellOf(token) + window / 2 * op.scratch;
    return at - padded * ivec2(greaterThanEqual(at, padded));
}
bool inside(ivec2 at) { return at.x < op.w && at.y < op.h; }
int pixelAt(ivec2 at) { return (batch * op.h + at.y) * op.w + at.x; }
// Shifted windows wrap around the image; tokens only attend within their own region.
ivec2 region(ivec2 cell) {
    ivec2 at = origin + cell;
    return ivec2(greaterThanEqual(at, padded - window)) + ivec2(greaterThanEqual(at, padded - window / 2));
}
bool masked(ivec2 query, ivec2 key) { return op.scratch != 0 && any(notEqual(region(query), region(key))); }
// Entry of the position bias table [945][head].
int biasEntry(ivec2 query, ivec2 key) {
    ivec2 apart = query - key + window - 1;
    return apart.y * (2 * window.x - 1) + apart.x;
}
