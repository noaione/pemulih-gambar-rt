// Tanh fit of the exact GELU, for the FP16 kernels.
float fastGelu(float x) {
    float x2 = min(x * x, 100.0);
    return 0.5 * x * (1.0 + tanh(x * (0.797704294 + x2 * (0.0368194288 - 0.000320606758 * x2))));
}
vec2 fastGelu(vec2 x) { return vec2(fastGelu(x.x), fastGelu(x.y)); }
