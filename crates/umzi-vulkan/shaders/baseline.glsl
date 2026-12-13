#include "buffers.glsl"
layout(local_size_x = 128) in;
// NCHW output C,H,W and input I,R,S. O is the output offset, A/B/D/E are input offsets.
// The remaining words are operation arguments supplied by Graph::op.
layout(push_constant) uniform Params {
    int op, count, C, H, W, I, R, S, N, O, A, B, D, E;
    int a, b, d, e, f, g, j, k, l, m;
};
float wt(int off, int i) { return uintBitsToFloat(packed[off + i]); }
float mish(float x) { return x * tanh(log(1. + exp(min(x, 20.)))); }
int reflectAt(int x, int size) { return x < 0 ? -x : x >= size ? max(0, 2 * size - 2 - x) : x; }
float leaky(float x) { return max(x, 0.1 * x); }
float sigmoid(float x) { return 1. / (1. + exp(-x)); }
int i, area, p, x, y, c, n, base, src;
float modelOperation();
void main() {
    i = groupIndex() * 128 + int(gl_LocalInvocationIndex);
    if (i >= count) return;
    area = H * W, p = i % area, x = p % W, y = p / W, c = i / area % C, n = i / area / C;
    base = A + n * I * R * S, src = base + c * R * S;
    float v = 0.;
    switch (op) {
        case 1: // Conv
        {
            // layout bits: OHWI, packed FP16, depthwise, no bias, two input channels per group.
            bool dw = (f & 4) != 0;
            int channels = dw ? 1 : (f & 16) != 0 ? 2 : I;
            for (int r = 0; r < a; r++) {
                int yy = y + r - a / 2;
                if (yy < 0 || yy >= R) continue;
                for (int s = 0; s < b; s++) {
                    int xx = x + s - b / 2;
                    if (xx < 0 || xx >= S) continue;
                    for (int z = 0; z < channels; z++) {
                        int q = (f & 1) != 0 ? ((c * a + r) * b + s) * channels + z
                                             : ((c * channels + z) * a + r) * b + s;
                        float w = (f & 2) != 0 ? weight(d * 4, q) : wt(d, q);
                        int channel = dw ? c : (f & 16) != 0 ? c / 2 * 2 + z : z;
                        v += data[base + (channel * R + yy) * S + xx] * w;
                    }
                }
            }
            if ((f & 8) == 0) v += wt(e, c);
            break;
        }
        case 2: // Shuffle
            v = data[base + ((c * a * a + (y % a) * a + x % a) * R + y / a + b) * S + x / a + b];
            break;
        case 3: // Add
            v = data[A + i] + data[B + i];
            break;
        case 4: // ReflectPad
            if (c < I) v = data[src + reflectAt(y - a, R) * S + reflectAt(x - a, S)];
            break;
        case 5: // Silu
            v = data[A + i] * sigmoid(data[A + i]);
            break;
        case 7: // Join
            if (c < a)
                v = data[src + p];
            else if (c < a + b)
                v = data[B + (n * b + c - a) * area + p];
            break;
        case 8: // LayerNorm
        {
            float mean = 0., var = 0.;
            if (d == 0) {
                for (int z = 0; z < C; z++) mean += data[base + z * area + p];
                mean /= C;
            }
            for (int z = 0; z < C; z++) {
                float u = data[base + z * area + p] - mean;
                var += u * u;
            }
            v = (data[A + i] - mean) * inversesqrt(var / C + (e == 0 ? 1e-6 : intBitsToFloat(e))) * wt(a, c) +
                (b < 0 ? 0. : wt(b, c));
            break;
        }
        case 9: // MishScaledResidual
            v = mish(data[A + i]) * wt(a, c) + data[B + i];
            break;
        case 12: // Slice
            v = data[src + a * area + p];
            break;
        case 13: // MishInception
        {
            int z = c - C + 3 * a;
            float u = z < 0 ? data[src + C * area + p]
                            : data[(z < a       ? B
                                    : z < 2 * a ? D
                                                : E) +
                                   (n * a + z % a) * area + p];
            v = mish(data[src + p]) * u;
            break;
        }
        case 15: // Mish
            v = mish(data[A + i]);
            break;
        case 17: // MishGate
            v = mish(data[src + p]) *
                (c < C - a ? data[src + C * area + p] : data[B + (n * a + c - C + a) * area + p]);
            break;
        case 20: // RmsNorm
        {
            float sum = 0.;
            for (int z = 0; z < C; z++) {
                float u = data[base + z * area + p];
                sum += u * u;
            }
            float den = sqrt(sum) * (d == 0 ? inversesqrt(float(C)) : wt(a, 2 * C + 1)) +
                        (d == 0 ? (e == 0 ? 1e-6 : intBitsToFloat(e)) : wt(a, 2 * C));
            v = data[A + i] / den * wt(a, c) + wt(b, c);
            break;
        }
        // Orthonormal real DFT with separate real and imaginary channel planes.
        case 21: // DftRows
        {
            for (int z = 0; z < S; z++) {
                float t = -6.28318530718 * float((z * x) % S) / S;
                v += data[base + ((c % I) * R + y) * S + z] * (c < I ? cos(t) : sin(t));
            }
            v *= inversesqrt(float(S));
            break;
        }
        case 22: // DftColumns
        {
            for (int z = 0; z < R; z++) {
                float t = (a == 0 ? -1. : 1.) * 6.28318530718 * float((z * y) % R) / R;
                int q = base + ((c % (I / 2)) * R + z) * S + x;
                vec2 u = vec2(data[q], data[q + I / 2 * R * S]);
                v += dot(u, c < I / 2 ? vec2(cos(t), -sin(t)) : vec2(sin(t), cos(t)));
            }
            v *= inversesqrt(float(R));
            break;
        }
        case 23: // InverseRows
        {
            for (int z = 0; z < S; z++) {
                float t = 6.28318530718 * float((z * x) % W) / W;
                int q = src + y * S + z;
                v += (data[q] * cos(t) - data[q + C * R * S] * sin(t)) * (z == 0 || 2 * z == W ? 1. : 2.);
            }
            // Packed real inverse mixes the imaginary endpoint bins into the opposite real bins.
            if (a != 0) {
                int imag = src + y * S + C * R * S;
                v -= data[imag + S - 1] + ((x & 1) == 0 ? data[imag] : -data[imag]);
            }
            v *= inversesqrt(float(W));
            break;
        }
        case 24: // SpectralGelu
        {
            float u = data[base + ((c % (C / 2)) * 2 + c / (C / 2)) * area + p];
            float z = abs(u) * .70710678118, t = 1. / (1. + .3275911 * z);
            float erf = 1. - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t +
                              .254829592) *
                                 t * exp(-z * z);
            v = u * .5 * (1. + sign(u) * erf);
            break;
        }
        case 25: // SiluGate
            v = data[src + p] * sigmoid(data[src + p]) *
                (c < C - a ? data[src + C * area + p] : data[B + (n * a + c - C + a) * area + p]);
            break;

        default:
            v = modelOperation();
    }
    data[O + i] = v;
}
