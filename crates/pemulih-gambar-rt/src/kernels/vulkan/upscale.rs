//! Graph builders for `common/upscale_ops.comp`.

use super::nhwc::{Graph, Push, Tensor, WorkSize};
use super::pack::Offsets;

// Kinds of `common/upscale_ops.comp`.
const PACK: i32 = 0;
const RGB: i32 = 1;
pub(in crate::kernels) const SILU: i32 = 2;
const LEAKY: i32 = 3;
pub(in crate::kernels) const GELU: i32 = 4;
pub(in crate::kernels) const SPAN_GATE: i32 = 5;
pub(in crate::kernels) const CONCAT: i32 = 6;
const ADD: i32 = 7;
const NEAREST: i32 = 8;
const SHUFFLE: i32 = 9;

/// How many tiles of `tile` pixels cover `extent`.
pub(in crate::kernels) fn tiles(extent: i32, tile: i32) -> i32 {
    (extent - 1) / tile + 1
}

/// Push-constant weights of a fused convolution kernel: the filter and its bias.
pub(in crate::kernels) fn filter(filter: Offsets) -> [i32; 4] {
    [
        filter.weight as i32,
        filter.bias.map_or(-1, |b| b as i32),
        0,
        0,
    ]
}

fn quads(g: &Graph, c: i32, h: i32, w: i32) -> WorkSize {
    WorkSize::Groups(tiles(g.batch() * h * w * (c / 4), 64))
}

/// Planar RGB to NHWC with `c` channels, unshuffled by `factor` after reflect padding. `mean` is
/// the weight offset of an FP32 RGB mean to subtract.
pub(in crate::kernels) fn pack(
    g: &mut Graph,
    x: Tensor,
    c: i32,
    factor: i32,
    mean: Option<usize>,
    stage: usize,
) -> Tensor {
    let (h, w) = (tiles(x.h, factor), tiles(x.w, factor));
    let work = quads(g, c, h, w);
    g.custom(PACK, &[x], c, h, w, work, stage, |p| {
        p.kernel_size = factor;
        p.weights[0] = mean.map_or(-1, |m| m as i32);
    })
}

/// NHWC to planar RGB of size `out` through a pixel shuffle of `factor`, plus `mean`.
pub(in crate::kernels) fn unpack(
    g: &mut Graph,
    x: Tensor,
    factor: i32,
    out: (i32, i32),
    mean: Option<usize>,
    stage: usize,
) -> Tensor {
    let work = WorkSize::PlanarRgbElements;
    g.custom(RGB, &[x], 3, out.0, out.1, work, stage, |p| {
        p.kernel_size = factor;
        p.weights[0] = mean.map_or(-1, |m| m as i32);
    })
}

/// `common/conv_tail.comp`: the last convolution and [`unpack`] in one kernel.
pub(in crate::kernels) fn conv_tail(
    g: &mut Graph,
    pipe: usize,
    x: Tensor,
    weights: Offsets,
    factor: i32,
    out: (i32, i32),
    stage: usize,
) -> Tensor {
    let work = WorkSize::Groups(g.batch() * tiles(x.h, 16) * tiles(x.w, 16));
    let set = |p: &mut Push| {
        p.weights = filter(weights);
        // The shader tiles the input, so `h` and `w` are its size and the output's go elsewhere.
        (p.h, p.w) = (x.h, x.w);
        (p.kernel_size, p.channel_offset) = out;
        p.scratch = factor;
    };
    g.dispatch(Some(pipe), 0, &[x], 3, out.0, out.1, true, work, stage, set)
}

/// An operation whose output has the spatial size of its inputs and `c` channels.
pub(in crate::kernels) fn pointwise(
    g: &mut Graph,
    kind: i32,
    inputs: &[Tensor],
    c: i32,
    stage: usize,
) -> Tensor {
    let (h, w) = (inputs[0].h, inputs[0].w);
    let work = quads(g, c, h, w);
    g.custom(kind, inputs, c, h, w, work, stage, |_| {})
}

/// Leaky ReLU.
pub(in crate::kernels) fn leaky(g: &mut Graph, x: Tensor, slope: f32, stage: usize) -> Tensor {
    let work = quads(g, x.c, x.h, x.w);
    g.custom(LEAKY, &[x], x.c, x.h, x.w, work, stage, |p| {
        p.scratch = slope.to_bits() as i32;
    })
}

/// `x * scale + y`.
pub(in crate::kernels) fn add_scaled(
    g: &mut Graph,
    x: Tensor,
    scale: f32,
    y: Tensor,
    stage: usize,
) -> Tensor {
    let work = quads(g, x.c, x.h, x.w);
    g.custom(ADD, &[x, y], x.c, x.h, x.w, work, stage, |p| {
        p.scratch = scale.to_bits() as i32;
    })
}

/// Nearest-neighbour 2x upsampling.
pub(in crate::kernels) fn nearest(g: &mut Graph, x: Tensor, stage: usize) -> Tensor {
    let (h, w) = (2 * x.h, 2 * x.w);
    let work = quads(g, x.c, h, w);
    g.custom(NEAREST, &[x], x.c, h, w, work, stage, |_| {})
}

/// 2x pixel shuffle.
pub(in crate::kernels) fn shuffle(g: &mut Graph, x: Tensor, stage: usize) -> Tensor {
    let (c, h, w) = (x.c / 4, 2 * x.h, 2 * x.w);
    let work = quads(g, c, h, w);
    g.custom(SHUFFLE, &[x], c, h, w, work, stage, |_| {})
}
