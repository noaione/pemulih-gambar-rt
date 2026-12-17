//! Graph builders for `common/token_ops.comp`, the portable operations of transformer blocks whose
//! features are NHWC with each head of 30 channels in 32 slots. Models register [`PIPELINE`] as their
//! extra pipeline number [`PIPE`].

use pemulih_gambar_vulkan::shaders;

use super::nhwc::{ExtraPipeline, Graph, Push, Tensor, WorkSize};
use super::upscale::tiles;

pub(in crate::kernels) const PIPE: usize = 0;
pub(in crate::kernels) const PIPELINE: ExtraPipeline = ExtraPipeline {
    fp32: shaders::COMMON_TOKEN_OPS,
    mixed: shaders::COMMON_TOKEN_OPS_HALF,
    fp16: shaders::COMMON_TOKEN_OPS_HALF,
    coopmat: None,
};

// Kinds of `common/token_ops.comp`.
const NORM: i32 = 0;
pub(in crate::kernels) const WINDOW: i32 = 1;
const DEPTHWISE: i32 = 2;
const ROW_SUM: i32 = 3;
const CHANNEL_MAP: i32 = 4;
const GRAM: i32 = 5;
const SOFTMAX: i32 = 6;
pub(in crate::kernels) const APPLY: i32 = 7;
pub(in crate::kernels) const INTERACT_SPATIAL: i32 = 8;
pub(in crate::kernels) const INTERACT_CHANNEL: i32 = 9;

/// Partial sums per head for channel attention, `SPLITS` in the shaders.
pub(in crate::kernels) const GRAM_SPLITS: i32 = 128;
/// FP32 values per partial sum, `PARTIAL` in the shaders.
const GRAM_PARTIAL: i32 = 1088;

/// Work groups for one invocation per token, or per four channels of each token.
pub(in crate::kernels) fn per_token(g: &Graph, x: Tensor) -> WorkSize {
    WorkSize::Groups(tiles(g.batch() * x.h * x.w, 64))
}
pub(in crate::kernels) fn per_quad(g: &Graph, x: Tensor) -> WorkSize {
    WorkSize::Groups(tiles(g.batch() * x.h * x.w * (x.c / 4), 64))
}

/// An operation whose output has the shape of the first input.
pub(in crate::kernels) fn token_op(
    g: &mut Graph,
    kind: i32,
    inputs: &[Tensor],
    work: WorkSize,
    weights: [usize; 2],
    stage: usize,
) -> Tensor {
    let x = inputs[0];
    let set = |p: &mut Push| p.weights = [weights[0] as i32, weights[1] as i32, 0, 0];
    g.dispatch(
        Some(PIPE),
        kind,
        inputs,
        x.c,
        x.h,
        x.w,
        false,
        work,
        stage,
        set,
    )
}

/// LayerNorm with the byte offsets of its scale and shift.
pub(in crate::kernels) fn norm(
    g: &mut Graph,
    x: Tensor,
    weights: [usize; 2],
    epsilon: f32,
    stage: usize,
) -> Tensor {
    let work = per_token(g, x);
    let set = |p: &mut Push| {
        p.weights = [weights[0] as i32, weights[1] as i32, 0, 0];
        p.scratch = epsilon.to_bits() as i32;
    };
    g.dispatch(
        Some(PIPE),
        NORM,
        &[x],
        x.c,
        x.h,
        x.w,
        false,
        work,
        stage,
        set,
    )
}

/// 3x3 depthwise convolution with FP32 parameters, optionally followed by GELU.
pub(in crate::kernels) fn depthwise(
    g: &mut Graph,
    x: Tensor,
    weight: usize,
    bias: Option<usize>,
    gelu: bool,
    stage: usize,
) -> Tensor {
    let work = per_quad(g, x);
    let set = |p: &mut Push| {
        p.weights = [weight as i32, bias.map_or(-1, |b| b as i32), 0, 0];
        p.kernel_size = i32::from(gelu);
    };
    g.dispatch(
        Some(PIPE),
        DEPTHWISE,
        &[x],
        x.c,
        x.h,
        x.w,
        false,
        work,
        stage,
        set,
    )
}

/// FP32 sums of each channel over each row.
pub(in crate::kernels) fn row_sums(g: &mut Graph, x: Tensor, stage: usize) -> Tensor {
    let work = WorkSize::Groups(tiles(g.batch() * x.h * (x.c / 4), 64));
    g.dispatch(
        Some(PIPE),
        ROW_SUM,
        &[x],
        x.c,
        x.h,
        1,
        true,
        work,
        stage,
        |_| {},
    )
}

/// `sigmoid(W2 GELU(W1 mean))` with `hidden` channels between, from partial sums `[n][parts][c]` over
/// `pixels`. `gate` has both matrices; slot 30 of the mean is 1.
pub(in crate::kernels) fn channel_map(
    g: &mut Graph,
    sums: Tensor,
    pixels: i32,
    hidden: i32,
    gate: [usize; 2],
    stage: usize,
) -> Tensor {
    let work = WorkSize::Groups(g.batch());
    let set = |p: &mut Push| {
        p.weights = [gate[0] as i32, gate[1] as i32, tiles(hidden, 4), 0];
        p.kernel_size = hidden;
        p.scratch = pixels;
    };
    g.dispatch(
        Some(PIPE),
        CHANNEL_MAP,
        &[sums],
        sums.c,
        1,
        1,
        true,
        work,
        stage,
        set,
    )
}

/// Size of the partial sums for channel attention.
pub(in crate::kernels) const fn gram_size(heads: i32) -> i32 {
    heads * GRAM_SPLITS * GRAM_PARTIAL
}

/// The partial sums from `[q, k]`, or `[q, k, v]` for [`channel_softmax`] with sums.
pub(in crate::kernels) fn gram(g: &mut Graph, qkv: &[Tensor], stage: usize) -> Tensor {
    let heads = qkv[0].c / 32;
    let work = WorkSize::Groups(g.batch() * heads * GRAM_SPLITS);
    g.dispatch(
        Some(PIPE),
        GRAM,
        qkv,
        gram_size(heads),
        1,
        1,
        true,
        work,
        stage,
        |_| {},
    )
}

/// The channel attention matrices from the partial sums, and the sums of the attention output over all
/// tokens, which are only valid if those of V are in `sums`.
pub(in crate::kernels) fn channel_softmax(
    g: &mut Graph,
    sums: Tensor,
    heads: i32,
    temperature: usize,
    stage: usize,
) -> (Tensor, Tensor) {
    let work = WorkSize::Groups(g.batch() * heads);
    let set = |p: &mut Push| {
        p.weights[0] = temperature as i32;
        p.kernel_size = heads;
    };
    g.dispatch_pair(
        Some(PIPE),
        SOFTMAX,
        &[sums],
        (heads * 1024, 1, 1, false),
        (heads * 32, 1, 1, true),
        work,
        stage,
        set,
    )
}
