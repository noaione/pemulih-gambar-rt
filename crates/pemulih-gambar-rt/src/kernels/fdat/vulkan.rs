//! FDAT on the shared NHWC Vulkan runtime. Each attention head of 30 channels takes 32 slots. With
//! cooperative matrices, the block steps run fused on tiles of 64 tokens (`fdat/window.comp`).

use std::sync::Arc;

use pemulih_gambar_common::schema::{FDAT_HEAD_DIM, FDAT_WINDOW, FdatLayoutSpec};
use pemulih_gambar_common::{ModelFamily, ModelInfo, ModelPackage, TilingConstraints};
use pemulih_gambar_vulkan::shaders;

use super::{FdatShape, GRAM_SPLITS, SUPPORTED_HEADS, minimum_size};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::vulkan::nhwc::{
    ExtraPipeline, Graph, NhwcModel, NhwcSession, Push, Tensor, WeightPrecision, WorkSize,
};
use crate::kernels::vulkan::pack::{Offsets, Packer, read_f32};
use crate::kernels::vulkan::upscale::{self, tiles};
use crate::session::SessionOptions;

const STAGE_IO: usize = 0;
const STAGE_ATTENTION: usize = 1;
const STAGE_BRANCH: usize = 2;
const STAGE_CHANNEL: usize = 3;
const STAGE_PROJECT: usize = 4;
const STAGE_PROJECT_CHANNEL: usize = 5;
const STAGE_FFN_ATTENTION: usize = 6;
const STAGE_FFN_GRAM: usize = 7;
const STAGE_CONV: usize = 8;
const STAGE_UPSAMPLE: usize = 9;
const STAGE_FFN: usize = 10;
const STAGE_NAMES: [&str; 11] = [
    "gpu_io_ns",
    "gpu_attention_ns",
    "gpu_branch_ns",
    "gpu_channel_ns",
    "gpu_project_ns",
    "gpu_project_channel_ns",
    "gpu_ffn_attention_ns",
    "gpu_ffn_gram_ns",
    "gpu_conv_ns",
    "gpu_upsample_ns",
    "gpu_ffn_ns",
];

const PIPE_TOKENS: usize = 0;
const PIPE_NORM_ATTENTION: usize = 1;
const PIPE_PROJECT: usize = 2;
const PIPE_PROJECT_CHANNEL: usize = 3;
const PIPE_FFN: usize = 4;
const PIPE_FFN_GRAM: usize = 5;
const PIPE_FFN_ATTENTION: usize = 6;
/// Group convolution plus a shortcut of the residual type, stored in that type or in FP16.
const PIPE_CONV: usize = 7;
const PIPE_CONV_HALF: usize = 8;
const PIPE_UPSAMPLE: usize = 9;
const PIPE_BRANCH: usize = 10;

// Kinds of `common/token_ops.comp`.
const NORM: i32 = 0;
const WINDOW: i32 = 1;
const DEPTHWISE: i32 = 2;
const ROW_SUM: i32 = 3;
const CHANNEL_MAP: i32 = 4;
const GRAM: i32 = 5;
const SOFTMAX: i32 = 6;
const APPLY: i32 = 7;
const INTERACT_SPATIAL: i32 = 8;
const INTERACT_CHANNEL: i32 = 9;

/// FP32 values per partial Gram matrix, `PARTIAL` in the shaders.
const GRAM_PARTIAL: usize = 1088;

const fn slot(channel: usize) -> usize {
    let head_dim = FDAT_HEAD_DIM as usize;
    channel / head_dim * 32 + channel % head_dim
}

const fn same(index: usize) -> usize {
    index
}

/// Where the fused kernels find a block's weights.
#[derive(Clone, Copy, Default)]
struct Bundles {
    /// Norm, QKV and bias table.
    attention: usize,
    /// Branch filter, projection and its bias, second norm, channel block map and `fc1`.
    project: usize,
    /// Depthwise filters and `fc2`.
    ffn: usize,
}

/// Where the portable operations find them.
#[derive(Clone, Copy, Default)]
struct Parts {
    norm1: [usize; 2],
    qkv: [Offsets; 3],
    proj: Offsets,
    branch: usize,
    norm2: [usize; 2],
    fc1: Offsets,
    smix: usize,
    fc2: Offsets,
}

#[derive(Clone, Copy, Default)]
struct Block {
    spatial: bool,
    /// Position bias table in spatial blocks, temperatures in channel blocks.
    table: usize,
    /// Both matrices of the channel map in spatial blocks, the spatial map's row in channel blocks.
    gate: [usize; 2],
    bundles: Bundles,
    parts: Parts,
}

struct Weights {
    bytes: Vec<u8>,
    first: Offsets,
    /// FP32 bias of the first convolution, which its FP32-output form needs in every mode.
    first_bias: usize,
    /// The blocks of each group and the convolution after them.
    groups: Vec<(Vec<Block>, Offsets)>,
    after: Offsets,
    up0: Offsets,
    up1: Offsets,
    last: Offsets,
}

/// A padded width and the position of each package channel in it.
type Lanes = (usize, fn(usize) -> usize);

struct Source<'a> {
    data: &'a [u8],
    /// Read position in the package.
    at: usize,
    packer: Packer,
    matrix: bool,
    slots: usize,
}

impl Source<'_> {
    /// The next package tensor; `pack_weights` checked the total size.
    fn next(&mut self, count: usize) -> Vec<f32> {
        let start = self.at.next_multiple_of(256);
        self.at = start + count * 4;
        read_f32(self.data, start, count)
    }

    /// The next `[rows][taps][columns]` tensor with its rows and columns padded.
    fn place(&mut self, [rows, taps, cols]: [usize; 3], to: Lanes, from: Lanes) -> Vec<f32> {
        let mut out = vec![0.0; to.0 * taps * from.0];
        let source = self.next(rows * taps * cols);
        for (i, value) in source.into_iter().enumerate() {
            let (row, tap, col) = (i / (taps * cols), i / cols % taps, i % cols);
            out[((to.1)(row) * taps + tap) * from.0 + (from.1)(col)] = value;
        }
        out
    }

    fn vector(&mut self, count: usize, lanes: Lanes) -> Vec<f32> {
        self.place([1, 1, count], (1, same), lanes)
    }

    /// Depthwise taps, package `[channel][9]`, as `[tap][channel]`.
    fn depthwise(&mut self, channels: usize, lanes: Lanes) -> Vec<f32> {
        let mut out = vec![0.0; 9 * lanes.0];
        for (i, value) in self.next(channels * 9).into_iter().enumerate() {
            out[i % 9 * lanes.0 + (lanes.1)(i / 9)] = value;
        }
        out
    }

    /// A 3x3 convolution between token features without a bias.
    fn group_conv(&mut self, channels: usize) -> Result<Offsets> {
        let s = self.slots;
        let weight = self.place([channels, 9, channels], (s, slot), (s, slot));
        if !self.matrix {
            return self.packer.conv(&weight, None);
        }
        let at = |o: usize, t: usize, i: usize| weight[(o * 9 + t) * s + i];
        Ok(Offsets {
            weight: self.packer.matrices(9, s, s, at)?,
            bias: None,
        })
    }

    /// A 4x4 transposed convolution of stride 2 and padding 1, package `[in][out][4][4]`, as a 3x3
    /// convolution whose output `4 * c + phase` is channel `c` of one pixel of the 2x2 upsampling.
    fn transposed(&mut self, [cin, cout]: [usize; 2], lanes: Lanes) -> Result<Offsets> {
        let s = self.slots;
        let source = self.next(cin * cout * 16);
        let bias = self.vector(cout, lanes);
        let mut weight = vec![0.0; 4 * lanes.0 * 9 * s];
        for (phase, tap) in (0..36usize).map(|i| (i / 9, i % 9)) {
            let Some(from) = transposed_tap(phase, tap) else {
                continue;
            };
            for (c, i) in (0..cout * cin).map(|at| (at / cin, at % cin)) {
                weight[(((lanes.1)(c) * 4 + phase) * 9 + tap) * s + slot(i)] =
                    source[(i * cout + c) * 16 + from];
            }
        }
        let bias: Vec<f32> = (0..4 * lanes.0).map(|o| bias[o / 4]).collect();
        self.packer.conv(&weight, Some(&bias))
    }

    /// [`Self::transposed`] for `common/chunk_conv.comp`: 4 output phases of 2x2 input taps.
    fn transposed_matrix(&mut self, channels: usize) -> Result<Offsets> {
        let s = self.slots;
        let source = self.next(channels * channels * 16);
        let bias = self.vector(channels, (s, slot));
        let mut weight = vec![0.0; 16 * s * s];
        for at in 0..16 {
            let (phase, ty, tx) = (at / 4, at / 2 % 2, at % 2);
            let tap = (phase / 2 + ty) * 3 + phase % 2 + tx;
            let from = transposed_tap(phase, tap).expect("the phase reads this tap");
            for (c, i) in (0..channels * channels).map(|k| (k / channels, k % channels)) {
                weight[(at * s + slot(c)) * s + slot(i)] = source[(i * channels + c) * 16 + from];
            }
        }
        let weight = |o: usize, t: usize, i: usize| weight[(t * s + o) * s + i];
        self.packer.matrix(16, s, s, weight, &bias)
    }

    fn block(&mut self, spec: &FdatLayoutSpec, spatial: bool) -> Result<Block> {
        let [d, heads, ffn, aim] =
            [spec.embed_dim, spec.heads, spec.ffn_dim, spec.aim_dim].map(|v| v as usize);
        let s = self.slots;
        let (tokens, hidden): (Lanes, Lanes) = ((s, slot), (2 * s, same));
        let norm1 = [self.vector(d, tokens), self.vector(d, tokens)];
        // Q, K and V are three runs of heads.
        let qkv = self.place([3 * d, 1, d], (3 * s, slot), tokens);
        let window = (FDAT_WINDOW * FDAT_WINDOW) as usize;
        let table = heads * if spatial { window * window } else { 1 };
        let table = self.vector(table, (table, same));
        let proj = self.place([d, 1, d], tokens, tokens);
        let proj_bias = self.vector(d, tokens);
        let branch = self.depthwise(d, tokens);
        let gate = if spatial {
            // Both matrices take whole vectors.
            let aim_lanes: Lanes = (aim.next_multiple_of(4), same);
            [
                self.place([aim, 1, d], (aim, same), tokens),
                self.place([d, 1, aim], tokens, aim_lanes),
            ]
        } else {
            [self.vector(d, tokens), Vec::new()]
        };
        let norm2 = [self.vector(d, tokens), self.vector(d, tokens)];
        let fc1 = self.place([ffn, 1, d], hidden, tokens);
        let smix = self.depthwise(ffn, hidden);
        let fc2 = self.place([d, 1, ffn], tokens, hidden);

        let p = &mut self.packer;
        let mut block = Block {
            spatial,
            ..Default::default()
        };
        if !self.matrix {
            block.table = p.floats(&table);
            block.gate = [p.floats(&gate[0]), p.floats(&gate[1])];
            let part = |i: usize| &qkv[i * s * s..(i + 1) * s * s];
            block.parts = Parts {
                norm1: [p.floats(&norm1[0]), p.floats(&norm1[1])],
                qkv: [
                    p.conv(part(0), None)?,
                    p.conv(part(1), None)?,
                    p.conv(part(2), None)?,
                ],
                proj: p.conv(&proj, Some(&proj_bias))?,
                branch: p.floats(&branch),
                norm2: [p.floats(&norm2[0]), p.floats(&norm2[1])],
                fc1: p.conv(&fc1, None)?,
                smix: p.floats(&smix),
                fc2: p.conv(&fc2, None)?,
            };
            return Ok(block);
        }
        // Every part fills whole 16-byte blocks, so these are contiguous.
        block.bundles.attention = p.floats(&norm1.concat());
        for part in qkv.chunks_exact(s * s) {
            p.matrices(1, s, s, |o, _, i| part[o * s + i])?;
        }
        block.table = p.floats(&table);
        block.bundles.project = p.floats(&branch);
        p.floats(&proj_bias);
        p.floats(&norm2.concat());
        if spatial {
            p.floats(&vec![0.0; s]);
            block.gate = [0, 0];
        } else {
            p.floats(&gate[0]);
        }
        p.matrices(1, s, s, |o, _, i| proj[o * s + i])?;
        for part in fc1.chunks_exact(s * s) {
            p.matrices(1, s, s, |o, _, i| part[o * s + i])?;
        }
        // The hidden channels are two planes of S.
        let planes: Vec<f32> = (0..18 * s)
            .map(|i| smix[i / s % 9 * 2 * s + i / (9 * s) * s + i % s])
            .collect();
        block.bundles.ffn = p.floats(&planes);
        for part in 0..2 {
            p.matrices(1, s, s, |o, _, i| fc2[(2 * o + part) * s + i])?;
        }
        if spatial {
            block.gate = [p.floats(&gate[0]), p.floats(&gate[1])];
        }
        Ok(block)
    }
}

/// The 4x4 tap of a transposed convolution that output `phase` (0 to 3 in the 2x2 cell) applies at
/// position `tap` of a 3x3 window, if any.
fn transposed_tap(phase: usize, tap: usize) -> Option<usize> {
    let row = (phase / 2 + 3).checked_sub(2 * (tap / 3))?;
    let col = (phase % 2 + 3).checked_sub(2 * (tap % 3))?;
    (row < 4 && col < 4).then_some(row * 4 + col)
}

fn pack_weights(
    data: &[u8],
    spec: &FdatLayoutSpec,
    precision: WeightPrecision,
    matrix: bool,
) -> Result<Weights> {
    let d = spec.embed_dim as usize;
    let slots = 32 * spec.heads as usize;
    let mut source = Source {
        data,
        at: 0,
        packer: Packer::new(precision),
        matrix,
        slots,
    };
    let rgb: Lanes = (4, same);
    let cin = (3 * spec.unshuffle * spec.unshuffle) as usize;
    let weight = source.place([d, 9, cin], (slots, slot), (cin.next_multiple_of(4), same));
    let bias = source.vector(d, (slots, slot));
    let first = source.packer.conv(&weight, Some(&bias))?;
    let first_bias = source.packer.floats(&bias);
    let mut groups = Vec::new();
    for _ in 0..spec.groups {
        let blocks = (0..spec.depth)
            .map(|block| source.block(spec, block % 2 == 0))
            .collect::<Result<_>>()?;
        groups.push((blocks, source.group_conv(d)?));
    }
    let after = source.group_conv(d)?;
    let up0 = if matrix {
        source.transposed_matrix(d)?
    } else {
        source.transposed([d, d], (slots, slot))?
    };
    let up1 = source.transposed([d, 3], rgb)?;
    let weight = source.place([3, 9, 3], rgb, rgb);
    let bias = source.vector(3, rgb);
    let last = source.packer.conv(&weight, Some(&bias))?;
    Ok(Weights {
        first,
        first_bias,
        groups,
        after,
        up0,
        up1,
        last,
        bytes: source.packer.bytes,
    })
}

fn conv(g: &mut Graph, x: Tensor, c: i32, k: i32, f: Offsets, stage: usize) -> Tensor {
    g.conv(x, c, k, f.weight, f.bias, stage)
}

/// Work groups for one invocation per token, or per four channels of each token.
fn per_token(g: &Graph, x: Tensor) -> WorkSize {
    WorkSize::Groups(tiles(g.batch() * x.h * x.w, 64))
}
fn per_quad(g: &Graph, x: Tensor) -> WorkSize {
    WorkSize::Groups(tiles(g.batch() * x.h * x.w * (x.c / 4), 64))
}

/// An operation of `common/token_ops.comp` whose output has the shape of the first input.
fn token_op(
    g: &mut Graph,
    kind: i32,
    inputs: &[Tensor],
    work: WorkSize,
    weights: [usize; 2],
    stage: usize,
) -> Tensor {
    let x = inputs[0];
    let pipe = Some(PIPE_TOKENS);
    g.dispatch(pipe, kind, inputs, x.c, x.h, x.w, false, work, stage, |p| {
        p.weights = [weights[0] as i32, weights[1] as i32, 0, 0];
    })
}

fn depthwise(g: &mut Graph, x: Tensor, weight: usize, gelu: bool, stage: usize) -> Tensor {
    let work = per_quad(g, x);
    let pipe = Some(PIPE_TOKENS);
    let set = |p: &mut Push| {
        p.weights[0] = weight as i32;
        p.kernel_size = i32::from(gelu);
    };
    g.dispatch(
        pipe,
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

/// The channel map of a spatial block from partial sums `[n][parts][c]` of its branch.
fn channel_map(g: &mut Graph, sums: Tensor, pixels: i32, aim: i32, gate: [usize; 2]) -> Tensor {
    let (pipe, stage, work) = (Some(PIPE_TOKENS), STAGE_BRANCH, WorkSize::Groups(g.batch()));
    g.dispatch(
        pipe,
        CHANNEL_MAP,
        &[sums],
        sums.c,
        1,
        1,
        true,
        work,
        stage,
        |p| {
            p.weights = [gate[0] as i32, gate[1] as i32, tiles(aim, 4), 0];
            p.kernel_size = aim;
            p.scratch = pixels;
        },
    )
}

/// The channel attention matrices from `GRAM_SPLITS` partial sums per head.
fn channel_softmax(g: &mut Graph, sums: Tensor, heads: i32, temperature: usize) -> Tensor {
    let work = WorkSize::Groups(g.batch() * heads);
    let (pipe, c) = (Some(PIPE_TOKENS), heads * 1024);
    g.dispatch(
        pipe,
        SOFTMAX,
        &[sums],
        c,
        1,
        1,
        false,
        work,
        STAGE_CHANNEL,
        |p| {
            p.weights[0] = temperature as i32;
            p.kernel_size = heads;
        },
    )
}

const fn gram_size(heads: i32) -> i32 {
    heads * (GRAM_SPLITS * GRAM_PARTIAL) as i32
}

fn plain_block(g: &mut Graph, spec: &FdatLayoutSpec, block: &Block, x: Tensor) -> Tensor {
    let (s, heads, parts) = (x.c, x.c / 32, &block.parts);
    let work = per_token(g, x);
    let n = token_op(g, NORM, &[x], work, parts.norm1, STAGE_ATTENTION);
    let [q, k, v] = parts.qkv.map(|f| conv(g, n, s, 1, f, STAGE_ATTENTION));
    let side = depthwise(g, n, parts.branch, true, STAGE_BRANCH);
    let x = if block.spatial {
        let windows = tiles(x.h, FDAT_WINDOW as i32) * tiles(x.w, FDAT_WINDOW as i32);
        let each = WorkSize::Groups(g.batch() * windows * heads);
        let a = token_op(
            g,
            WINDOW,
            &[q, k, v],
            each,
            [block.table, 0],
            STAGE_ATTENTION,
        );
        let a = conv(g, a, s, 1, parts.proj, STAGE_PROJECT);
        let (pipe, stage) = (Some(PIPE_TOKENS), STAGE_BRANCH);
        let rows = WorkSize::Groups(tiles(g.batch() * x.h * (s / 4), 64));
        let sums = g.dispatch(pipe, ROW_SUM, &[side], s, x.h, 1, true, rows, stage, |_| {});
        let map = channel_map(g, sums, x.h * x.w, spec.aim_dim as i32, block.gate);
        let inputs = [x, a, side, map];
        token_op(g, INTERACT_SPATIAL, &inputs, work, [0, 0], STAGE_PROJECT)
    } else {
        let (pipe, stage, c) = (Some(PIPE_TOKENS), STAGE_CHANNEL, gram_size(heads));
        let splits = WorkSize::Groups(g.batch() * heads * GRAM_SPLITS as i32);
        let sums = g.dispatch(pipe, GRAM, &[q, k], c, 1, 1, true, splits, stage, |_| {});
        let attention = channel_softmax(g, sums, heads, block.table);
        let each = per_quad(g, x);
        let a = token_op(g, APPLY, &[v, attention], each, [0, 0], stage);
        let a = conv(g, a, s, 1, parts.proj, STAGE_PROJECT_CHANNEL);
        let (inputs, row) = ([x, a, side], [block.gate[0], 0]);
        token_op(
            g,
            INTERACT_CHANNEL,
            &inputs,
            work,
            row,
            STAGE_PROJECT_CHANNEL,
        )
    };
    let stage = STAGE_FFN;
    let y = token_op(g, NORM, &[x], work, parts.norm2, stage);
    let y = conv(g, y, 2 * s, 1, parts.fc1, stage);
    let y = upscale::pointwise(g, upscale::GELU, &[y], 2 * s, stage);
    let y = depthwise(g, y, parts.smix, false, stage);
    let y = conv(g, y, s, 1, parts.fc2, stage);
    upscale::add_scaled(g, y, 1.0, x, stage)
}

fn build_plain_graph(g: &mut Graph, spec: &FdatLayoutSpec, w: &Weights, first: Tensor) -> Tensor {
    let s = first.c;
    let mut x = first;
    for (blocks, filter) in &w.groups {
        let shortcut = x;
        for block in blocks {
            x = plain_block(g, spec, block, x);
        }
        let y = conv(g, x, s, 3, *filter, STAGE_CONV);
        x = upscale::add_scaled(g, y, 1.0, shortcut, STAGE_CONV);
    }
    let y = conv(g, x, s, 3, w.after, STAGE_CONV);
    let x = upscale::add_scaled(g, y, 1.0, first, STAGE_CONV);
    let y = conv(g, x, 4 * s, 3, w.up0, STAGE_UPSAMPLE);
    let y = upscale::shuffle(g, y, STAGE_UPSAMPLE);
    upscale::pointwise(g, upscale::GELU, &[y], s, STAGE_UPSAMPLE)
}

/// The planes that all fused blocks share.
struct Planes {
    x: Tensor,
    /// Normalized tokens of the block.
    norm: Tensor,
    /// Attention output in spatial blocks, values in channel blocks.
    values: Tensor,
    hidden: Tensor,
    sums: Tensor,
}

fn fused_group(
    g: &mut Graph,
    spec: &FdatLayoutSpec,
    planes: &Planes,
    blocks: &[Block],
    input: Tensor,
) -> Tensor {
    let Planes {
        x,
        norm,
        values,
        hidden,
        sums,
    } = *planes;
    let (n, heads, window) = (g.batch(), x.c / 32, FDAT_WINDOW as i32);
    let windows = WorkSize::Groups(n * tiles(x.h, window) * tiles(x.w, window));
    let strips = WorkSize::Groups(n * tiles(x.h, 4) * tiles(x.w, 16));
    let bundles = |now: usize, next: usize| [now as i32, next as i32, 0, 0];

    let (pipe, next) = (Some(PIPE_NORM_ATTENTION), blocks[0].bundles.attention);
    let inputs = [input, norm];
    g.dispatch_in_place(pipe, 0, &inputs, values, windows, STAGE_ATTENTION, |p| {
        p.weights = bundles(0, next);
    });
    let mut residual = input;
    for (index, block) in blocks.iter().enumerate() {
        let (pipe, side, gate, stage) = if block.spatial {
            let parts = tiles(x.h, 16) * tiles(x.w, 16);
            let work = WorkSize::Groups(n * parts * (x.c / 64));
            let plane = (x.c, x.h, x.w, false);
            let (pipe, sums) = (Some(PIPE_BRANCH), (x.c, parts, 1, true));
            let set = |p: &mut Push| p.weights[0] = block.bundles.project as i32;
            let (side, sums) =
                g.dispatch_pair(pipe, 0, &[norm], plane, sums, work, STAGE_BRANCH, set);
            let aim = spec.aim_dim as i32;
            let map = channel_map(g, sums, x.h * x.w, aim, block.gate);
            (PIPE_PROJECT, side, map, STAGE_PROJECT)
        } else {
            let attention = channel_softmax(g, sums, heads, block.table);
            let stage = STAGE_PROJECT_CHANNEL;
            (PIPE_PROJECT_CHANNEL, norm, attention, stage)
        };
        let inputs = [residual, values, side, hidden, gate];
        g.dispatch_in_place(Some(pipe), 0, &inputs, x, strips, stage, |p| {
            p.weights = bundles(block.bundles.project, 0);
        });
        residual = x;

        let Some(next) = blocks.get(index + 1) else {
            break;
        };
        let (pipe, work, stage) = if next.spatial {
            (PIPE_FFN_ATTENTION, windows, STAGE_FFN_ATTENTION)
        } else {
            let splits = WorkSize::Groups(n * GRAM_SPLITS as i32);
            (PIPE_FFN_GRAM, splits, STAGE_FFN_GRAM)
        };
        let weights = bundles(block.bundles.ffn, next.bundles.attention);
        let inputs = [x, hidden, norm, sums];
        g.dispatch_in_place(Some(pipe), 0, &inputs, values, work, stage, |p| {
            p.weights = weights;
        });
    }
    let (c, h, w) = (x.c, x.h, x.w);
    let (pipe, ffn) = (Some(PIPE_FFN), blocks[blocks.len() - 1].bundles.ffn);
    let (inputs, stage) = ([x, hidden], STAGE_FFN);
    g.dispatch(pipe, 0, &inputs, c, h, w, false, strips, stage, |p| {
        p.weights = bundles(ffn, 0);
    })
}

fn build_matrix_graph(g: &mut Graph, spec: &FdatLayoutSpec, w: &Weights, first: Tensor) -> Tensor {
    let (s, h, width) = (first.c, first.h, first.w);
    // The residual stream has the type that the products accumulate in.
    let fp32 = !g.half_accumulation();
    let planes = Planes {
        x: g.alloc(s, h, width, fp32),
        norm: g.alloc(s, h, width, false),
        values: g.alloc(s, h, width, false),
        hidden: g.alloc(2 * s, h, width, false),
        sums: g.alloc(gram_size(s / 32), 1, 1, true),
    };
    let groups = g.batch() * tiles(h, 16) * tiles(width, 16) * (s / 64);
    let conv = |g: &mut Graph, x: Tensor, shortcut: Tensor, filter: Offsets, fp32: bool| {
        let pipe = Some(if fp32 { PIPE_CONV } else { PIPE_CONV_HALF });
        let (inputs, work) = ([x, shortcut], WorkSize::Groups(groups));
        g.dispatch(pipe, 0, &inputs, s, h, width, fp32, work, STAGE_CONV, |p| {
            p.weights = upscale::filter(filter);
        })
    };
    let mut x = first;
    for (index, (blocks, filter)) in w.groups.iter().enumerate() {
        let y = fused_group(g, spec, &planes, blocks, x);
        let last = index + 1 == w.groups.len();
        x = conv(g, y, x, *filter, fp32 && !last);
    }
    let x = conv(g, x, first, w.after, false);
    let (pipe, work) = (Some(PIPE_UPSAMPLE), WorkSize::Groups(4 * groups));
    let (h2, w2, stage) = (2 * h, 2 * width, STAGE_UPSAMPLE);
    g.dispatch(pipe, 0, &[x], s, h2, w2, false, work, stage, |p| {
        p.weights = upscale::filter(w.up0);
        (p.h, p.w) = (h, width);
    })
}

fn build_graph(g: &mut Graph, spec: &FdatLayoutSpec, w: &Weights, input: Tensor) -> Tensor {
    let unshuffle = spec.unshuffle as i32;
    let channels = 4 * tiles(3 * unshuffle * unshuffle, 4);
    let slots = 32 * spec.heads as i32;
    let x = upscale::pack(g, input, channels, unshuffle, None, STAGE_IO);
    let x = if g.cooperative_matrix() {
        let first = if g.half_accumulation() {
            conv(g, x, slots, 3, w.first, STAGE_CONV)
        } else {
            let (weight, bias) = (w.first.weight, Some(w.first_bias));
            g.conv_slice_f32_out(x, 0, slots, 3, weight, bias, STAGE_CONV)
        };
        build_matrix_graph(g, spec, w, first)
    } else {
        let first = conv(g, x, slots, 3, w.first, STAGE_CONV);
        build_plain_graph(g, spec, w, first)
    };
    let y = conv(g, x, 16, 3, w.up1, STAGE_UPSAMPLE);
    let y = upscale::shuffle(g, y, STAGE_UPSAMPLE);
    let y = conv(g, y, 4, 3, w.last, STAGE_UPSAMPLE);
    let scale = spec.scale as i32;
    let out = (input.h * scale, input.w * scale);
    upscale::unpack(g, y, 1, out, None, STAGE_IO)
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    let invalid = |text: String| Err(InferError::InvalidArgument(text));
    if package.schema != ModelFamily::FDAT.expected_schema() {
        return invalid("Unsupported FDAT model payload version".into());
    }
    let Some(spec) = FdatLayoutSpec::parse(package.section(1)) else {
        return invalid("Unsupported FDAT model architecture".into());
    };
    if !SUPPORTED_HEADS.contains(&spec.heads) || spec.ffn_dim > 64 * spec.heads {
        return invalid(format!(
            "FDAT models with {} channels and {} hidden channels are not supported yet",
            spec.embed_dim, spec.ffn_dim
        ));
    }
    let data = package.section(3);
    let counts = spec.parameter_counts();
    let expected = counts
        .iter()
        .fold(0usize, |end, count| end.next_multiple_of(256) + count * 4);
    if !package.section(2).is_empty() || package.section(4).len() != 32 || data.len() != expected {
        return invalid("Invalid FDAT metadata or weight layout".into());
    }
    let pipe = |acc32, acc16| ExtraPipeline {
        fp32: acc32,
        mixed: acc32,
        fp16: acc32,
        coopmat: Some(acc16),
    };
    let fused = if spec.heads == 4 {
        [
            pipe(
                shaders::FDAT_M_NORM_ATTENTION,
                shaders::FDAT_M_NORM_ATTENTION_FULL_HALF,
            ),
            pipe(shaders::FDAT_M_PROJECT, shaders::FDAT_M_PROJECT_FULL_HALF),
            pipe(
                shaders::FDAT_M_PROJECT_CHANNEL,
                shaders::FDAT_M_PROJECT_CHANNEL_FULL_HALF,
            ),
            pipe(shaders::FDAT_M_FFN, shaders::FDAT_M_FFN_FULL_HALF),
            pipe(shaders::FDAT_M_FFN_GRAM, shaders::FDAT_M_FFN_GRAM_FULL_HALF),
            pipe(
                shaders::FDAT_M_FFN_ATTENTION,
                shaders::FDAT_M_FFN_ATTENTION_FULL_HALF,
            ),
            pipe(shaders::FDAT_M_CONV, shaders::FDAT_M_CONV_FULL_HALF),
            pipe(shaders::FDAT_M_CONV_HALF, shaders::FDAT_M_CONV_FULL_HALF),
            // As in CUDA, the upsampler accumulates in FP32 in every mode.
            pipe(shaders::FDAT_M_UPSAMPLE, shaders::FDAT_M_UPSAMPLE),
        ]
    } else {
        [
            pipe(
                shaders::FDAT_XL_NORM_ATTENTION,
                shaders::FDAT_XL_NORM_ATTENTION_FULL_HALF,
            ),
            pipe(shaders::FDAT_XL_PROJECT, shaders::FDAT_XL_PROJECT_FULL_HALF),
            pipe(
                shaders::FDAT_XL_PROJECT_CHANNEL,
                shaders::FDAT_XL_PROJECT_CHANNEL_FULL_HALF,
            ),
            pipe(shaders::FDAT_XL_FFN, shaders::FDAT_XL_FFN_FULL_HALF),
            pipe(
                shaders::FDAT_XL_FFN_GRAM,
                shaders::FDAT_XL_FFN_GRAM_FULL_HALF,
            ),
            pipe(
                shaders::FDAT_XL_FFN_ATTENTION,
                shaders::FDAT_XL_FFN_ATTENTION_FULL_HALF,
            ),
            pipe(shaders::FDAT_XL_CONV, shaders::FDAT_XL_CONV_FULL_HALF),
            pipe(shaders::FDAT_XL_CONV_HALF, shaders::FDAT_XL_CONV_FULL_HALF),
            pipe(shaders::FDAT_XL_UPSAMPLE, shaders::FDAT_XL_UPSAMPLE),
        ]
    };
    let mut extra_pipelines = vec![ExtraPipeline {
        fp32: shaders::COMMON_TOKEN_OPS,
        mixed: shaders::COMMON_TOKEN_OPS_HALF,
        fp16: shaders::COMMON_TOKEN_OPS_HALF,
        coopmat: None,
    }];
    extra_pipelines.extend(fused);
    extra_pipelines.push(pipe(shaders::FDAT_BRANCH, shaders::FDAT_BRANCH));
    // `fdat/window.comp` needs two tiles, and `common/chunk_conv.comp` the halo of 64 channels.
    let shared = if spec.heads == 4 {
        18 * 18 * 9 * 16
    } else {
        2 * 64 * 24 * 16
    };
    let session = NhwcSession::open(options, |precision, matrix_shared| {
        let matrix = matrix_shared >= shared;
        let mut weights = pack_weights(data, &spec, precision, matrix)?;
        let bytes = std::mem::take(&mut weights.bytes);
        let weights = Arc::new(weights);
        Ok(NhwcModel {
            info: ModelInfo {
                kernel: "fdat",
                scale: spec.scale,
                context: 0,
            },
            constraints: TilingConstraints {
                alignment: 1,
                minimum: minimum_size(&spec) as i32,
                internal_border: 0,
                fixed_spatial_through: 0,
            },
            ops_shader: shaders::COMMON_UPSCALE_OPS,
            ops_shader_half: shaders::COMMON_UPSCALE_OPS_HALF,
            extra_pipelines,
            needs_fp32_conv_out: matrix,
            matrix,
            min_workgroup_size: if matrix { 64 * spec.heads } else { 64 },
            silu_kind: None,
            silu_stage: 0,
            stage_names: &STAGE_NAMES,
            weights: bytes,
            check_shape: Box::new(move |shape| FdatShape::from_shape(shape, &spec).map(|_| ())),
            build_graph: Box::new(move |g, input| build_graph(g, &spec, &weights, input)),
        })
    })?;
    Ok(Box::new(session))
}

#[test]
fn transposed_convolution_applies_every_tap_once() {
    // Input pixel i adds tap k to output pixel 2i + k - 1, so in one axis output 2i + phase reads
    // input i - 1 + tap through tap `phase + 3 - 2 * tap`.
    let mut taps: Vec<_> = (0..36)
        .filter_map(|i| transposed_tap(i / 9, i % 9))
        .collect();
    taps.sort_unstable();
    assert_eq!(taps, (0..16).collect::<Vec<_>>());
    assert_eq!(transposed_tap(0, 0), Some(15));
    assert_eq!(transposed_tap(3, 8), Some(0));
}
