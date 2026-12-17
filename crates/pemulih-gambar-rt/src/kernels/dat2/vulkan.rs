//! DAT2 on the shared NHWC Vulkan runtime. The residual stream is divided by [`RESIDUAL_SCALE`], because
//! it exceeds the FP16 range. With cooperative matrices, the block steps run fused on tiles of 64 tokens
//! (`dat2/window.comp`), and the spatial attention on its windows of 256 tokens (`dat2/attention.comp`).

use std::sync::Arc;

use pemulih_gambar_common::{ModelFamily, ModelInfo, ModelPackage, TilingConstraints};
use pemulih_gambar_vulkan::shaders;

use super::Dat2Shape;
use super::layout::{BlockLayout, NetworkLayout, PAD, POS_FLOATS};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::vulkan::nhwc::{
    ExtraPipeline, Graph, NhwcModel, NhwcSession, Push, Tensor, WeightPrecision, WorkSize,
};
use crate::kernels::vulkan::pack::{Offsets, Packer, read_f32};
use crate::kernels::vulkan::tokens::{self, GRAM_SPLITS, channel_map, channel_softmax, depthwise};
use crate::kernels::vulkan::upscale::{self, tiles};
use crate::session::SessionOptions;

const STAGE_IO: usize = 0;
const STAGE_ATTENTION: usize = 1;
const STAGE_BRANCH: usize = 2;
const STAGE_CHANNEL: usize = 3;
const STAGE_PROJECT: usize = 4;
const STAGE_PROJECT_CHANNEL: usize = 5;
const STAGE_FFN: usize = 6;
const STAGE_FFN_GRAM: usize = 7;
const STAGE_CONV: usize = 8;
const STAGE_UPSAMPLE: usize = 9;
const STAGE_NAMES: [&str; 10] = [
    "gpu_io_ns",
    "gpu_attention_ns",
    "gpu_branch_ns",
    "gpu_channel_ns",
    "gpu_project_ns",
    "gpu_project_channel_ns",
    "gpu_ffn_ns",
    "gpu_ffn_gram_ns",
    "gpu_conv_ns",
    "gpu_upsample_ns",
];

// Number 0 is `tokens::PIPE`.
const PIPE_OPS: usize = 1;
const PIPE_FIRST_NORM: usize = 2;
const PIPE_LAST_NORM: usize = 3;
const PIPE_NORM: usize = 4;
const PIPE_ATTENTION: usize = 5;
const PIPE_BRANCH: usize = 6;
const PIPE_PROJECT: usize = 7;
const PIPE_PROJECT_CHANNEL: usize = 8;
const PIPE_FFN: usize = 9;
const PIPE_FFN_QKV: usize = 10;
const PIPE_FFN_GRAM: usize = 11;
/// Group convolution plus a shortcut of the residual type, stored in that type or in FP16.
const PIPE_CONV: usize = 12;
const PIPE_CONV_HALF: usize = 13;
const PIPE_BEFORE_UP: usize = 14;
const PIPE_UPSAMPLE: usize = 15;
const PIPE_TAIL: usize = 16;

// Kinds of `dat2/ops.comp`.
const WINDOW: i32 = 0;
const INTERACT: i32 = 1;
const GATE: i32 = 2;

const S: i32 = PAD as i32;
const HEADS: i32 = S / 32;
const RGB_MEAN: [f32; 3] = [0.4488, 0.4371, 0.4040];
const RESIDUAL_SCALE: f32 = 64.0;
const EPSILON: f32 = 1e-5;
const RESIDUAL_EPSILON: f32 = EPSILON / (RESIDUAL_SCALE * RESIDUAL_SCALE);
/// Hidden channels of the channel map, and one for its output bias.
const MAP_HIDDEN: usize = 22;

/// Where the fused kernels find a block's weights.
#[derive(Clone, Copy, Default)]
struct Bundles {
    /// V, K and Q matrices.
    qkv: usize,
    /// Branch filter, spatial map, projection, second norm and `fc1`.
    project: usize,
    /// Depthwise filter and `fc2`.
    ffn: usize,
}

/// Where the portable operations find them.
#[derive(Clone, Copy, Default)]
struct Parts {
    qkv: [Offsets; 3],
    branch: [usize; 2],
    spatial_map: [usize; 2],
    proj: Offsets,
    fc1: [Offsets; 2],
    norm: [usize; 2],
    gate: [usize; 2],
    fc2: Offsets,
}

#[derive(Clone, Copy, Default)]
struct Block {
    spatial: bool,
    shifted: bool,
    /// Position bias tables of both window shapes in spatial blocks.
    tables: [usize; 2],
    temperature: usize,
    channel_map: [usize; 2],
    bundles: Bundles,
    parts: Parts,
}

struct Weights {
    bytes: Vec<u8>,
    mean: usize,
    /// An identity scale and shift, for the norms that the package folds into the next matrix.
    identity: [usize; 2],
    first: Offsets,
    /// FP32 bias of the first convolution, which its FP32-output form needs in every mode.
    first_bias: usize,
    first_norm: [usize; 2],
    /// The blocks of each group and the convolution after them.
    groups: Vec<(Vec<Block>, Offsets)>,
    last_norm: [usize; 2],
    after: Offsets,
    before_up: Offsets,
    up: [Offsets; 2],
    last: Offsets,
}

struct Source<'a> {
    data: &'a [u8],
    packer: Packer,
    matrix: bool,
}

impl Source<'_> {
    fn read(&self, at: usize, count: usize) -> Vec<f32> {
        read_f32(self.data, at, count)
    }

    fn floats(&mut self, at: usize, count: usize) -> usize {
        let values = self.read(at, count);
        self.packer.floats(&values)
    }

    /// Square matrix number `part` of a linear layer, whose bias goes into input slot 30 for the fused
    /// kernels.
    fn linear(&mut self, weight: usize, bias: usize, part: usize) -> Result<Offsets> {
        let weight = self.read(weight + part * PAD * PAD * 4, PAD * PAD);
        let bias = self.read(bias + part * PAD * 4, PAD);
        if !self.matrix {
            return self.packer.conv(&weight, Some(&bias));
        }
        let at = |o: usize, _: usize, i: usize| {
            if i == 30 {
                bias[o]
            } else {
                weight[o * PAD + i]
            }
        };
        Ok(Offsets {
            weight: self.packer.matrices(1, PAD, PAD, at)?,
            bias: None,
        })
    }

    /// A 3x3 convolution whose bias is multiplied by `scale`.
    fn conv(
        &mut self,
        weight: usize,
        bias: usize,
        cin: usize,
        cout: usize,
        scale: f32,
    ) -> Result<Offsets> {
        let weight = self.read(weight, cout * 9 * cin);
        let bias: Vec<f32> = self.read(bias, cout).iter().map(|b| b * scale).collect();
        if !self.matrix {
            return self.packer.conv(&weight, Some(&bias));
        }
        let at = |o: usize, t: usize, i: usize| weight[(o * 9 + t) * cin + i];
        self.packer.matrix(9, cin, cout, at, &bias)
    }

    /// A convolution of 64 to 256 channels before a 2x pixel shuffle. The fused kernel computes the 64
    /// channels of one output phase at a time.
    fn upsample(&mut self, weight: usize, bias: usize) -> Result<Offsets> {
        if !self.matrix {
            return self.conv(weight, bias, 64, 256, 1.0);
        }
        let weight = self.read(weight, 256 * 9 * 64);
        let bias = self.read(bias, 256);
        let at = |o: usize, t: usize, i: usize| weight[((o * 4 + t / 9) * 9 + t % 9) * 64 + i];
        let weight = self.packer.matrices(36, 64, 64, at)?;
        let bias: Vec<f32> = (0..4 * 16 * 64)
            .map(|i| bias[i % 64 * 4 + i / 1024])
            .collect();
        let bias = Some(self.packer.floats(&bias));
        Ok(Offsets { weight, bias })
    }

    fn last(&mut self, weight: usize, bias: usize) -> Result<Offsets> {
        let (weight, mut bias) = (self.read(weight, 8 * 9 * 64), self.read(bias, 8));
        if !self.matrix {
            return self.packer.conv(&weight, Some(&bias));
        }
        for (bias, mean) in bias.iter_mut().zip(RGB_MEAN) {
            *bias += mean;
        }
        bias.resize(16, 0.0);
        let at =
            |o: usize, t: usize, i: usize| weight.get((o * 9 + t) * 64 + i).copied().unwrap_or(0.0);
        self.packer.matrix(9, 64, 16, at, &bias)
    }

    /// Both matrices for [`channel_map`], which has no biases: the first one is added through slot 30 of
    /// the input, and the second one through one more hidden channel, where GELU(10) is 10.
    fn channel_map(&mut self, b: &BlockLayout) -> [usize; 2] {
        let (w1, b1) = (
            self.read(b.ci_w1, MAP_HIDDEN * PAD),
            self.read(b.ci_b1, MAP_HIDDEN),
        );
        let (w2, b2) = (
            self.read(b.ci_w2, PAD * MAP_HIDDEN),
            self.read(b.ci_b2, PAD),
        );
        let mut first = w1;
        first.resize((MAP_HIDDEN + 1) * PAD, 0.0);
        for (row, bias) in b1.iter().enumerate() {
            first[row * PAD + 30] = *bias;
        }
        first[MAP_HIDDEN * PAD + 30] = 10.0;
        let wide = (MAP_HIDDEN + 1).next_multiple_of(4);
        let mut second = vec![0.0; PAD * wide];
        for (row, bias) in second
            .chunks_exact_mut(wide)
            .zip(w2.as_chunks::<MAP_HIDDEN>().0.iter().zip(&b2))
        {
            row[..MAP_HIDDEN].copy_from_slice(bias.0);
            row[MAP_HIDDEN] = bias.1 / 10.0;
        }
        [self.packer.floats(&first), self.packer.floats(&second)]
    }

    fn block(&mut self, b: &BlockLayout) -> Result<Block> {
        let mut block = Block {
            spatial: b.spatial,
            shifted: b.shifted,
            channel_map: self.channel_map(b),
            ..Default::default()
        };
        if b.spatial {
            block.tables = [
                self.floats(b.pos0, POS_FLOATS),
                self.floats(b.pos1, POS_FLOATS),
            ];
        } else {
            block.temperature = self.floats(b.temp, HEADS as usize);
        }
        // For the fused kernels, every bundle is contiguous: its parts fill whole 16-byte blocks.
        let qkv = [
            self.linear(b.qkv_w, b.qkv_b, 2)?,
            self.linear(b.qkv_w, b.qkv_b, 1)?,
            self.linear(b.qkv_w, b.qkv_b, 0)?,
        ];
        let branch = [self.floats(b.dw_w, 9 * PAD), self.floats(b.dw_b, PAD)];
        // Biases and weights of the hidden channels, then the output bias.
        let mut hidden = [
            self.read(b.si_b1, 11),
            self.read(b.si_w2, 11),
            self.read(b.si_b2, 1),
        ]
        .concat();
        hidden.resize(32, 0.0);
        let spatial_map = [self.floats(b.si_w1, 11 * PAD), self.packer.floats(&hidden)];
        let proj = self.linear(b.proj_w, b.proj_b, 0)?;
        let norm = [self.floats(b.sg_norm_g, PAD), self.floats(b.sg_norm_b, PAD)];
        let fc1 = [
            self.linear(b.fc1_w, b.fc1_b, 0)?,
            self.linear(b.fc1_w, b.fc1_b, 1)?,
        ];
        let gate = [
            self.floats(b.sg_conv_w, 9 * PAD),
            self.floats(b.sg_conv_b, PAD),
        ];
        let fc2 = self.linear(b.fc2_w, b.fc2_b, 0)?;
        block.bundles = Bundles {
            qkv: qkv[0].weight,
            project: branch[0],
            ffn: gate[0],
        };
        block.parts = Parts {
            qkv,
            branch,
            spatial_map,
            proj,
            fc1,
            norm,
            gate,
            fc2,
        };
        Ok(block)
    }
}

fn pack_weights(
    data: &[u8],
    net: &NetworkLayout,
    precision: WeightPrecision,
    matrix: bool,
) -> Result<Weights> {
    let mut source = Source {
        data,
        packer: Packer::new(precision),
        matrix,
    };
    let (weight, bias) = (
        source.read(net.conv_first_w, PAD * 9 * 8),
        source.read(net.conv_first_b, PAD),
    );
    let first = source.packer.conv(&weight, Some(&bias))?;
    let first_bias = source.packer.floats(&bias);
    let mut scaled = |at: usize| {
        let values: Vec<f32> = source
            .read(at, PAD)
            .iter()
            .map(|v| v / RESIDUAL_SCALE)
            .collect();
        source.packer.floats(&values)
    };
    let first_norm = [scaled(net.before_rg_g), scaled(net.before_rg_b)];
    let mut groups = Vec::new();
    for group in &net.groups {
        let blocks = group
            .blocks
            .iter()
            .map(|b| source.block(b))
            .collect::<Result<_>>()?;
        let filter = source.conv(group.conv_w, group.conv_b, PAD, PAD, 1.0 / RESIDUAL_SCALE)?;
        groups.push((blocks, filter));
    }
    Ok(Weights {
        mean: source.packer.floats(&RGB_MEAN),
        identity: [
            source.packer.floats(&[1.0; PAD]),
            source.packer.floats(&[0.0; PAD]),
        ],
        first,
        first_bias,
        first_norm,
        groups,
        last_norm: [
            source.floats(net.final_norm_g, PAD),
            source.floats(net.final_norm_b, PAD),
        ],
        after: source.conv(net.conv_after_w, net.conv_after_b, PAD, PAD, 1.0)?,
        before_up: source.conv(net.before_up_w, net.before_up_b, PAD, 64, 1.0)?,
        up: [
            source.upsample(net.up0_w, net.up0_b)?,
            source.upsample(net.up1_w, net.up1_b)?,
        ],
        last: source.last(net.last_w, net.last_b)?,
        bytes: source.packer.bytes,
    })
}

fn conv(g: &mut Graph, x: Tensor, c: i32, k: i32, f: Offsets, stage: usize) -> Tensor {
    g.conv(x, c, k, f.weight, f.bias, stage)
}

/// The two window shapes: push constants, and windows per image.
fn window_shapes(x: Tensor, block: &Block) -> [(impl Fn(&mut Push) + use<>, i32); 2] {
    let (count, shifted) = (tiles(x.h, 32) * tiles(x.w, 32) * 4, block.shifted);
    [(0, 32), (1, 8)].map(|(half, width)| {
        let table = block.tables[half as usize] as i32;
        let set = move |p: &mut Push| {
            p.weights[0] = table;
            p.kernel_size = width;
            p.channel_offset = half * (HEADS / 2);
            p.scratch = i32::from(shifted);
        };
        (set, count)
    })
}

fn ops(
    g: &mut Graph,
    kind: i32,
    inputs: &[Tensor],
    work: WorkSize,
    weights: [usize; 2],
    stage: usize,
) -> Tensor {
    let x = inputs[0];
    g.dispatch(
        Some(PIPE_OPS),
        kind,
        inputs,
        x.c,
        x.h,
        x.w,
        false,
        work,
        stage,
        |p| {
            p.weights = [weights[0] as i32, weights[1] as i32, 0, 0];
        },
    )
}

fn plain_block(g: &mut Graph, weights: &Weights, block: &Block, x: Tensor) -> Tensor {
    let parts = &block.parts;
    let n = tokens::norm(g, x, weights.identity, RESIDUAL_EPSILON, STAGE_ATTENTION);
    let [v, k, q] = parts.qkv.map(|f| conv(g, n, S, 1, f, STAGE_ATTENTION));
    let [weight, bias] = parts.branch;
    let branch = depthwise(g, v, weight, Some(bias), true, STAGE_BRANCH);
    let pixels = x.h * x.w;
    let map = |g: &mut Graph, sums| {
        let hidden = MAP_HIDDEN as i32 + 1;
        channel_map(g, sums, pixels, hidden, block.channel_map, STAGE_BRANCH)
    };
    let (inputs, stage) = if block.spatial {
        let (inputs, pipe, stage) = ([q, k, v], Some(PIPE_OPS), STAGE_ATTENTION);
        let [(first, count), (second, _)] = window_shapes(x, block);
        let work = WorkSize::Groups(g.batch() * count * 12);
        let a = g.dispatch(
            pipe, WINDOW, &inputs, S, x.h, x.w, false, work, stage, first,
        );
        g.dispatch_in_place(pipe, WINDOW, &inputs, a, work, stage, second);
        let sums = tokens::row_sums(g, branch, STAGE_BRANCH);
        ([a, branch, map(g, sums)], STAGE_PROJECT)
    } else {
        let sums = tokens::gram(g, &[q, k, v], STAGE_CHANNEL);
        let (attention, sums) = channel_softmax(g, sums, HEADS, block.temperature, STAGE_CHANNEL);
        let (work, stage) = (tokens::per_quad(g, x), STAGE_CHANNEL);
        let a = tokens::token_op(g, tokens::APPLY, &[v, attention], work, [0, 0], stage);
        ([branch, a, map(g, sums)], STAGE_PROJECT_CHANNEL)
    };
    let work = tokens::per_token(g, x);
    let y = ops(g, INTERACT, &inputs, work, parts.spatial_map, stage);
    let y = conv(g, y, S, 1, parts.proj, stage);
    let x = upscale::add_scaled(g, y, 1.0 / RESIDUAL_SCALE, x, stage);

    let stage = STAGE_FFN;
    let n = tokens::norm(g, x, weights.identity, RESIDUAL_EPSILON, stage);
    let [first, second] = parts.fc1.map(|f| {
        let y = conv(g, n, S, 1, f, stage);
        upscale::pointwise(g, upscale::GELU, &[y], S, stage)
    });
    let y = tokens::norm(g, second, parts.norm, EPSILON, stage);
    let y = depthwise(g, y, parts.gate[0], Some(parts.gate[1]), false, stage);
    let work = tokens::per_quad(g, x);
    let y = ops(g, GATE, &[first, y], work, [0, 0], stage);
    let y = conv(g, y, S, 1, parts.fc2, stage);
    upscale::add_scaled(g, y, 1.0 / RESIDUAL_SCALE, x, stage)
}

fn build_plain_graph(g: &mut Graph, w: &Weights, input: Tensor) -> Tensor {
    let packed = upscale::pack(g, input, 8, 1, Some(w.mean), STAGE_IO);
    let first = conv(g, packed, S, 3, w.first, STAGE_CONV);
    let mut x = tokens::norm(g, first, w.first_norm, EPSILON, STAGE_CONV);
    for (blocks, filter) in &w.groups {
        let shortcut = x;
        for block in blocks {
            x = plain_block(g, w, block, x);
        }
        let y = conv(g, x, S, 3, *filter, STAGE_CONV);
        x = upscale::add_scaled(g, y, 1.0, shortcut, STAGE_CONV);
    }
    let x = tokens::norm(g, x, w.last_norm, RESIDUAL_EPSILON, STAGE_CONV);
    let y = conv(g, x, S, 3, w.after, STAGE_CONV);
    let x = upscale::add_scaled(g, y, 1.0, first, STAGE_CONV);
    let y = conv(g, x, 64, 3, w.before_up, STAGE_UPSAMPLE);
    let mut x = upscale::leaky(g, y, 0.01, STAGE_UPSAMPLE);
    for filter in w.up {
        let y = conv(g, x, 256, 3, filter, STAGE_UPSAMPLE);
        x = upscale::shuffle(g, y, STAGE_UPSAMPLE);
    }
    let y = conv(g, x, 8, 3, w.last, STAGE_UPSAMPLE);
    upscale::unpack(g, y, 1, (y.h, y.w), Some(w.mean), STAGE_IO)
}

/// The tensors that all fused blocks share.
struct Planes {
    x: Tensor,
    /// V, K and Q. Later steps reuse the planes; see `dat2/window.comp`.
    qkv: Tensor,
    /// The normalized half of the hidden channels.
    hidden: Tensor,
    /// Partial sums for channel attention.
    gram: Tensor,
    /// Sums of the depthwise branch over its tiles.
    branch: Tensor,
}

fn fused_group(g: &mut Graph, planes: &Planes, blocks: &[Block], input: Tensor) -> Tensor {
    let Planes {
        x,
        qkv,
        hidden,
        gram,
        branch,
    } = *planes;
    let n = g.batch();
    let strips = WorkSize::Groups(n * tiles(x.h, 4) * tiles(x.w, 16));
    let bundles = |now: usize, next: usize| [now as i32, next as i32, 0, 0];

    g.dispatch_in_place(Some(PIPE_NORM), 0, &[input], qkv, strips, STAGE_FFN, |p| {
        p.weights = bundles(0, blocks[0].bundles.qkv);
    });
    let mut residual = input;
    for (index, block) in blocks.iter().enumerate() {
        let hidden_map = MAP_HIDDEN as i32 + 1;
        let map = |g: &mut Graph, sums, stage| {
            channel_map(g, sums, x.h * x.w, hidden_map, block.channel_map, stage)
        };
        let (pipe, map, attention, stage) = if block.spatial {
            for (set, count) in window_shapes(x, block) {
                let work = WorkSize::Groups(n * count * 3);
                g.dispatch_in_place(
                    Some(PIPE_ATTENTION),
                    0,
                    &[qkv],
                    qkv,
                    work,
                    STAGE_ATTENTION,
                    set,
                );
            }
            let work = WorkSize::Groups(n * branch.h * (S / 64));
            // The shader takes the sums as its fourth tensor.
            let inputs = [qkv, qkv, qkv, branch];
            g.dispatch_in_place(
                Some(PIPE_BRANCH),
                0,
                &inputs,
                qkv,
                work,
                STAGE_BRANCH,
                |p| {
                    p.output_channels = S;
                    p.weights[0] = block.bundles.project as i32;
                    p.scratch = 1; // the plane of K
                },
            );
            (
                PIPE_PROJECT,
                map(g, branch, STAGE_BRANCH),
                None,
                STAGE_PROJECT,
            )
        } else {
            let stage = STAGE_CHANNEL;
            let (attention, sums) = channel_softmax(g, gram, HEADS, block.temperature, stage);
            (
                PIPE_PROJECT_CHANNEL,
                map(g, sums, stage),
                Some(attention),
                STAGE_PROJECT_CHANNEL,
            )
        };
        let mut inputs = vec![residual, qkv, hidden, map];
        inputs.extend(attention);
        // Also writes `qkv` and `hidden`.
        g.dispatch_in_place(Some(pipe), 0, &inputs, x, strips, stage, |p| {
            p.weights = bundles(block.bundles.project, 0);
        });
        residual = x;

        let Some(next) = blocks.get(index + 1) else {
            break;
        };
        let (pipe, work, stage) = if next.spatial {
            (PIPE_FFN_QKV, strips, STAGE_FFN)
        } else {
            (
                PIPE_FFN_GRAM,
                WorkSize::Groups(n * GRAM_SPLITS),
                STAGE_FFN_GRAM,
            )
        };
        let weights = bundles(block.bundles.ffn, next.bundles.qkv);
        g.dispatch_in_place(
            Some(pipe),
            0,
            &[x, qkv, hidden, gram],
            qkv,
            work,
            stage,
            |p| {
                p.weights = weights;
            },
        );
    }
    let ffn = blocks[blocks.len() - 1].bundles.ffn;
    let (pipe, inputs) = (Some(PIPE_FFN), [x, qkv, hidden]);
    g.dispatch(
        pipe,
        0,
        &inputs,
        S,
        x.h,
        x.w,
        false,
        strips,
        STAGE_FFN,
        |p| {
            p.weights = bundles(ffn, 0);
        },
    )
}

fn build_matrix_graph(g: &mut Graph, w: &Weights, input: Tensor) -> Tensor {
    let (n, h, width) = (g.batch(), input.h, input.w);
    // The residual stream has the type that the products accumulate in.
    let fp32 = !g.half_accumulation();
    let packed = upscale::pack(g, input, 8, 1, Some(w.mean), STAGE_IO);
    let shallow = |g: &mut Graph| {
        if fp32 {
            g.conv_slice_f32_out(
                packed,
                0,
                S,
                3,
                w.first.weight,
                Some(w.first_bias),
                STAGE_CONV,
            )
        } else {
            conv(g, packed, S, 3, w.first, STAGE_CONV)
        }
    };
    let norm = |g: &mut Graph, pipe: usize, x: Tensor, weights: [usize; 2], fp32: bool| {
        let work = WorkSize::Groups(tiles(n * h * width, 2 * HEADS));
        g.dispatch(
            Some(pipe),
            0,
            &[x],
            S,
            h,
            width,
            fp32,
            work,
            STAGE_CONV,
            |p| {
                p.weights[0] = weights[0] as i32;
            },
        )
    };
    let parts = tiles(h, 16) * tiles(width, 16);
    let fused = |g: &mut Graph, pipe: usize, inputs: &[Tensor], fp32: bool, filter: Offsets| {
        let work = WorkSize::Groups(n * parts * (S / 64));
        g.dispatch(
            Some(pipe),
            0,
            inputs,
            S,
            h,
            width,
            fp32,
            work,
            STAGE_CONV,
            |p| {
                p.weights = upscale::filter(filter);
            },
        )
    };

    let first = shallow(g);
    let mut x = norm(g, PIPE_FIRST_NORM, first, w.first_norm, fp32);
    let planes = Planes {
        x: g.alloc(S, h, width, fp32),
        qkv: g.alloc(3 * S, h, width, false),
        hidden: g.alloc(S, h, width, false),
        gram: g.alloc(tokens::gram_size(HEADS), 1, 1, true),
        branch: g.alloc(S, parts, 1, true),
    };
    for (blocks, filter) in &w.groups {
        let y = fused_group(g, &planes, blocks, x);
        x = fused(g, PIPE_CONV, &[y, x], fp32, *filter);
    }
    let x = norm(g, PIPE_LAST_NORM, x, w.last_norm, false);
    // Repeating the first convolution costs less than holding its output through the trunk.
    let first = shallow(g);
    let x = fused(g, PIPE_CONV_HALF, &[x, first], false, w.after);
    let stage = STAGE_UPSAMPLE;
    let work = WorkSize::Groups(n * parts);
    let mut x = g.dispatch(
        Some(PIPE_BEFORE_UP),
        0,
        &[x],
        64,
        h,
        width,
        false,
        work,
        stage,
        |p| {
            p.weights = upscale::filter(w.before_up);
        },
    );
    for filter in w.up {
        let work = WorkSize::Groups(4 * n * tiles(x.h, 16) * tiles(x.w, 16));
        let (h2, w2) = (2 * x.h, 2 * x.w);
        x = g.dispatch(
            Some(PIPE_UPSAMPLE),
            0,
            &[x],
            64,
            h2,
            w2,
            false,
            work,
            stage,
            |p| {
                p.weights = upscale::filter(filter);
                (p.h, p.w) = (x.h, x.w);
            },
        );
    }
    upscale::conv_tail(g, PIPE_TAIL, x, w.last, 1, (x.h, x.w), stage)
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    let invalid = |text: &str| Err(InferError::InvalidArgument(text.into()));
    if package.schema != ModelFamily::DAT2.expected_schema() {
        return invalid("Unsupported DAT2 model payload version");
    }
    let net = NetworkLayout::build(false)?;
    let data = package.section(3);
    if !package.section(2).is_empty() || package.section(4).len() != 32 || data.len() != net.bytes {
        return invalid("Invalid DAT2 metadata or weight layout");
    }
    let pipe = |acc32, acc16| ExtraPipeline {
        fp32: acc32,
        mixed: acc32,
        fp16: acc32,
        coopmat: Some(acc16),
    };
    let extra_pipelines = vec![
        tokens::PIPELINE,
        ExtraPipeline {
            fp32: shaders::DAT2_OPS,
            mixed: shaders::DAT2_OPS_HALF,
            fp16: shaders::DAT2_OPS_HALF,
            coopmat: None,
        },
        pipe(shaders::DAT2_FIRST_NORM, shaders::DAT2_FIRST_NORM_FULL_HALF),
        pipe(shaders::DAT2_LAST_NORM, shaders::DAT2_LAST_NORM_FULL_HALF),
        pipe(shaders::DAT2_NORM, shaders::DAT2_NORM_FULL_HALF),
        pipe(shaders::DAT2_ATTENTION, shaders::DAT2_ATTENTION_FULL_HALF),
        pipe(shaders::DAT2_BRANCH, shaders::DAT2_BRANCH),
        pipe(shaders::DAT2_PROJECT, shaders::DAT2_PROJECT_FULL_HALF),
        pipe(
            shaders::DAT2_PROJECT_CHANNEL,
            shaders::DAT2_PROJECT_CHANNEL_FULL_HALF,
        ),
        pipe(shaders::DAT2_FFN, shaders::DAT2_FFN_FULL_HALF),
        pipe(shaders::DAT2_FFN_QKV, shaders::DAT2_FFN_QKV_FULL_HALF),
        pipe(shaders::DAT2_FFN_GRAM, shaders::DAT2_FFN_GRAM_FULL_HALF),
        pipe(shaders::FDAT_XL_CONV, shaders::FDAT_XL_CONV_FULL_HALF),
        pipe(shaders::FDAT_XL_CONV_HALF, shaders::FDAT_XL_CONV_FULL_HALF),
        pipe(shaders::DAT2_BEFORE_UP, shaders::DAT2_BEFORE_UP_FULL_HALF),
        pipe(shaders::DAT2_UPSAMPLE, shaders::DAT2_UPSAMPLE_FULL_HALF),
        pipe(shaders::ESRGAN_TAIL, shaders::ESRGAN_TAIL),
    ];
    // Both tiles of `dat2/window.comp`.
    const SHARED: usize = 2 * 64 * 24 * 16;
    let session = NhwcSession::open(options, |precision, matrix_shared| {
        let matrix = matrix_shared as usize >= SHARED;
        let mut weights = pack_weights(data, &net, precision, matrix)?;
        let bytes = std::mem::take(&mut weights.bytes);
        let weights = Arc::new(weights);
        Ok(NhwcModel {
            info: ModelInfo {
                kernel: "dat2",
                scale: 4,
                context: 0,
            },
            constraints: TilingConstraints {
                alignment: 1,
                minimum: 1,
                internal_border: 0,
                fixed_spatial_through: 0,
            },
            ops_shader: shaders::COMMON_UPSCALE_OPS,
            ops_shader_half: shaders::COMMON_UPSCALE_OPS_HALF,
            extra_pipelines,
            needs_fp32_conv_out: matrix,
            matrix,
            min_workgroup_size: if matrix { 384 } else { 64 },
            silu_kind: None,
            silu_stage: 0,
            stage_names: &STAGE_NAMES,
            weights: bytes,
            check_shape: Box::new(|shape| Dat2Shape::from_shape(shape).map(|_| ())),
            build_graph: Box::new(move |g, input| {
                if g.cooperative_matrix() {
                    build_matrix_graph(g, &weights, input)
                } else {
                    build_plain_graph(g, &weights, input)
                }
            }),
        })
    })?;
    Ok(Box::new(session))
}

#[test]
fn channel_map_matrices_carry_the_biases() {
    let layout = NetworkLayout::build(false).unwrap();
    let mut data = vec![0u8; layout.bytes];
    let block = &layout.groups[0].blocks[0];
    let mut set = |at: usize, v: f32| data[at..at + 4].copy_from_slice(&v.to_le_bytes());
    set(block.ci_w1 + (3 * PAD + 5) * 4, 2.0);
    set(block.ci_b1 + 3 * 4, -1.0);
    set(block.ci_w2 + (7 * MAP_HIDDEN + 3) * 4, 4.0);
    set(block.ci_b2 + 7 * 4, 0.5);
    let mut source = Source {
        data: &data,
        packer: Packer::new(WeightPrecision::Fp32),
        matrix: false,
    };
    let [first, second] = source.channel_map(block);
    let bytes = &source.packer.bytes;
    // The mean has 3 in slot 5, and the shader puts 1 in slot 30.
    let hidden: Vec<f32> = read_f32(bytes, first, (MAP_HIDDEN + 1) * PAD)
        .as_chunks::<PAD>()
        .0
        .iter()
        .map(|row| 3.0 * row[5] + row[30])
        .collect();
    assert_eq!(hidden[3], 5.0);
    // GELU leaves 5 and 10 unchanged here.
    let row = read_f32(bytes, second + 7 * 24 * 4, 24);
    let out: f32 = row.iter().zip(&hidden).map(|(w, v)| w * v).sum();
    assert!((out - 20.5).abs() < 1e-5);
}
