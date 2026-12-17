//! ESRGAN on the shared NHWC Vulkan runtime. With cooperative matrices, models with 64 features and
//! 32 growth channels run each convolution in one kernel with the pointwise work around it.

use std::sync::Arc;

use pemulih_gambar_common::{ModelInfo, ModelPackage, TilingConstraints};
use pemulih_gambar_vulkan::shaders;

use super::network::{Architecture, Filter, Network, parse_architecture};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::vulkan::nhwc::{
    ExtraPipeline, Graph, NhwcModel, NhwcSession, Tensor, WeightPrecision, WorkSize,
};
use crate::kernels::vulkan::pack::{Offsets, Packer, read_f32};
use crate::kernels::vulkan::upscale;
use crate::session::SessionOptions;

const STAGE_IO: usize = 0;
const STAGE_GROWTH: usize = 1;
const STAGE_RESIDUAL: usize = 2;
const STAGE_TAIL: usize = 3;
const STAGE_NAMES: [&str; 4] = [
    "gpu_io_ns",
    "gpu_growth_ns",
    "gpu_residual_ns",
    "gpu_tail_ns",
];

/// Growth convolutions 1 to 4 are the first pipelines.
const PIPE_RESIDUAL: usize = 4;
const PIPE_BODY: usize = 5;
const PIPE_LEAKY: usize = 6;
const PIPE_UPCONV: usize = 7;
const PIPE_TAIL: usize = 8;

/// Shared memory of `esrgan/conv.comp`.
const MATRIX_SHARED: u32 = 18 * 18 * 9 * 16;
const RESIDUAL_SCALE: f32 = 0.2;

struct Weights {
    bytes: Vec<u8>,
    first: Offsets,
    /// Five convolutions for each dense block.
    dense: Vec<[Offsets; 5]>,
    body: Offsets,
    upconvs: Vec<Offsets>,
    hr: Offsets,
    last: Offsets,
}

struct Source<'a> {
    data: &'a [u8],
    packer: Packer,
    matrix: bool,
}

impl Source<'_> {
    fn read(&self, f: &Filter) -> (Vec<f32>, Vec<f32>) {
        (
            read_f32(self.data, f.weight, f.cout * f.cin * 9),
            read_f32(self.data, f.bias, f.cout),
        )
    }

    /// For the shared convolutions: OIHW to OHWI, with both channel counts padded to fours.
    fn plain(&mut self, f: &Filter) -> Result<Offsets> {
        let (weight, mut bias) = self.read(f);
        let (cin, cout) = (f.cin.next_multiple_of(4), f.cout.next_multiple_of(4));
        let mut ohwi = vec![0.0; cout * 9 * cin];
        for (i, &v) in weight.iter().enumerate() {
            let (o, c, tap) = (i / 9 / f.cin, i / 9 % f.cin, i % 9);
            ohwi[(o * 9 + tap) * cin + c] = v;
        }
        bias.resize(cout, 0.0);
        self.packer.conv(&ohwi, Some(&bias))
    }

    fn conv(&mut self, f: &Filter) -> Result<Offsets> {
        if !self.matrix {
            return self.plain(f);
        }
        let (weight, mut bias) = self.read(f);
        let cout = f.cout.next_multiple_of(16);
        bias.resize(cout, 0.0);
        let at = |o: usize, t: usize, i: usize| {
            let v = weight.get((o * f.cin + i) * 9 + t);
            v.copied().unwrap_or(0.0)
        };
        self.packer.matrix(9, f.cin, cout, at, &bias)
    }

    /// Folds nearest 2x upsampling into the filter: 4 output phases of 2x2 input taps.
    fn upconv(&mut self, f: &Filter) -> Result<Offsets> {
        if !self.matrix {
            return self.plain(f);
        }
        let (weight, bias) = self.read(f);
        let at = |o: usize, t: usize, i: usize| {
            let (phase, tap) = (t / 4, t % 4);
            upconv_taps(phase / 2, tap / 2)
                .flat_map(|y| upconv_taps(phase % 2, tap % 2).map(move |x| 3 * y + x))
                .map(|k| weight[(o * f.cin + i) * 9 + k])
                .sum()
        };
        self.packer.matrix(16, f.cin, f.cout, at, &bias)
    }
}

/// Filter positions along one axis that read input pixel `tap` (0 is the earlier one) of an output
/// pixel with parity `phase`, after nearest 2x upsampling.
fn upconv_taps(phase: usize, tap: usize) -> impl Iterator<Item = usize> + Clone {
    (0..3).filter(move |k| (phase + k).div_ceil(2) == phase + tap)
}

fn pack_weights(
    data: &[u8],
    net: &Network,
    precision: WeightPrecision,
    matrix: bool,
) -> Result<Weights> {
    let mut source = Source {
        data,
        packer: Packer::new(precision),
        matrix,
    };
    let first = source.plain(&net.conv_first)?;
    let mut dense = Vec::with_capacity(3 * net.blocks.len());
    for rdb in net.blocks.iter().flat_map(|block| &block.rdbs) {
        let mut convs = [Offsets::default(); 5];
        for (slot, conv) in convs.iter_mut().zip(&rdb.convs) {
            *slot = source.conv(conv)?;
        }
        dense.push(convs);
    }
    let body = source.conv(&net.conv_body)?;
    let upconvs = net.upconvs.iter().map(|f| source.upconv(f));
    let upconvs = upconvs.collect::<Result<_>>()?;
    Ok(Weights {
        first,
        dense,
        body,
        upconvs,
        hr: source.conv(&net.hr_conv0)?,
        last: source.conv(&net.hr_conv1)?,
        bytes: source.packer.bytes,
    })
}

/// Runs a fused kernel over tiles of the first input.
#[allow(clippy::too_many_arguments)]
fn fused(
    g: &mut Graph,
    pipe: usize,
    inputs: &[Tensor],
    c: i32,
    scale: i32,
    filter: Offsets,
    stage: usize,
    conv_scale: f32,
) -> Tensor {
    let x = inputs[0];
    let work = WorkSize::Groups(g.batch() * upscale::tiles(x.h, 16) * upscale::tiles(x.w, 16));
    let (h, w) = (x.h * scale, x.w * scale);
    g.dispatch(Some(pipe), 0, inputs, c, h, w, false, work, stage, |p| {
        p.weights = upscale::filter(filter);
        (p.h, p.w) = (x.h, x.w);
        p.scratch = conv_scale.to_bits() as i32;
    })
}

fn build_matrix_graph(g: &mut Graph, weights: &Weights, x: Tensor) -> Tensor {
    let first = plain(g, x, 64, weights.first, STAGE_GROWTH);
    let mut x = first;
    for block in weights.dense.as_chunks::<3>().0 {
        let outer = x;
        for (index, convs) in block.iter().enumerate() {
            // Four planar groups of 32 channels, one written by each convolution.
            let growth = fused(g, 0, &[x], 128, 1, convs[0], STAGE_GROWTH, 1.0);
            let groups = g.batch() * upscale::tiles(x.h, 16) * upscale::tiles(x.w, 16);
            for (group, &conv) in convs.iter().enumerate().take(4).skip(1) {
                let work = WorkSize::Groups(groups);
                let inputs = [x, growth];
                g.dispatch_in_place(Some(group), 0, &inputs, growth, work, STAGE_GROWTH, |p| {
                    p.weights = upscale::filter(conv);
                    p.channel_offset = group as i32;
                });
            }
            let inputs = [x, growth, x, outer];
            let inputs = &inputs[..if index == 2 { 4 } else { 3 }];
            x = fused(
                g,
                PIPE_RESIDUAL,
                inputs,
                64,
                1,
                convs[4],
                STAGE_RESIDUAL,
                RESIDUAL_SCALE,
            );
        }
    }
    x = fused(
        g,
        PIPE_BODY,
        &[x, x, first],
        64,
        1,
        weights.body,
        STAGE_RESIDUAL,
        1.0,
    );
    for &up in &weights.upconvs {
        x = fused(g, PIPE_UPCONV, &[x], 64, 2, up, STAGE_TAIL, 1.0);
    }
    fused(g, PIPE_LEAKY, &[x], 64, 1, weights.hr, STAGE_TAIL, 1.0)
}

fn plain(g: &mut Graph, x: Tensor, c: i32, f: Offsets, stage: usize) -> Tensor {
    g.conv(x, c, 3, f.weight, f.bias, stage)
}

fn build_plain_graph(g: &mut Graph, arch: Architecture, weights: &Weights, x: Tensor) -> Tensor {
    let (nf, gc) = (arch.num_filters, arch.growth_channels);
    let leaky =
        |g: &mut Graph, x: Tensor, stage| upscale::pointwise(g, upscale::LEAKY, &[x], x.c, stage);
    let first = plain(g, x, nf, weights.first, STAGE_GROWTH);
    let mut x = first;
    for block in weights.dense.as_chunks::<3>().0 {
        let outer = x;
        for convs in block {
            let mut dense = x;
            for &conv in &convs[..4] {
                let y = plain(g, dense, gc, conv, STAGE_GROWTH);
                let y = leaky(g, y, STAGE_GROWTH);
                let c = dense.c + gc;
                dense = upscale::pointwise(g, upscale::CONCAT, &[dense, y], c, STAGE_GROWTH);
            }
            let y = plain(g, dense, nf, convs[4], STAGE_RESIDUAL);
            x = upscale::add_scaled(g, y, RESIDUAL_SCALE, x, STAGE_RESIDUAL);
        }
        x = upscale::add_scaled(g, x, RESIDUAL_SCALE, outer, STAGE_RESIDUAL);
    }
    let y = plain(g, x, nf, weights.body, STAGE_RESIDUAL);
    x = upscale::add_scaled(g, y, 1.0, first, STAGE_RESIDUAL);
    for &up in &weights.upconvs {
        let y = upscale::nearest(g, x, STAGE_TAIL);
        let y = plain(g, y, nf, up, STAGE_TAIL);
        x = leaky(g, y, STAGE_TAIL);
    }
    let y = plain(g, x, nf, weights.hr, STAGE_TAIL);
    leaky(g, y, STAGE_TAIL)
}

fn build_graph(g: &mut Graph, arch: Architecture, weights: &Weights, input: Tensor) -> Tensor {
    let channels = arch.in_nc_internal().next_multiple_of(4) as i32;
    let x = upscale::pack(g, input, channels, arch.shuffle_factor, None, STAGE_IO);
    let out = (input.h * arch.scale, input.w * arch.scale);
    if g.cooperative_matrix() {
        let x = build_matrix_graph(g, weights, x);
        return upscale::conv_tail(g, PIPE_TAIL, x, weights.last, 1, out, STAGE_TAIL);
    }
    let x = build_plain_graph(g, arch, weights, x);
    let y = plain(g, x, 4, weights.last, STAGE_TAIL);
    upscale::unpack(g, y, 1, out, None, STAGE_IO)
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    if package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported ESRGAN model payload version".into(),
        ));
    }
    let arch = parse_architecture(package.section(1))?;
    let net = Network::build(arch, false, false, false, false, false);
    let data = package.section(3);
    if package.section(4).len() != 32 || !package.section(2).is_empty() || data.len() != net.bytes {
        return Err(InferError::InvalidArgument(
            "Invalid ESRGAN metadata or weight layout".into(),
        ));
    }
    let pipe = |acc32, acc16| ExtraPipeline {
        fp32: acc32,
        mixed: acc32,
        fp16: acc32,
        coopmat: Some(acc16),
    };
    let session = NhwcSession::open(options, |precision, matrix_shared| {
        let matrix = matrix_shared >= MATRIX_SHARED && (arch.nf(), arch.gc()) == (64, 32);
        let mut weights = pack_weights(data, &net, precision, matrix)?;
        let bytes = std::mem::take(&mut weights.bytes);
        let weights = Arc::new(weights);
        Ok(NhwcModel {
            info: ModelInfo {
                kernel: "esrgan",
                scale: arch.scale_u32(),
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
            extra_pipelines: vec![
                pipe(
                    shaders::ESRGAN_GROWTH_64,
                    shaders::ESRGAN_GROWTH_64_FULL_HALF,
                ),
                pipe(
                    shaders::ESRGAN_GROWTH_96,
                    shaders::ESRGAN_GROWTH_96_FULL_HALF,
                ),
                pipe(
                    shaders::ESRGAN_GROWTH_128,
                    shaders::ESRGAN_GROWTH_128_FULL_HALF,
                ),
                pipe(
                    shaders::ESRGAN_GROWTH_160,
                    shaders::ESRGAN_GROWTH_160_FULL_HALF,
                ),
                pipe(shaders::ESRGAN_RESIDUAL, shaders::ESRGAN_RESIDUAL_FULL_HALF),
                pipe(shaders::ESRGAN_BODY, shaders::ESRGAN_BODY_FULL_HALF),
                // As in CUDA, the tail accumulates in FP32 in every mode.
                pipe(shaders::ESRGAN_LEAKY, shaders::ESRGAN_LEAKY),
                pipe(shaders::ESRGAN_UPCONV, shaders::ESRGAN_UPCONV),
                pipe(shaders::ESRGAN_TAIL, shaders::ESRGAN_TAIL),
            ],
            needs_fp32_conv_out: false,
            matrix,
            min_workgroup_size: 128,
            silu_kind: None,
            silu_stage: 0,
            stage_names: &STAGE_NAMES,
            weights: bytes,
            check_shape: Box::new(move |shape| arch.checked_shape(shape).map(|_| ())),
            build_graph: Box::new(move |g, input| build_graph(g, arch, &weights, input)),
        })
    })?;
    Ok(Box::new(session))
}

#[test]
fn upconv_folds_every_filter_position_once() {
    // Output pixel 2i + phase reads upsampled pixels 2i + phase + k - 1, so input i - 1 + phase + tap.
    for phase in 0..2 {
        let taps: Vec<Vec<_>> = (0..2).map(|t| upconv_taps(phase, t).collect()).collect();
        let expected = [[vec![0], vec![1, 2]], [vec![0, 1], vec![2]]];
        assert_eq!(taps, expected[phase]);
    }
}
