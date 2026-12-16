use std::sync::Arc;

use half::f16;
use pemulih_gambar_common::{ModelInfo, ModelPackage, Shape, TilingConstraints};

use super::network::{Architecture, Meta, Network, parse_architecture};
use super::parameter_offsets;
use crate::error::{InferError, Result, narrow};
use crate::kernel::KernelSession;
use crate::kernels::vulkan::nhwc::{
    ExtraPipeline, Graph, NhwcModel, NhwcSession, Tensor, WeightPrecision, WorkSize,
};
use crate::session::SessionOptions;

const OP_INPUT_CONV: i32 = 0;
const OP_OUTPUT_CONV: i32 = 1;
const OP_SHUFFLE_CONCAT: i32 = 2;

const NORM_ONLY: i32 = 0;
const NORM_POOL_RESIDUAL: i32 = 1;
const NORM_MISH_RESIDUAL: i32 = 2;
const NORM_MISH: i32 = 3;
const NORM_MISH_RESIDUAL_ONLY: i32 = 4;
const NORM_MISH_ONLY: i32 = 5;
const NORM_UNSHUFFLE: i32 = 6;

const PIPE_NORM: usize = 0;
const PIPE_LOCAL_GATE: usize = 1;
const PIPE_POOL_PROJECT: usize = 2;
const PIPE_INCEPTION: usize = 3;
const PIPE_ATTN_PREPARE: usize = 4;
const PIPE_ATTN_REDUCE: usize = 5;
const PIPE_ATTN_GATE: usize = 6;

const STAGE_IO: usize = 0;
const STAGE_NORM: usize = 1;
const STAGE_CONV: usize = 2;
const STAGE_LOCAL: usize = 3;
const STAGE_INCEPTION: usize = 4;
const STAGE_ATTN: usize = 5;
const STAGE_SHUFFLE: usize = 6;

const STAGE_NAMES: [&str; 7] = [
    "gpu_io_ns",
    "gpu_norm_ns",
    "gpu_conv_ns",
    "gpu_local_ns",
    "gpu_inception_ns",
    "gpu_attention_ns",
    "gpu_shuffle_ns",
];

#[derive(Clone, Copy)]
struct MetaOffsets {
    dim: i32,
    norm_scale: usize,
    norm_offset: usize,
    expand_w: usize,
    expand_b: usize,
    local_w: usize,
    local_b: usize,
    sca_w: usize,
    sca_b: usize,
    gamma0: usize,
    glob_scale: usize,
    glob_offset: usize,
    inception_w: usize,
    inception_b: usize,
    fc1_w: usize,
    fc1_b: usize,
    fc2_w: usize,
    fc2_b: usize,
    gamma1: usize,
}

#[derive(Clone, Copy)]
struct LatentOffsets {
    scale: usize,
    offset: usize,
    fc1_w: usize,
    fc1_b: usize,
    qkv_w: usize,
    qkv_b: usize,
    fc2_w: usize,
    fc2_b: usize,
}

#[derive(Clone)]
struct LevelOffsets {
    dim: i32,
    blocks: Vec<MetaOffsets>,
    scale_w: usize,
    shor_w: usize,
    shor_b: usize,
}

struct PackedWeights {
    bytes: Vec<u8>,
    in_w: usize,
    in_b: usize,
    out_w: usize,
    out_b: usize,
    encoder: Vec<LevelOffsets>,
    latent: Vec<LatentOffsets>,
    decoder: Vec<LevelOffsets>,
}

fn ceil_div(value: i32, divisor: i32) -> i32 {
    (value - 1) / divisor + 1
}

fn norm_groups(n: i32, h: i32, w: i32, channels: i32) -> i32 {
    let quartets = channels / 4;
    let mut threads = 64;
    while threads > quartets || quartets % threads != 0 {
        threads >>= 1;
    }
    ceil_div(n * h * w, 64 / threads)
}

fn push_f32_slice(out: &mut Vec<u8>, values: &[f32]) -> usize {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    start
}

fn push_conv_weights(
    out: &mut Vec<u8>,
    values: &[f32],
    precision: WeightPrecision,
) -> Result<usize> {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    if precision == WeightPrecision::Fp32 {
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    } else {
        for &v in values {
            let h = f16::from_f32(v);
            if v.is_finite() && h.is_infinite() {
                return Err(InferError::InvalidArgument(
                    "GateRV2 weights exceed the finite FP16 range".into(),
                ));
            }
            out.extend_from_slice(&h.to_le_bytes());
        }
    }
    Ok(start)
}

fn push_conv_bias(out: &mut Vec<u8>, values: &[f32], precision: WeightPrecision) -> Result<usize> {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    if precision == WeightPrecision::Fp16 {
        for &v in values {
            let h = f16::from_f32(v);
            if v.is_finite() && h.is_infinite() {
                return Err(InferError::InvalidArgument(
                    "GateRV2 biases exceed the finite FP16 range".into(),
                ));
            }
            out.extend_from_slice(&h.to_le_bytes());
        }
    } else {
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(start)
}

fn slice_f32<'a>(values: &'a [f32], counts: &[u64], offsets: &[usize], index: usize) -> &'a [f32] {
    let start = offsets[index] / 4;
    let count = counts[index] as usize;
    &values[start..start + count]
}

fn reorder_krsc(
    src: &[f32],
    outputs: usize,
    inputs: usize,
    row_fn: impl Fn(usize) -> usize,
) -> Vec<f32> {
    let mut dst = vec![0.0f32; outputs * inputs * 9];
    for o in 0..outputs {
        let dst_o = row_fn(o);
        for i in 0..inputs {
            for t in 0..9 {
                dst[(dst_o * 9 + t) * inputs + i] = src[(o * inputs + i) * 9 + t];
            }
        }
    }
    dst
}

fn pack_local_gate_weights(src: &[f32], channels: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    for tap in 0..18 {
        for pair in 0..(channels / 2) {
            let packed = tap * 2 * channels + 4 * pair;
            for side in 0..2 {
                for output in 0..2 {
                    dst[packed + 2 * side + output] =
                        src[(side * channels + 2 * pair + output) * 18 + tap];
                }
            }
        }
    }
    dst
}

fn pack_inception_weights(sq: &[f32], row: &[f32], col: &[f32], band: usize) -> Vec<f32> {
    let mut dst = Vec::with_capacity(31 * band);
    for (src, taps) in [(sq, 9usize), (row, 11), (col, 11)] {
        for t in 0..taps {
            for b in 0..band {
                dst.push(src[b * taps + t]);
            }
        }
    }
    dst
}

fn pack_weights(
    net: &Network,
    data: &[u8],
    package_offsets: &[usize],
    precision: WeightPrecision,
) -> Result<PackedWeights> {
    let mut values = vec![0f32; data.len() / 4];
    for (dst, chunk) in values.iter_mut().zip(data.as_chunks::<4>().0) {
        *dst = f32::from_le_bytes(*chunk);
    }
    let get = |idx: usize| slice_f32(&values, &net.counts, package_offsets, idx);

    let mut out = Vec::with_capacity(data.len() / 2);
    let in_w = push_f32_slice(&mut out, get(net.in_w));
    let in_b = push_f32_slice(&mut out, get(net.in_b));
    let out_w = push_f32_slice(&mut out, get(net.out_w));
    let out_b = push_f32_slice(&mut out, get(net.out_b));

    let pack_meta = |out: &mut Vec<u8>, m: &Meta| -> Result<MetaOffsets> {
        let dim = m.dim as usize;
        let band = dim / 8;
        let local_packed = pack_local_gate_weights(get(m.local_w), dim);
        let incept_w = pack_inception_weights(get(m.square_w), get(m.row_w), get(m.column_w), band);
        let mut incept_b = Vec::with_capacity(3 * band);
        incept_b.extend_from_slice(get(m.square_b));
        incept_b.extend_from_slice(get(m.row_b));
        incept_b.extend_from_slice(get(m.column_b));

        Ok(MetaOffsets {
            dim: m.dim,
            norm_scale: push_f32_slice(out, get(m.norm_scale)),
            norm_offset: push_f32_slice(out, get(m.norm_offset)),
            expand_w: push_conv_weights(out, get(m.expand_w), precision)?,
            expand_b: push_conv_bias(out, get(m.expand_b), precision)?,
            local_w: push_f32_slice(out, &local_packed),
            local_b: push_f32_slice(out, get(m.local_b)),
            sca_w: push_f32_slice(out, get(m.sca_w)),
            sca_b: push_f32_slice(out, get(m.sca_b)),
            gamma0: push_f32_slice(out, get(m.gamma0)),
            glob_scale: push_f32_slice(out, get(m.glob_scale)),
            glob_offset: push_f32_slice(out, get(m.glob_offset)),
            inception_w: push_f32_slice(out, &incept_w),
            inception_b: push_f32_slice(out, &incept_b),
            fc1_w: push_conv_weights(out, get(m.fc1_w), precision)?,
            fc1_b: push_conv_bias(out, get(m.fc1_b), precision)?,
            fc2_w: push_conv_weights(out, get(m.fc2_w), precision)?,
            fc2_b: push_conv_bias(out, get(m.fc2_b), precision)?,
            gamma1: push_f32_slice(out, get(m.gamma1)),
        })
    };

    let mut encoder = Vec::with_capacity(net.encoder.len());
    for level in &net.encoder {
        let mut blocks = Vec::with_capacity(level.blocks.len());
        for m in &level.blocks {
            blocks.push(pack_meta(&mut out, m)?);
        }
        let dim = level.dim as usize;
        let krsc = reorder_krsc(get(level.scale_w), dim / 2, dim, |o| o);
        let scale_w = push_conv_weights(&mut out, &krsc, precision)?;
        encoder.push(LevelOffsets {
            dim: level.dim,
            blocks,
            scale_w,
            shor_w: 0,
            shor_b: 0,
        });
    }

    let mut latent = Vec::with_capacity(net.latent.len());
    for b in &net.latent {
        latent.push(LatentOffsets {
            scale: push_f32_slice(&mut out, get(b.scale)),
            offset: push_f32_slice(&mut out, get(b.offset)),
            fc1_w: push_conv_weights(&mut out, get(b.fc1_w), precision)?,
            fc1_b: push_conv_bias(&mut out, get(b.fc1_b), precision)?,
            qkv_w: push_conv_weights(&mut out, get(b.qkv_w), precision)?,
            qkv_b: push_f32_slice(&mut out, get(b.qkv_b)),
            fc2_w: push_conv_weights(&mut out, get(b.fc2_w), precision)?,
            fc2_b: push_conv_bias(&mut out, get(b.fc2_b), precision)?,
        });
    }

    let mut decoder = Vec::with_capacity(net.decoder.len());
    for level in &net.decoder {
        let half = level.dim as usize;
        let dim = 2 * half;
        let krsc = reorder_krsc(get(level.scale_w), 2 * dim, dim, |o| (o % 4) * half + o / 4);
        let scale_w = push_conv_weights(&mut out, &krsc, precision)?;
        let shor_w = push_conv_weights(&mut out, get(level.shor_w), precision)?;
        let shor_b = push_conv_bias(&mut out, get(level.shor_b), precision)?;
        let mut blocks = Vec::with_capacity(level.blocks.len());
        for m in &level.blocks {
            blocks.push(pack_meta(&mut out, m)?);
        }
        decoder.push(LevelOffsets {
            dim: level.dim,
            blocks,
            scale_w,
            shor_w,
            shor_b,
        });
    }

    Ok(PackedWeights {
        bytes: out,
        in_w,
        in_b,
        out_w,
        out_b,
        encoder,
        latent,
        decoder,
    })
}

fn checked_shape(shape: Shape, arch: Architecture) -> Result<()> {
    if shape.rank != 4 || shape.dimensions[1] != 3 {
        return Err(InferError::InvalidArgument(
            "GateRV2 input requires RGB NCHW".into(),
        ));
    }
    let n = shape.dimensions[0];
    let h = shape.dimensions[2];
    let w = shape.dimensions[3];
    if n == 0 || h == 0 || w == 0 || n > 4096 || h > 65536 || w > 65536 {
        return Err(InferError::InvalidArgument(
            "Batch, height and width must be positive and fit native indexing".into(),
        ));
    }
    let n: i32 = narrow(n, "GateRV2 batch")?;
    let h: i32 = narrow(h, "GateRV2 height")?;
    let w: i32 = narrow(w, "GateRV2 width")?;
    let align = arch.alignment;
    let pad_h = (align - h % align) % align;
    let pad_w = (align - w % align) % align;
    if pad_h >= h || pad_w >= w {
        return Err(InferError::InvalidArgument(format!(
            "GateRV2 reflection padding is invalid for {h}x{w}"
        )));
    }
    let ph = (h + align - 1) / align * align;
    let pw = (w + align - 1) / align * align;
    let total = (n as u64) * (ph as u64) * (pw as u64) * 3 * arch.base as u64;
    if total > (i32::MAX as u64) - 256 {
        return Err(InferError::InvalidArgument(
            "Requested shape exceeds native tensor indexing limits".into(),
        ));
    }
    Ok(())
}

fn first_norm(level: &LevelOffsets) -> Option<(usize, usize)> {
    level.blocks.first().map(|b| (b.norm_scale, b.norm_offset))
}

fn build_blocks(
    g: &mut Graph,
    mut x: Tensor,
    mut norm: Option<Tensor>,
    blocks: &[MetaOffsets],
    after_norm: Option<(usize, usize)>,
) -> (Tensor, Option<Tensor>) {
    let n = x.h.max(1);
    let _ = n;
    for (idx, m) in blocks.iter().enumerate() {
        let next_norm = if idx + 1 < blocks.len() {
            Some((blocks[idx + 1].norm_scale, blocks[idx + 1].norm_offset))
        } else {
            after_norm
        };
        let norm_in = norm.expect("block enters normalized");
        let c = m.dim;
        let h = x.h;
        let w = x.w;
        let batch = x_batch(g, norm_in);
        let exp = g.conv(norm_in, 2 * c, 1, m.expand_w, Some(m.expand_b), STAGE_CONV);

        let pairs = c / 2;
        let columns = 128 / pairs;
        let tiles_x = ceil_div(w, columns);
        let tiles_y = ceil_div(h, 4);
        let tiles = tiles_x * tiles_y;
        let (gated, partial) = g.dispatch_pair(
            Some(PIPE_LOCAL_GATE),
            0,
            &[exp],
            (c, h, w, false),
            (c, 1, tiles, true),
            WorkSize::Groups(batch * tiles),
            STAGE_LOCAL,
            |p| {
                p.weights = [m.local_w as i32, m.local_b as i32, 0, 0];
            },
        );
        let mul = g.dispatch(
            Some(PIPE_POOL_PROJECT),
            0,
            &[partial],
            c,
            1,
            1,
            true,
            WorkSize::Groups(batch * ceil_div(c, 4)),
            STAGE_LOCAL,
            |p| {
                p.input_h = h;
                p.input_w = w;
                p.scratch = tiles;
                p.weights = [m.sca_w as i32, m.sca_b as i32, m.gamma0 as i32, 0];
            },
        );

        let ng = norm_groups(batch, h, w, c);
        let (norm_glob, x_mid) = g.dispatch_pair(
            Some(PIPE_NORM),
            NORM_POOL_RESIDUAL,
            &[gated, mul, x],
            (c, h, w, false),
            (c, h, w, false),
            WorkSize::Groups(ng),
            STAGE_NORM,
            |p| {
                p.weights = [m.glob_scale as i32, m.glob_offset as i32, 0, 0];
            },
        );
        x = x_mid;

        let hidden = 3 * c / 2;
        let band = c / 8;
        let fc1 = g.conv(norm_glob, 2 * hidden, 1, m.fc1_w, Some(m.fc1_b), STAGE_CONV);
        let inception_groups = if band % 4 == 0 {
            let id_quartets = (hidden - 3 * band) / 4;
            let id_groups = ceil_div(batch * h * w * id_quartets, 256);
            let band_groups = 3 * (band / 4) * batch * ceil_div(h, 16) * ceil_div(w, 16);
            id_groups + band_groups
        } else {
            ceil_div(batch * h * w * hidden, 256)
        };
        let gate = g.dispatch(
            Some(PIPE_INCEPTION),
            0,
            &[fc1],
            hidden,
            h,
            w,
            false,
            WorkSize::Groups(inception_groups),
            STAGE_INCEPTION,
            |p| {
                p.weights = [m.inception_w as i32, m.inception_b as i32, 0, 0];
            },
        );
        let fc2 = g.conv(gate, c, 1, m.fc2_w, Some(m.fc2_b), STAGE_CONV);

        if let Some((scale, offset)) = next_norm {
            let (norm_next, x_next) = g.dispatch_pair(
                Some(PIPE_NORM),
                NORM_MISH_RESIDUAL,
                &[fc2, x],
                (c, h, w, false),
                (c, h, w, false),
                WorkSize::Groups(ng),
                STAGE_NORM,
                |p| {
                    p.weights = [scale as i32, offset as i32, m.gamma1 as i32, 0];
                },
            );
            x = x_next;
            norm = Some(norm_next);
        } else {
            x = g.dispatch(
                Some(PIPE_NORM),
                NORM_MISH_RESIDUAL_ONLY,
                &[fc2, x],
                c,
                h,
                w,
                false,
                WorkSize::Elements,
                STAGE_NORM,
                |p| {
                    p.weights = [0, 0, m.gamma1 as i32, 0];
                },
            );
            norm = None;
        }
    }
    (x, norm)
}

fn x_batch(g: &Graph, _t: Tensor) -> i32 {
    g.batch()
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    if package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported GateRV2 model payload version".into(),
        ));
    }
    let arch = parse_architecture(package.section(1))?;
    let net = Network::build(arch);
    let offsets = parameter_offsets(package, &net)?;
    let data = package.section(3);

    let session = NhwcSession::open(options, |weight_precision, _| {
        let packed = Arc::new(pack_weights(&net, data, &offsets, weight_precision)?);
        let bytes = packed.bytes.clone();
        let build_packed = Arc::clone(&packed);
        Ok(NhwcModel {
            info: ModelInfo {
                kernel: "gaterv2",
                scale: 1,
                context: 0,
            },
            constraints: TilingConstraints {
                alignment: arch.alignment,
                minimum: arch.alignment / 2 + 1,
                internal_border: 0,
                fixed_spatial_through: 0,
            },
            ops_shader: pemulih_gambar_vulkan::shaders::GATERV2_OPS,
            ops_shader_half: pemulih_gambar_vulkan::shaders::GATERV2_OPS_HALF,
            extra_pipelines: vec![
                ExtraPipeline {
                    fp32: pemulih_gambar_vulkan::shaders::GATERV2_NORM,
                    mixed: pemulih_gambar_vulkan::shaders::GATERV2_NORM_HALF,
                    fp16: pemulih_gambar_vulkan::shaders::GATERV2_NORM_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: pemulih_gambar_vulkan::shaders::GATERV2_LOCAL_GATE,
                    mixed: pemulih_gambar_vulkan::shaders::GATERV2_LOCAL_GATE_HALF,
                    fp16: pemulih_gambar_vulkan::shaders::GATERV2_LOCAL_GATE_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: pemulih_gambar_vulkan::shaders::GATERV2_POOL_PROJECT,
                    mixed: pemulih_gambar_vulkan::shaders::GATERV2_POOL_PROJECT_HALF,
                    fp16: pemulih_gambar_vulkan::shaders::GATERV2_POOL_PROJECT_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: pemulih_gambar_vulkan::shaders::GATERV2_INCEPTION,
                    mixed: pemulih_gambar_vulkan::shaders::GATERV2_INCEPTION_HALF,
                    fp16: pemulih_gambar_vulkan::shaders::GATERV2_INCEPTION_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: pemulih_gambar_vulkan::shaders::GATERV2_ATTN_PREPARE,
                    mixed: pemulih_gambar_vulkan::shaders::GATERV2_ATTN_PREPARE_HALF,
                    fp16: pemulih_gambar_vulkan::shaders::GATERV2_ATTN_PREPARE_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: pemulih_gambar_vulkan::shaders::GATERV2_ATTN_REDUCE,
                    mixed: pemulih_gambar_vulkan::shaders::GATERV2_ATTN_REDUCE_HALF,
                    fp16: pemulih_gambar_vulkan::shaders::GATERV2_ATTN_REDUCE_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: pemulih_gambar_vulkan::shaders::GATERV2_ATTN_GATE,
                    mixed: pemulih_gambar_vulkan::shaders::GATERV2_ATTN_GATE_HALF,
                    fp16: pemulih_gambar_vulkan::shaders::GATERV2_ATTN_GATE_HALF,
                    coopmat: None,
                },
            ],
            needs_fp32_conv_out: true,
            matrix: false,
            min_workgroup_size: 256,
            silu_kind: None,
            silu_stage: STAGE_NORM,
            stage_names: &STAGE_NAMES,
            weights: bytes,
            check_shape: Box::new(move |shape| checked_shape(shape, arch)),
            build_graph: Box::new(move |g: &mut Graph, input| {
                let p = &*build_packed;
                let batch = g.batch();
                let align = arch.alignment;
                let ph = (input.h + align - 1) / align * align;
                let pw = (input.w + align - 1) / align * align;
                let base = arch.base;

                let (mut x, mut norm) = if let Some((scale, offset)) = first_norm(&p.encoder[0]) {
                    let (x0, n0) = g.dispatch_pair(
                        None,
                        OP_INPUT_CONV,
                        &[input],
                        (base, ph, pw, false),
                        (base, ph, pw, false),
                        WorkSize::Pixels,
                        STAGE_IO,
                        |push| {
                            push.weights =
                                [p.in_w as i32, p.in_b as i32, scale as i32, offset as i32];
                        },
                    );
                    (x0, Some(n0))
                } else {
                    let x0 = g.dispatch(
                        None,
                        OP_INPUT_CONV,
                        &[input],
                        base,
                        ph,
                        pw,
                        false,
                        WorkSize::Pixels,
                        STAGE_IO,
                        |push| {
                            push.weights = [p.in_w as i32, p.in_b as i32, 0, 0];
                        },
                    );
                    (x0, None)
                };

                let levels = arch.levels;
                let mut skips = Vec::with_capacity(levels);
                for (li, level) in p.encoder.iter().enumerate() {
                    if !level.blocks.is_empty() && norm.is_none() {
                        let (scale, offset) = first_norm(level).unwrap();
                        norm = Some(g.dispatch(
                            Some(PIPE_NORM),
                            NORM_ONLY,
                            &[x],
                            x.c,
                            x.h,
                            x.w,
                            false,
                            WorkSize::Groups(norm_groups(batch, x.h, x.w, x.c)),
                            STAGE_NORM,
                            |push| {
                                push.weights = [scale as i32, offset as i32, 0, 0];
                            },
                        ));
                    }
                    let (x_out, _) = build_blocks(g, x, norm, &level.blocks, None);
                    x = x_out;
                    skips.push(x);
                    let down = g.conv(x, level.dim / 2, 3, level.scale_w, None, STAGE_CONV);
                    let next_norm = if li + 1 == levels {
                        Some((p.latent[0].scale, p.latent[0].offset))
                    } else {
                        first_norm(&p.encoder[li + 1])
                    };
                    let (scale, offset) = next_norm.unwrap_or((0, 0));
                    let (n_next, x_next) = g.dispatch_pair(
                        Some(PIPE_NORM),
                        NORM_UNSHUFFLE,
                        &[down],
                        (2 * level.dim, x.h / 2, x.w / 2, false),
                        (2 * level.dim, x.h / 2, x.w / 2, false),
                        WorkSize::Groups(norm_groups(batch, x.h / 2, x.w / 2, 2 * level.dim)),
                        STAGE_NORM,
                        |push| {
                            push.weights = [scale as i32, offset as i32, 0, 0];
                        },
                    );
                    x = x_next;
                    norm = next_norm.map(|_| n_next);
                }

                let c = arch.latent_dim();
                let k = arch.keys();
                let tokens = x.h * x.w;
                let chunks = ceil_div(tokens, 64);
                let slices = ceil_div(c, 32);
                let slot_size = k + c + k * c;
                let eps_bits = arch.eps.to_bits() as i32;

                for (bi, b) in p.latent.iter().enumerate() {
                    let norm_in = norm.expect("latent enters normalized");
                    let exp = g.conv(norm_in, 3 * c, 1, b.fc1_w, Some(b.fc1_b), STAGE_CONV);
                    let qkv = g.conv_slice_f32_out(
                        exp,
                        2 * c,
                        2 * k + c,
                        1,
                        b.qkv_w,
                        Some(b.qkv_b),
                        STAGE_CONV,
                    );
                    let parts = g.dispatch(
                        Some(PIPE_ATTN_PREPARE),
                        0,
                        &[qkv],
                        slot_size,
                        1,
                        chunks,
                        true,
                        WorkSize::Groups(chunks * batch * slices),
                        STAGE_ATTN,
                        |push| {
                            push.channels[0] = k;
                            push.output_channels = c;
                            push.h = x.h;
                            push.w = x.w;
                            push.scratch = eps_bits;
                        },
                    );
                    let state = if chunks == 1 {
                        parts
                    } else {
                        g.dispatch(
                            Some(PIPE_ATTN_REDUCE),
                            0,
                            &[parts],
                            slot_size,
                            1,
                            1,
                            true,
                            WorkSize::Groups(batch),
                            STAGE_ATTN,
                            |push| {
                                push.channels[0] = k;
                                push.output_channels = c;
                                push.h = x.h;
                                push.w = x.w;
                                push.scratch = eps_bits;
                            },
                        )
                    };
                    let gate = g.dispatch(
                        Some(PIPE_ATTN_GATE),
                        0,
                        &[exp, qkv, state],
                        3 * c / 2,
                        x.h,
                        x.w,
                        false,
                        WorkSize::Groups(ceil_div(batch * tokens * ((3 * c / 2) / 4), 64)),
                        STAGE_ATTN,
                        |push| {
                            push.channels[0] = k;
                            push.output_channels = c;
                        },
                    );
                    let fc2 = g.conv(gate, c, 1, b.fc2_w, Some(b.fc2_b), STAGE_CONV);
                    if bi + 1 < p.latent.len() {
                        let next = &p.latent[bi + 1];
                        let (n_next, x_next) = g.dispatch_pair(
                            Some(PIPE_NORM),
                            NORM_MISH,
                            &[fc2],
                            (c, x.h, x.w, false),
                            (c, x.h, x.w, false),
                            WorkSize::Groups(norm_groups(batch, x.h, x.w, c)),
                            STAGE_NORM,
                            |push| {
                                push.weights = [next.scale as i32, next.offset as i32, 0, 0];
                            },
                        );
                        x = x_next;
                        norm = Some(n_next);
                    } else {
                        x = g.dispatch(
                            Some(PIPE_NORM),
                            NORM_MISH_ONLY,
                            &[fc2],
                            c,
                            x.h,
                            x.w,
                            false,
                            WorkSize::Elements,
                            STAGE_NORM,
                            |_| {},
                        );
                        norm = None;
                    }
                }

                for (level, skip) in p.decoder.iter().zip(skips.into_iter().rev()) {
                    let dim = 2 * level.dim;
                    let up = g.conv(x, 2 * dim, 3, level.scale_w, None, STAGE_CONV);
                    let cat = g.dispatch(
                        None,
                        OP_SHUFFLE_CONCAT,
                        &[up, skip],
                        dim,
                        2 * x.h,
                        2 * x.w,
                        false,
                        WorkSize::Elements,
                        STAGE_SHUFFLE,
                        |_| {},
                    );
                    x = g.conv(
                        cat,
                        level.dim,
                        1,
                        level.shor_w,
                        Some(level.shor_b),
                        STAGE_CONV,
                    );
                    if let Some((scale, offset)) = first_norm(level) {
                        let norm0 = g.dispatch(
                            Some(PIPE_NORM),
                            NORM_ONLY,
                            &[x],
                            x.c,
                            x.h,
                            x.w,
                            false,
                            WorkSize::Groups(norm_groups(batch, x.h, x.w, x.c)),
                            STAGE_NORM,
                            |push| {
                                push.weights = [scale as i32, offset as i32, 0, 0];
                            },
                        );
                        let (x_out, _) = build_blocks(g, x, Some(norm0), &level.blocks, None);
                        x = x_out;
                    }
                }

                g.dispatch(
                    None,
                    OP_OUTPUT_CONV,
                    &[x, input],
                    3,
                    input.h,
                    input.w,
                    true,
                    WorkSize::Pixels,
                    STAGE_IO,
                    |push| {
                        push.weights = [p.out_w as i32, p.out_b as i32, 0, 0];
                    },
                )
            }),
        })
    })?;
    Ok(Box::new(session))
}
