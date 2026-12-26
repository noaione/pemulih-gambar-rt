//! Native Metal runtime for GateRV2 (FP32, Mixed, and FP16).
//!
//! Uses `shaders/gaterv2/ops.metal` for GateRV2-specific stages (reflection-padded
//! input/output conv, RMSNorm, local gate, pool project, MishInception, linear attention),
//! reuses `gaterv3_gemm_direct_*` / `gaterv3_conv_*` for convolutions, keeps FP32
//! attention/pool scratch in a dedicated private buffer, and uses `MetalTiler::run_fused`.

use std::time::Instant;

use half::f16;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelInfo, ModelPackage, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_metal::{
    Buffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLComputePipelineState, MetalContext, MetalError, ProtocolObject, Retained,
};

use super::network::{Architecture, Meta, Network, parse_architecture};
use super::parameter_offsets;
use crate::error::{InferError, Result, narrow};
use crate::kernel::KernelSession;
use crate::kernels::metal::winograd::{
    append_ohwi_winograd_f16, append_ohwi_winograd_f32, check_tensor_ops, parse_tensor_ops,
};
use crate::kernels::metal::{MetalPrecision, Push, ensure_buffer, ensure_private_buffer};
use crate::metal_tiler::{MetalModelBatch, MetalTiler, TiledIo};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

const NORM_ONLY: i32 = 0;
const NORM_POOL_RESIDUAL: i32 = 1;
const NORM_MISH_RESIDUAL: i32 = 2;
const NORM_MISH: i32 = 3;
const NORM_MISH_RESIDUAL_ONLY: i32 = 4;
const NORM_MISH_ONLY: i32 = 5;
const NORM_UNSHUFFLE: i32 = 6;

fn ceil_div(v: i32, d: i32) -> i32 {
    (v - 1) / d + 1
}

fn norm_groups(n: i32, h: i32, w: i32, channels: i32) -> usize {
    let quartets = channels / 4;
    let mut threads = 64;
    while threads > quartets || quartets % threads != 0 {
        threads >>= 1;
    }
    ceil_div(n * h * w, 64 / threads) as usize
}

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

struct LevelOffsets {
    dim: i32,
    blocks: Vec<MetaOffsets>,
    scale_w: usize,
    shor_w: usize,
    shor_b: usize,
}

struct PackedWeights {
    arch: Architecture,
    in_w: usize,
    in_b: usize,
    out_w: usize,
    out_b: usize,
    encoder: Vec<LevelOffsets>,
    latent: Vec<LatentOffsets>,
    decoder: Vec<LevelOffsets>,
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
    precision: MetalPrecision,
) -> Result<usize> {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    if precision == MetalPrecision::Fp32 {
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

fn push_conv_bias(
    out: &mut Vec<u8>,
    values: &[f32],
    precision: MetalPrecision,
) -> Result<usize> {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    if precision == MetalPrecision::Fp16 {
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

fn pack_wino_3x3(
    out: &mut Vec<u8>,
    ohwi: &[f32],
    cin: usize,
    cout: usize,
    precision: MetalPrecision,
) -> Result<usize> {
    if precision == MetalPrecision::Fp32 {
        let mut raw = Vec::with_capacity(ohwi.len() * 4);
        for &v in ohwi {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        append_ohwi_winograd_f32(&raw, 0, cin, cout, out).map(|v| v as usize)
    } else {
        let mut raw = Vec::with_capacity(ohwi.len() * 2);
        for &v in ohwi {
            let h = f16::from_f32(v);
            if v.is_finite() && h.is_infinite() {
                return Err(InferError::InvalidArgument(
                    "GateRV2 Winograd weights exceed the finite FP16 range".into(),
                ));
            }
            raw.extend_from_slice(&h.to_le_bytes());
        }
        append_ohwi_winograd_f16(&raw, 0, cin, cout, out)?
            .ok_or_else(|| {
                InferError::InvalidArgument(
                    "GateRV2 Winograd weights exceed the finite FP16 range".into(),
                )
            })
            .map(|v| v as usize)
    }
}

fn pack_weights(
    arch: Architecture,
    net: &Network,
    data: &[u8],
    package_offsets: &[usize],
    precision: MetalPrecision,
) -> Result<(Vec<u8>, PackedWeights)> {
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
        let scale_w = pack_wino_3x3(&mut out, &krsc, dim, dim / 2, precision)?;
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
        let scale_w = pack_wino_3x3(&mut out, &krsc, dim, 2 * dim, precision)?;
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

    Ok((
        out,
        PackedWeights {
            arch,
            in_w,
            in_b,
            out_w,
            out_b,
            encoder,
            latent,
            decoder,
        },
    ))
}

fn checked_shape(shape: Shape, arch: Architecture) -> Result<(i32, i32, i32)> {
    if shape.rank != 4 || shape.dimensions[1] != 3 {
        return Err(InferError::InvalidArgument(
            "GateRV2 input requires RGB NCHW".into(),
        ));
    }
    let (n, h, w) = (shape.dimensions[0], shape.dimensions[2], shape.dimensions[3]);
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
    Ok((n, h, w))
}

#[derive(Clone, Copy)]
enum OpMode {
    /// buffer(0)=arena, buffer(1)=weights, buffer(2)=io_in, buffer(3)=fp32_arena
    Standard,
    /// InputConv: buffer(2)=io_in (or tiled page_bytes), buffer(3)=io_out (or tiled args)
    RgbIn,
    /// OutputConv: buffer(2)=io_in (or tiled page_bytes), buffer(3)=io_out (or tiled args/planar)
    RgbOut,
}

struct DispatchOp {
    kernel: &'static str,
    mode: OpMode,
    push: Push,
    groups: [usize; 3],
    threads: [usize; 3],
}

struct CompiledGraph {
    n: i32,
    h: i32,
    w: i32,
    ops: Vec<DispatchOp>,
    arena_bytes: usize,
    fp32_bytes: usize,
}

fn first_norm(level: &LevelOffsets) -> Option<(usize, usize)> {
    level.blocks.first().map(|b| (b.norm_scale, b.norm_offset))
}

struct Builder {
    precision: MetalPrecision,
    use_tensor_ops: bool,
    n: i32,
    arena_elems: usize,
    fp32_elems: usize,
    align_elems: usize,
    ops: Vec<DispatchOp>,
}

impl Builder {
    fn alloc(&mut self, h: i32, w: i32, c: i32) -> Result<i32> {
        let off = self.arena_elems;
        let elems = (self.n as usize) * (h as usize) * (w as usize) * (c as usize);
        self.arena_elems += elems.div_ceil(self.align_elems) * self.align_elems;
        narrow(off, "GateRV2 Metal arena offset")
    }

    fn alloc_f32(&mut self, count: usize) -> Result<i32> {
        let off = self.fp32_elems;
        self.fp32_elems += count.div_ceil(4) * 4;
        narrow(off, "GateRV2 Metal FP32 arena offset")
    }

    #[allow(clippy::too_many_arguments)]
    fn push_conv(
        &mut self,
        x_off: i32,
        cin: i32,
        out_off: i32,
        cout: i32,
        h: i32,
        w: i32,
        ksize: i32,
        w_off: usize,
        b_off: Option<usize>,
    ) {
        let m = (self.n as usize) * (h as usize) * (w as usize);
        let is_f32 = self.precision == MetalPrecision::Fp32;
        let bm32 = if is_f32 || self.use_tensor_ops { 64 } else { 128 };
        let (kernel, groups, threads) = if ksize == 3 {
            let k = match (self.precision, self.use_tensor_ops) {
                (MetalPrecision::Fp32, _) => "moesr_winograd_k16_f32",
                (MetalPrecision::Mixed, true) if cin % 32 == 0 => "moesr_mpp_winograd_k32_mixed",
                (MetalPrecision::Mixed, true) => "moesr_mpp_winograd_k16_mixed",
                (MetalPrecision::Mixed, false) if cin % 32 == 0 => "moesr_winograd_k32_mixed",
                (MetalPrecision::Mixed, false) => "moesr_winograd_k16_mixed",
                (MetalPrecision::Fp16, true) if cin % 32 == 0 => "moesr_mpp_winograd_k32_f16",
                (MetalPrecision::Fp16, true) => "moesr_mpp_winograd_k16_f16",
                (MetalPrecision::Fp16, false) if cin % 32 == 0 => "moesr_winograd_k32_f16",
                (MetalPrecision::Fp16, false) => "moesr_winograd_k16_f16",
            };
            let tx = ((w + 1) / 2 + 3) / 4;
            let ty = ((h + 1) / 2 + 3) / 4;
            (
                k,
                [(self.n * tx * ty) as usize, (cout as usize).div_ceil(32), 1],
                [128, 1, 1],
            )
        } else if ksize == 1
            && self.use_tensor_ops
            && !is_f32
            && (cout as usize).is_multiple_of(128)
            && m.is_multiple_of(64)
            && (cin as usize).is_multiple_of(8)
        {
            let k = match self.precision {
                MetalPrecision::Mixed => "gaterv3_mpp_gemm_64x128_mixed",
                MetalPrecision::Fp16 => "gaterv3_mpp_gemm_64x128_f16",
                MetalPrecision::Fp32 => unreachable!(),
            };
            (k, [((cout as usize) / 128) * (m / 64), 1, 1], [128, 1, 1])
        } else if ksize == 1
            && (cout as usize).is_multiple_of(64)
            && m.is_multiple_of(64)
            && (cin as usize).is_multiple_of(8)
        {
            let k = match (self.precision, self.use_tensor_ops) {
                (MetalPrecision::Fp32, _) => "gaterv3_gemm_direct_f32_n64",
                (MetalPrecision::Mixed, true) => "gaterv3_mpp_gemm_64x64_mixed",
                (MetalPrecision::Mixed, false) => "gaterv3_gemm_direct_n64_mixed",
                (MetalPrecision::Fp16, true) => "gaterv3_mpp_gemm_64x64_f16",
                (MetalPrecision::Fp16, false) => "gaterv3_gemm_direct_n64_f16",
            };
            (k, [((cout as usize) / 64) * (m / 64), 1, 1], [128, 1, 1])
        } else if ksize == 1
            && (cout as usize).is_multiple_of(32)
            && m.is_multiple_of(bm32)
            && (cin as usize).is_multiple_of(8)
        {
            let (k, th) = match (self.precision, self.use_tensor_ops) {
                (MetalPrecision::Fp32, _) => ("gaterv3_gemm_direct_f32_n32", 64),
                (MetalPrecision::Mixed, true) => ("gaterv3_mpp_gemm_64x32_mixed", 128),
                (MetalPrecision::Mixed, false) => ("gaterv3_gemm_direct_n32_mixed", 128),
                (MetalPrecision::Fp16, true) => ("gaterv3_mpp_gemm_64x32_f16", 128),
                (MetalPrecision::Fp16, false) => ("gaterv3_gemm_direct_n32_f16", 128),
            };
            (k, [((cout as usize) / 32) * (m / bm32), 1, 1], [th, 1, 1])
        } else {
            let k = match self.precision {
                MetalPrecision::Fp32 => "gaterv3_conv_f32",
                MetalPrecision::Mixed => "gaterv3_conv_mixed",
                MetalPrecision::Fp16 => "gaterv3_conv_f16",
            };
            (
                k,
                [m.div_ceil(32) * (cout as usize).div_ceil(32), 1, 1],
                [8, 8, 1],
            )
        };
        self.ops.push(DispatchOp {
            kernel,
            mode: OpMode::Standard,
            push: Push {
                offsets: [x_off, -1, -1, -1],
                channels: [cin, 0, 0, 0],
                weights: [
                    w_off as i32,
                    b_off.map_or(-1, |b| b as i32),
                    0,
                    0,
                ],
                output_offset: out_off,
                output_channels: cout,
                h,
                w,
                batch: self.n,
                kernel_size: ksize,
                mixed: self.precision.mixed_flag(),
                ..Push::default()
            },
            groups,
            threads,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn build_blocks(
        &mut self,
        mut x: i32,
        mut norm: Option<i32>,
        h: i32,
        w: i32,
        blocks: &[MetaOffsets],
        after_norm: Option<(usize, usize)>,
        scratch_exp: i32,
        scratch_a: i32,
        scratch_b: i32,
        scratch_norm: i32,
        scratch_fc1: i32,
        scratch_gate: i32,
        scratch_partial: i32,
        scratch_mul: i32,
        final_out: Option<i32>,
    ) -> (i32, Option<i32>) {
        let is_f32 = self.precision == MetalPrecision::Fp32;
        let norm_k = if is_f32 {
            "gaterv2_norm_f32"
        } else {
            "gaterv2_norm_f16"
        };
        let local_k = if is_f32 {
            "gaterv2_local_gate_f32"
        } else {
            "gaterv2_local_gate_f16"
        };
        let incept_k = if is_f32 {
            "gaterv2_inception_f32"
        } else {
            "gaterv2_inception_f16"
        };
        let mixed = self.precision.mixed_flag();
        let pick = |cur: i32, ban: i32| -> i32 {
            if scratch_a != cur && scratch_a != ban {
                scratch_a
            } else {
                scratch_b
            }
        };

        for (idx, m) in blocks.iter().enumerate() {
            let is_last = idx + 1 == blocks.len();
            let next_norm = if !is_last {
                Some((blocks[idx + 1].norm_scale, blocks[idx + 1].norm_offset))
            } else {
                after_norm
            };
            let norm_in = norm.expect("block enters normalized");
            let c = m.dim;
            let hidden = 3 * c / 2;
            let band = c / 8;

            self.push_conv(
                norm_in,
                c,
                scratch_exp,
                2 * c,
                h,
                w,
                1,
                m.expand_w,
                Some(m.expand_b),
            );

            let scratch_gated = pick(x, -1);
            let pairs = c / 2;
            let columns = 128 / pairs;
            let tiles_x = ceil_div(w, columns);
            let tiles_y = ceil_div(h, 4);
            let tiles = tiles_x * tiles_y;
            self.ops.push(DispatchOp {
                kernel: local_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [scratch_exp, -1, -1, scratch_partial],
                    channels: [2 * c, 0, 0, 0],
                    weights: [m.local_w as i32, m.local_b as i32, 0, 0],
                    output_offset: scratch_gated,
                    output_channels: c,
                    h,
                    w,
                    batch: self.n,
                    mixed,
                    ..Push::default()
                },
                groups: [(self.n * tiles) as usize, 1, 1],
                threads: [128, 1, 1],
            });
            self.ops.push(DispatchOp {
                kernel: "gaterv2_pool_project",
                mode: OpMode::Standard,
                push: Push {
                    offsets: [scratch_partial, -1, -1, -1],
                    channels: [c, 0, 0, 0],
                    weights: [m.sca_w as i32, m.sca_b as i32, m.gamma0 as i32, 0],
                    output_offset: scratch_mul,
                    output_channels: c,
                    h: 1,
                    w: 1,
                    batch: self.n,
                    input_h: h,
                    input_w: w,
                    scratch: tiles,
                    ..Push::default()
                },
                groups: [(self.n * ceil_div(c, 4)) as usize, 1, 1],
                threads: [256, 1, 1],
            });

            let scratch_mid = pick(scratch_gated, x);
            let ng = norm_groups(self.n, h, w, c);
            self.ops.push(DispatchOp {
                kernel: norm_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [scratch_gated, scratch_mul, x, scratch_mid],
                    channels: [c, c, c, 0],
                    weights: [m.glob_scale as i32, m.glob_offset as i32, 0, 0],
                    output_offset: scratch_norm,
                    output_channels: c,
                    h,
                    w,
                    batch: self.n,
                    kind: NORM_POOL_RESIDUAL,
                    mixed,
                    ..Push::default()
                },
                groups: [ng, 1, 1],
                threads: [64, 1, 1],
            });
            x = scratch_mid;

            self.push_conv(
                scratch_norm,
                c,
                scratch_fc1,
                2 * hidden,
                h,
                w,
                1,
                m.fc1_w,
                Some(m.fc1_b),
            );
            let incept_g = if band % 4 == 0 {
                let id_q = (hidden - 3 * band) / 4;
                let id_g = ceil_div(self.n * h * w * id_q, 256);
                let band_g = 3 * (band / 4) * self.n * ceil_div(h, 16) * ceil_div(w, 16);
                (id_g + band_g) as usize
            } else {
                ceil_div(self.n * h * w * hidden, 256) as usize
            };
            self.ops.push(DispatchOp {
                kernel: incept_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [scratch_fc1, -1, -1, -1],
                    channels: [2 * hidden, 0, 0, 0],
                    weights: [m.inception_w as i32, m.inception_b as i32, 0, 0],
                    output_offset: scratch_gate,
                    output_channels: hidden,
                    h,
                    w,
                    batch: self.n,
                    mixed,
                    ..Push::default()
                },
                groups: [incept_g, 1, 1],
                threads: [256, 1, 1],
            });
            self.push_conv(
                scratch_gate,
                hidden,
                scratch_exp,
                c,
                h,
                w,
                1,
                m.fc2_w,
                Some(m.fc2_b),
            );

            let out_x = if is_last {
                final_out.unwrap_or_else(|| pick(x, -1))
            } else {
                pick(x, -1)
            };
            if let Some((scale, offset)) = next_norm {
                self.ops.push(DispatchOp {
                    kernel: norm_k,
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [scratch_exp, x, -1, out_x],
                        channels: [c, c, 0, 0],
                        weights: [scale as i32, offset as i32, m.gamma1 as i32, 0],
                        output_offset: scratch_norm,
                        output_channels: c,
                        h,
                        w,
                        batch: self.n,
                        kind: NORM_MISH_RESIDUAL,
                        mixed,
                        ..Push::default()
                    },
                    groups: [ng, 1, 1],
                    threads: [64, 1, 1],
                });
                x = out_x;
                norm = Some(scratch_norm);
            } else {
                let total_q = (self.n * h * w * (c / 4)) as usize;
                self.ops.push(DispatchOp {
                    kernel: norm_k,
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [scratch_exp, x, -1, -1],
                        channels: [c, c, 0, 0],
                        weights: [0, 0, m.gamma1 as i32, 0],
                        output_offset: out_x,
                        output_channels: c,
                        h,
                        w,
                        batch: self.n,
                        kind: NORM_MISH_RESIDUAL_ONLY,
                        mixed,
                        ..Push::default()
                    },
                    groups: [total_q.div_ceil(64), 1, 1],
                    threads: [64, 1, 1],
                });
                x = out_x;
                norm = None;
            }
        }
        (x, norm)
    }
}

fn build_graph(
    p: &PackedWeights,
    precision: MetalPrecision,
    use_tensor_ops: bool,
    n: i32,
    h0: i32,
    w0: i32,
) -> Result<CompiledGraph> {
    let elem_bytes = precision.element_bytes();
    let align_elems = (16 / elem_bytes).max(1);
    let align = p.arch.alignment;
    let ph = (h0 + align - 1) / align * align;
    let pw = (w0 + align - 1) / align * align;
    let base = p.arch.base;
    let levels = p.arch.levels;
    let is_f32 = precision == MetalPrecision::Fp32;
    let mixed = precision.mixed_flag();

    let mut b = Builder {
        precision,
        use_tensor_ops,
        n,
        arena_elems: 0,
        fp32_elems: 0,
        align_elems,
        ops: Vec::new(),
    };

    let (in_k, out_k, shuf_k, norm_k, qkv_k, ag_k) = if is_f32 {
        (
            "gaterv2_input_conv_f32",
            "gaterv2_output_conv_f32",
            "gaterv2_shuffle_concat_f32",
            "gaterv2_norm_f32",
            "gaterv2_conv_slice_f32_out_f32",
            "gaterv2_attn_gate_f32",
        )
    } else {
        (
            "gaterv2_input_conv_f16",
            "gaterv2_output_conv_f16",
            "gaterv2_shuffle_concat_f16",
            "gaterv2_norm_f16",
            "gaterv2_conv_slice_f32_out_f16",
            "gaterv2_attn_gate_f16",
        )
    };

    let mut skips = Vec::with_capacity(levels);
    let mut lh = ph;
    let mut lw = pw;
    let mut max_partial = 0usize;
    let mut max_mul = 0usize;
    for level in &p.encoder {
        skips.push(b.alloc(lh, lw, level.dim)?);
        let pairs = level.dim / 2;
        let columns = 128 / pairs;
        let tiles = ceil_div(lw, columns) * ceil_div(lh, 4);
        max_partial = max_partial.max((n as usize) * (tiles as usize) * (level.dim as usize));
        max_mul = max_mul.max((n as usize) * (level.dim as usize));
        lh /= 2;
        lw /= 2;
    }

    let lat_c = p.arch.latent_dim();
    let lat_k = p.arch.keys();
    let lat_h = lh;
    let lat_w = lw;
    let lat_tokens = lat_h * lat_w;
    let lat_chunks = ceil_div(lat_tokens, 64);
    let lat_slices = ceil_div(lat_c, 32);
    let slot_size = (lat_k + lat_c + lat_k * lat_c) as usize;

    let max_state = b.alloc(ph, pw, base)?;
    let max_norm = b.alloc(ph, pw, base)?;
    let scratch_a = b.alloc(ph, pw, base)?;
    let scratch_b = b.alloc(ph, pw, base)?;
    let scratch_exp = b.alloc(ph, pw, 3 * base)?;
    let scratch_fc1 = b.alloc(ph, pw, 3 * base)?;
    let scratch_gate = b.alloc(ph, pw, 3 * base / 2)?;
    let scratch_down = b.alloc(ph, pw, base)?;

    let scratch_partial = b.alloc_f32(max_partial.max(16))?;
    let scratch_mul = b.alloc_f32(max_mul.max(16))?;
    let qkv_buf =
        b.alloc_f32((n as usize) * (lat_tokens as usize) * ((2 * lat_k + lat_c) as usize))?;
    let parts_buf = b.alloc_f32((n as usize) * (lat_chunks as usize) * slot_size)?;
    let state_buf = if lat_chunks == 1 {
        parts_buf
    } else {
        b.alloc_f32((n as usize) * slot_size)?
    };

    let mut x = if p.encoder[0].blocks.is_empty() {
        skips[0]
    } else {
        max_state
    };
    let mut norm = if let Some((sc, off)) = first_norm(&p.encoder[0]) {
        b.ops.push(DispatchOp {
            kernel: in_k,
            mode: OpMode::RgbIn,
            push: Push {
                offsets: [0, -1, -1, max_norm],
                channels: [3, 0, 0, 0],
                weights: [p.in_w as i32, p.in_b as i32, sc as i32, off as i32],
                output_offset: x,
                output_channels: base,
                h: ph,
                w: pw,
                batch: n,
                input_h: h0,
                input_w: w0,
                mixed,
                ..Push::default()
            },
            groups: [((n * ph * pw) as usize).div_ceil(64), 1, 1],
            threads: [64, 1, 1],
        });
        Some(max_norm)
    } else {
        b.ops.push(DispatchOp {
            kernel: in_k,
            mode: OpMode::RgbIn,
            push: Push {
                offsets: [0, -1, -1, -1],
                channels: [3, 0, 0, 0],
                weights: [p.in_w as i32, p.in_b as i32, 0, 0],
                output_offset: x,
                output_channels: base,
                h: ph,
                w: pw,
                batch: n,
                input_h: h0,
                input_w: w0,
                mixed,
                ..Push::default()
            },
            groups: [((n * ph * pw) as usize).div_ceil(64), 1, 1],
            threads: [64, 1, 1],
        });
        None
    };

    let mut cur_h = ph;
    let mut cur_w = pw;
    for (li, level) in p.encoder.iter().enumerate() {
        if !level.blocks.is_empty() && norm.is_none() {
            let (sc, off) = first_norm(level).unwrap();
            b.ops.push(DispatchOp {
                kernel: norm_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [x, -1, -1, -1],
                    channels: [level.dim, 0, 0, 0],
                    weights: [sc as i32, off as i32, 0, 0],
                    output_offset: max_norm,
                    output_channels: level.dim,
                    h: cur_h,
                    w: cur_w,
                    batch: n,
                    kind: NORM_ONLY,
                    mixed,
                    ..Push::default()
                },
                groups: [norm_groups(n, cur_h, cur_w, level.dim), 1, 1],
                threads: [64, 1, 1],
            });
            norm = Some(max_norm);
        }
        let (x_out, _) = b.build_blocks(
            x,
            norm,
            cur_h,
            cur_w,
            &level.blocks,
            None,
            scratch_exp,
            scratch_a,
            scratch_b,
            max_norm,
            scratch_fc1,
            scratch_gate,
            scratch_partial,
            scratch_mul,
            Some(skips[li]),
        );
        // x_out == skips[li] always (either via final_out or empty-blocks direct target).
        debug_assert_eq!(x_out, skips[li]);
        let down_h = cur_h / 2;
        let down_w = cur_w / 2;
        b.push_conv(
            x_out,
            level.dim,
            scratch_down,
            level.dim / 2,
            cur_h,
            cur_w,
            3,
            level.scale_w,
            None,
        );
        let next_norm = if li + 1 == levels {
            Some((p.latent[0].scale, p.latent[0].offset))
        } else {
            first_norm(&p.encoder[li + 1])
        };
        let next_x = if li + 1 < levels && p.encoder[li + 1].blocks.is_empty() {
            skips[li + 1]
        } else {
            max_state
        };
        let (sc, off) = next_norm.unwrap_or((0, 0));
        b.ops.push(DispatchOp {
            kernel: norm_k,
            mode: OpMode::Standard,
            push: Push {
                offsets: [scratch_down, -1, -1, next_x],
                channels: [level.dim / 2, 0, 0, 0],
                weights: [sc as i32, off as i32, 0, 0],
                output_offset: max_norm,
                output_channels: 2 * level.dim,
                h: down_h,
                w: down_w,
                batch: n,
                kind: NORM_UNSHUFFLE,
                mixed,
                ..Push::default()
            },
            groups: [norm_groups(n, down_h, down_w, 2 * level.dim), 1, 1],
            threads: [64, 1, 1],
        });
        x = next_x;
        norm = next_norm.map(|_| max_norm);
        cur_h = down_h;
        cur_w = down_w;
    }

    // Latent attention blocks (h = lat_h, w = lat_w, c = lat_c).
    let eps_bits = p.arch.eps.to_bits() as i32;
    for (bi, lb) in p.latent.iter().enumerate() {
        let norm_in = norm.expect("latent enters normalized");
        b.push_conv(
            norm_in,
            lat_c,
            scratch_exp,
            3 * lat_c,
            lat_h,
            lat_w,
            1,
            lb.fc1_w,
            Some(lb.fc1_b),
        );
        let qkv_m = (n * lat_tokens) as usize;
        let qkv_cout = (2 * lat_k + lat_c) as usize;
        let (qk_k, qk_g, qk_t) = if !is_f32
            && qkv_m.is_multiple_of(64)
            && qkv_cout.is_multiple_of(64)
            && (lat_c as usize).is_multiple_of(8)
        {
            (
                "gaterv2_gemm_slice_f32_out_f16",
                [(qkv_cout / 64) * (qkv_m / 64), 1, 1],
                [128, 1, 1],
            )
        } else {
            (
                qkv_k,
                [qkv_m.div_ceil(32) * qkv_cout.div_ceil(32), 1, 1],
                [8, 8, 1],
            )
        };
        b.ops.push(DispatchOp {
            kernel: qk_k,
            mode: OpMode::Standard,
            push: Push {
                offsets: [scratch_exp, -1, -1, -1],
                channels: [3 * lat_c, 0, 0, 0],
                weights: [lb.qkv_w as i32, lb.qkv_b as i32, 0, 0],
                output_offset: qkv_buf,
                output_channels: 2 * lat_k + lat_c,
                h: lat_h,
                w: lat_w,
                batch: n,
                kernel_size: 1,
                channel_offset: 2 * lat_c,
                mixed,
                ..Push::default()
            },
            groups: qk_g,
            threads: qk_t,
        });
        b.ops.push(DispatchOp {
            kernel: "gaterv2_attn_prepare",
            mode: OpMode::Standard,
            push: Push {
                offsets: [qkv_buf, -1, -1, -1],
                channels: [lat_k, 0, 0, 0],
                output_offset: parts_buf,
                output_channels: lat_c,
                h: lat_h,
                w: lat_w,
                batch: n,
                scratch: eps_bits,
                ..Push::default()
            },
            groups: [(lat_chunks * n * lat_slices) as usize, 1, 1],
            threads: [256, 1, 1],
        });
        if lat_chunks > 1 {
            b.ops.push(DispatchOp {
                kernel: "gaterv2_attn_reduce",
                mode: OpMode::Standard,
                push: Push {
                    offsets: [parts_buf, -1, -1, -1],
                    channels: [lat_k, 0, 0, 0],
                    output_offset: state_buf,
                    output_channels: lat_c,
                    h: lat_h,
                    w: lat_w,
                    batch: n,
                    scratch: eps_bits,
                    ..Push::default()
                },
                groups: [n as usize, 1, 1],
                threads: [256, 1, 1],
            });
        }
        let gate_h = 3 * lat_c / 2;
        b.ops.push(DispatchOp {
            kernel: ag_k,
            mode: OpMode::Standard,
            push: Push {
                offsets: [scratch_exp, qkv_buf, state_buf, -1],
                channels: [lat_k, 0, 0, 0],
                output_offset: scratch_gate,
                output_channels: lat_c,
                h: lat_h,
                w: lat_w,
                batch: n,
                mixed,
                ..Push::default()
            },
            groups: [
                ((n * lat_tokens * (gate_h / 4)) as usize).div_ceil(64),
                1,
                1,
            ],
            threads: [64, 1, 1],
        });
        b.push_conv(
            scratch_gate,
            gate_h,
            scratch_a,
            lat_c,
            lat_h,
            lat_w,
            1,
            lb.fc2_w,
            Some(lb.fc2_b),
        );
        if bi + 1 < p.latent.len() {
            let next = &p.latent[bi + 1];
            b.ops.push(DispatchOp {
                kernel: norm_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [scratch_a, -1, -1, max_state],
                    channels: [lat_c, 0, 0, 0],
                    weights: [next.scale as i32, next.offset as i32, 0, 0],
                    output_offset: max_norm,
                    output_channels: lat_c,
                    h: lat_h,
                    w: lat_w,
                    batch: n,
                    kind: NORM_MISH,
                    mixed,
                    ..Push::default()
                },
                groups: [norm_groups(n, lat_h, lat_w, lat_c), 1, 1],
                threads: [64, 1, 1],
            });
            x = max_state;
            norm = Some(max_norm);
        } else {
            let total_q = (n * lat_tokens * (lat_c / 4)) as usize;
            b.ops.push(DispatchOp {
                kernel: norm_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [scratch_a, -1, -1, -1],
                    channels: [lat_c, 0, 0, 0],
                    output_offset: max_state,
                    output_channels: lat_c,
                    h: lat_h,
                    w: lat_w,
                    batch: n,
                    kind: NORM_MISH_ONLY,
                    mixed,
                    ..Push::default()
                },
                groups: [total_q.div_ceil(64), 1, 1],
                threads: [64, 1, 1],
            });
            x = max_state;
            norm = None;
        }
    }

    // Decoder levels (note: skips are consumed in reverse order).
    for (level, skip) in p.decoder.iter().zip(skips.into_iter().rev()) {
        let dim = 2 * level.dim;
        b.push_conv(
            x,
            dim,
            scratch_exp,
            2 * dim,
            cur_h,
            cur_w,
            3,
            level.scale_w,
            None,
        );
        cur_h *= 2;
        cur_w *= 2;
        let total_q = (n * cur_h * cur_w * (dim / 4)) as usize;
        b.ops.push(DispatchOp {
            kernel: shuf_k,
            mode: OpMode::Standard,
            push: Push {
                offsets: [scratch_exp, skip, -1, -1],
                channels: [2 * dim, level.dim, 0, 0],
                output_offset: scratch_fc1,
                output_channels: dim,
                h: cur_h,
                w: cur_w,
                batch: n,
                mixed,
                ..Push::default()
            },
            groups: [total_q.div_ceil(64), 1, 1],
            threads: [64, 1, 1],
        });
        b.push_conv(
            scratch_fc1,
            dim,
            max_state,
            level.dim,
            cur_h,
            cur_w,
            1,
            level.shor_w,
            Some(level.shor_b),
        );
        x = max_state;
        if let Some((sc, off)) = first_norm(level) {
            b.ops.push(DispatchOp {
                kernel: norm_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [x, -1, -1, -1],
                    channels: [level.dim, 0, 0, 0],
                    weights: [sc as i32, off as i32, 0, 0],
                    output_offset: max_norm,
                    output_channels: level.dim,
                    h: cur_h,
                    w: cur_w,
                    batch: n,
                    kind: NORM_ONLY,
                    mixed,
                    ..Push::default()
                },
                groups: [norm_groups(n, cur_h, cur_w, level.dim), 1, 1],
                threads: [64, 1, 1],
            });
            let (x_out, _) = b.build_blocks(
                x,
                Some(max_norm),
                cur_h,
                cur_w,
                &level.blocks,
                None,
                scratch_exp,
                scratch_a,
                scratch_b,
                max_norm,
                scratch_fc1,
                scratch_gate,
                scratch_partial,
                scratch_mul,
                Some(max_state),
            );
            x = x_out;
        }
    }

    b.ops.push(DispatchOp {
        kernel: out_k,
        mode: OpMode::RgbOut,
        push: Push {
            offsets: [x, 0, -1, -1],
            channels: [base, 0, 0, 0],
            weights: [p.out_w as i32, p.out_b as i32, 0, 0],
            output_offset: 0,
            output_channels: 3,
            h: h0,
            w: w0,
            batch: n,
            input_h: ph,
            input_w: pw,
            mixed,
            ..Push::default()
        },
        groups: [((n * h0 * w0) as usize).div_ceil(64), 1, 1],
        threads: [64, 1, 1],
    });

    Ok(CompiledGraph {
        n,
        h: h0,
        w: w0,
        ops: b.ops,
        arena_bytes: b.arena_elems * elem_bytes,
        fp32_bytes: b.fp32_elems * 4,
    })
}

struct GraphBuffers<'a> {
    arena: &'a Buffer,
    weights: &'a Buffer,
    fp32_arena: &'a Buffer,
    input: &'a Buffer,
    output: &'a Buffer,
    input_offset: usize,
    output_offset: usize,
    tiled: Option<TiledIo<'a>>,
    in_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
    out_copy_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
    out_planar_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
}

fn encode_graph(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipelines: &[Retained<ProtocolObject<dyn MTLComputePipelineState>>],
    bufs: GraphBuffers<'_>,
    graph: &CompiledGraph,
) {
    for (op, pipeline) in graph.ops.iter().zip(pipelines) {
        let mut push = op.push;
        match op.mode {
            OpMode::Standard => unsafe {
                MetalContext::dispatch_with_bytes(
                    encoder,
                    pipeline,
                    &[
                        bufs.arena.raw(),
                        bufs.weights.raw(),
                        bufs.input.raw(),
                        bufs.fp32_arena.raw(),
                    ],
                    &push,
                    op.groups,
                    op.threads,
                );
            },
            OpMode::RgbIn => {
                if let (Some(tiled), Some(in_pipe)) = (bufs.tiled, bufs.in_tiled) {
                    push.more[0] = tiled.extract_record;
                    unsafe {
                        MetalContext::dispatch_with_bytes(
                            encoder,
                            in_pipe,
                            &[
                                bufs.arena.raw(),
                                bufs.weights.raw(),
                                tiled.arena.raw(),
                                tiled.args.raw(),
                            ],
                            &push,
                            op.groups,
                            op.threads,
                        );
                    }
                    continue;
                }
                push.offsets[0] = (bufs.input_offset / 4) as i32;
                unsafe {
                    MetalContext::dispatch_with_bytes(
                        encoder,
                        pipeline,
                        &[
                            bufs.arena.raw(),
                            bufs.weights.raw(),
                            bufs.input.raw(),
                            bufs.output.raw(),
                        ],
                        &push,
                        op.groups,
                        op.threads,
                    );
                }
            }
            OpMode::RgbOut => {
                if let Some(tiled) = bufs.tiled {
                    push.more[0] = tiled.extract_record;
                    if tiled.skip_copy
                        && let Some(copy_pipe) = bufs.out_copy_tiled
                    {
                        unsafe {
                            MetalContext::dispatch_with_bytes(
                                encoder,
                                copy_pipe,
                                &[
                                    bufs.arena.raw(),
                                    bufs.weights.raw(),
                                    tiled.arena.raw(),
                                    tiled.args.raw(),
                                ],
                                &push,
                                op.groups,
                                op.threads,
                            );
                        }
                        continue;
                    }
                    if let Some(planar_pipe) = bufs.out_planar_tiled {
                        push.output_offset = (bufs.output_offset / 4) as i32;
                        unsafe {
                            encoder.setBuffer_offset_atIndex(Some(tiled.args.raw()), 0, 5);
                            MetalContext::dispatch_with_bytes(
                                encoder,
                                planar_pipe,
                                &[
                                    bufs.arena.raw(),
                                    bufs.weights.raw(),
                                    tiled.arena.raw(),
                                    bufs.output.raw(),
                                ],
                                &push,
                                op.groups,
                                op.threads,
                            );
                        }
                        continue;
                    }
                }
                push.offsets[1] = (bufs.input_offset / 4) as i32;
                push.output_offset = (bufs.output_offset / 4) as i32;
                unsafe {
                    MetalContext::dispatch_with_bytes(
                        encoder,
                        pipeline,
                        &[
                            bufs.arena.raw(),
                            bufs.weights.raw(),
                            bufs.input.raw(),
                            bufs.output.raw(),
                        ],
                        &push,
                        op.groups,
                        op.threads,
                    );
                }
            }
        }
    }
}

fn rgb_io(shape: Shape, bytes: u64) -> IoDesc {
    let t = |name| TensorDesc {
        name,
        shape,
        dtype: Dtype::Float32,
        bytes,
    };
    IoDesc {
        input: t("input"),
        output: t("output"),
    }
}

pub(in crate::kernels) struct MetalGaterv2Session {
    context: MetalContext,
    arch: Architecture,
    weights: PackedWeights,
    weights_buf: Buffer,
    precision: MetalPrecision,
    use_tensor_ops: bool,
    active: Option<CompiledGraph>,
    active_pipelines: Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    arena: Option<Buffer>,
    fp32_arena: Option<Buffer>,
    io_in: Option<Buffer>,
    io_out: Option<Buffer>,
    tiler: MetalTiler,
    setup_ms: [f64; 4],
}

impl MetalGaterv2Session {
    fn prepare_internal(&mut self, n: i32, h: i32, w: i32) -> Result<()> {
        if self
            .active
            .as_ref()
            .is_some_and(|g| g.n == n && g.h == h && g.w == w)
        {
            return Ok(());
        }
        let start = Instant::now();
        let graph = build_graph(&self.weights, self.precision, self.use_tensor_ops, n, h, w)?;
        let mut pipelines = Vec::with_capacity(graph.ops.len());
        for op in &graph.ops {
            pipelines.push(Retained::from(self.context.pipeline(op.kernel)?));
        }
        ensure_private_buffer(&self.context, &mut self.arena, graph.arena_bytes)?;
        ensure_private_buffer(&self.context, &mut self.fp32_arena, graph.fp32_bytes.max(16))?;
        let bytes = (n as usize) * 3 * (h as usize) * (w as usize) * 4;
        ensure_buffer(&self.context, &mut self.io_in, bytes)?;
        ensure_buffer(&self.context, &mut self.io_out, bytes)?;
        self.active = Some(graph);
        self.active_pipelines = pipelines;
        self.setup_ms[0] = start.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
}

impl KernelSession for MetalGaterv2Session {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "gaterv2",
            scale: 1,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: self.arch.alignment,
            minimum: self.arch.alignment / 2 + 1,
            internal_border: 0,
            fixed_spatial_through: 0,
        }
    }

    fn tensors(&self) -> IoDesc {
        rgb_io(Shape::nchw(0, 3, 0, 0), 0)
    }

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        let (n, h, w) = checked_shape(shape, self.arch)?;
        let bytes = (n as u64) * 3 * (h as u64) * (w as u64) * 4;
        Ok(rgb_io(shape, bytes))
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let (n, h, w) = checked_shape(shape, self.arch)?;
        let graph = build_graph(&self.weights, self.precision, self.use_tensor_ops, n, h, w)?;
        let bytes = (n as u64) * 3 * (h as u64) * (w as u64) * 4;
        let vram = self.context.vram_info();
        Ok(MemoryInfo {
            buffer_bytes: [
                self.weights_buf.len() as u64,
                (graph.arena_bytes + graph.fp32_bytes) as u64,
                0,
                bytes * 2,
            ],
            device_free: vram.free_bytes,
            device_total: vram.total_bytes,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        let (n, h, w) = checked_shape(shape, self.arch)?;
        self.prepare_internal(n, h, w)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let (n, h, w) = checked_shape(shape, self.arch)?;
        self.prepare_internal(n, h, w)?;
        let bytes = (n as usize) * 3 * (h as usize) * (w as usize) * 4;
        self.io_in.as_mut().expect("prepared").contents_mut()[..bytes]
            .copy_from_slice(&input[..bytes]);
        let arena = self.arena.as_ref().expect("prepared");
        let fp32_arena = self.fp32_arena.as_ref().expect("prepared");
        let io_in = self.io_in.as_ref().expect("prepared");
        let io_out = self.io_out.as_ref().expect("prepared");
        let graph = self.active.as_ref().expect("prepared");
        let pipelines = &self.active_pipelines;
        let weights_buf = &self.weights_buf;

        self.context.submit_and_wait(|cmd| {
            let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
                MetalError::Runtime("Failed to create Metal compute encoder for GateRV2".into())
            })?;
            encode_graph(
                &encoder,
                pipelines,
                GraphBuffers {
                    arena,
                    weights: weights_buf,
                    fp32_arena,
                    input: io_in,
                    output: io_out,
                    input_offset: 0,
                    output_offset: 0,
                    tiled: None,
                    in_tiled: None,
                    out_copy_tiled: None,
                    out_planar_tiled: None,
                },
                graph,
            );
            encoder.endEncoding();
            Ok(())
        })?;
        output[..bytes].copy_from_slice(&io_out.contents()[..bytes]);
        Ok(())
    }

    fn run_tiled_native(
        &mut self,
        page: PageBuffers<'_>,
        options: TilingOptions,
        variable: bool,
    ) -> Result<()> {
        let plan = plan_page(
            self,
            page.height,
            page.width,
            page.input.len(),
            page.output.len(),
            options,
            variable,
        )?;
        let mut graphs = Vec::with_capacity(plan.plan.groups.len());
        let mut graph_pipelines = Vec::with_capacity(plan.plan.groups.len());
        let mut model_batches = Vec::with_capacity(plan.plan.groups.len());
        let mut io_buffers = Vec::with_capacity(plan.plan.groups.len());
        let mut max_arena = 0usize;
        let mut max_fp32 = 16usize;

        for group in &plan.plan.groups {
            if model_batches
                .iter()
                .any(|m: &MetalModelBatch| m.shape == group.shape)
            {
                continue;
            }
            let (n, h, w) = checked_shape(group.shape, self.arch)?;
            let graph = build_graph(&self.weights, self.precision, self.use_tensor_ops, n, h, w)?;
            let mut pipes = Vec::with_capacity(graph.ops.len());
            for op in &graph.ops {
                pipes.push(Retained::from(self.context.pipeline(op.kernel)?));
            }
            let bytes = (n as usize) * 3 * (h as usize) * (w as usize) * 4;
            let output_offset = bytes.div_ceil(256) * 256;
            let io_buf = if options.overlap == 0 && !plan.raw && plan.grid.context == 0 {
                self.context.new_private_buffer(16)?
            } else {
                self.context.new_private_buffer(output_offset + bytes)?
            };
            max_arena = max_arena.max(graph.arena_bytes);
            max_fp32 = max_fp32.max(graph.fp32_bytes);
            model_batches.push(MetalModelBatch {
                shape: group.shape,
                input_offset: 0,
                output_offset: output_offset as u64,
                tile_h: h,
                tile_w: w,
            });
            io_buffers.push(io_buf);
            graphs.push(graph);
            graph_pipelines.push(pipes);
        }

        ensure_private_buffer(&self.context, &mut self.arena, max_arena)?;
        ensure_private_buffer(&self.context, &mut self.fp32_arena, max_fp32)?;
        let arena = self.arena.as_ref().expect("allocated above");
        let fp32_arena = self.fp32_arena.as_ref().expect("allocated above");
        let weights_buf = &self.weights_buf;
        let io_refs: Vec<&Buffer> = io_buffers.iter().collect();

        let (in_name, copy_name, planar_name) = if self.precision == MetalPrecision::Fp32 {
            (
                "gaterv2_input_conv_tiled_f32",
                "gaterv2_output_conv_copy_tiled_f32",
                "gaterv2_output_conv_planar_tiled_f32",
            )
        } else {
            (
                "gaterv2_input_conv_tiled_f16",
                "gaterv2_output_conv_copy_tiled_f16",
                "gaterv2_output_conv_planar_tiled_f16",
            )
        };
        let in_tiled = Retained::from(self.context.pipeline(in_name)?);
        let out_copy_tiled = Retained::from(self.context.pipeline(copy_name)?);
        let out_planar_tiled = Retained::from(self.context.pipeline(planar_name)?);
        let profile = std::env::var_os("PGRT_METAL_PROFILE").is_some_and(|v| v == "1");
        let mut profiled = false;

        self.tiler.run_fused(
            &mut self.context,
            &plan,
            &model_batches,
            &io_refs,
            page.input,
            page.output,
            |ctx, _cmd, encoder, model_idx, tiled| {
                let batch = &model_batches[model_idx];
                if profile && !profiled && model_idx == 0 {
                    profiled = true;
                    let mut by_key: std::collections::BTreeMap<String, (usize, f64)> =
                        std::collections::BTreeMap::new();
                    let mut total_ms = 0.0;
                    for (op, pipeline) in
                        graphs[model_idx].ops.iter().zip(&graph_pipelines[model_idx])
                    {
                        let mut push = op.push;
                        let ms = ctx.submit_and_time(|pcmd| {
                            let enc = pcmd.computeCommandEncoder().ok_or_else(|| {
                                MetalError::Runtime("Failed to create compute encoder".into())
                            })?;
                            match op.mode {
                                OpMode::Standard => unsafe {
                                    MetalContext::dispatch_with_bytes(
                                        &enc,
                                        pipeline,
                                        &[
                                            arena.raw(),
                                            weights_buf.raw(),
                                            io_buffers[model_idx].raw(),
                                            fp32_arena.raw(),
                                        ],
                                        &push,
                                        op.groups,
                                        op.threads,
                                    );
                                },
                                OpMode::RgbIn => {
                                    push.more[0] = tiled.extract_record;
                                    unsafe {
                                        MetalContext::dispatch_with_bytes(
                                            &enc,
                                            &in_tiled,
                                            &[
                                                arena.raw(),
                                                weights_buf.raw(),
                                                tiled.arena.raw(),
                                                tiled.args.raw(),
                                            ],
                                            &push,
                                            op.groups,
                                            op.threads,
                                        );
                                    }
                                }
                                OpMode::RgbOut => {
                                    push.more[0] = tiled.extract_record;
                                    if tiled.skip_copy {
                                        unsafe {
                                            MetalContext::dispatch_with_bytes(
                                                &enc,
                                                &out_copy_tiled,
                                                &[
                                                    arena.raw(),
                                                    weights_buf.raw(),
                                                    tiled.arena.raw(),
                                                    tiled.args.raw(),
                                                ],
                                                &push,
                                                op.groups,
                                                op.threads,
                                            );
                                        }
                                    } else {
                                        push.output_offset = (batch.output_offset / 4) as i32;
                                        unsafe {
                                            enc.setBuffer_offset_atIndex(
                                                Some(tiled.args.raw()),
                                                0,
                                                5,
                                            );
                                            MetalContext::dispatch_with_bytes(
                                                &enc,
                                                &out_planar_tiled,
                                                &[
                                                    arena.raw(),
                                                    weights_buf.raw(),
                                                    tiled.arena.raw(),
                                                    io_buffers[model_idx].raw(),
                                                ],
                                                &push,
                                                op.groups,
                                                op.threads,
                                            );
                                        }
                                    }
                                }
                            }
                            enc.endEncoding();
                            Ok(())
                        })?;
                        let key = if op.kernel.contains("conv") || op.kernel.contains("gemm") {
                            format!(
                                "{} k{} {}->{} ({}x{})",
                                op.kernel,
                                op.push.kernel_size,
                                op.push.channels[0],
                                op.push.output_channels,
                                op.push.h,
                                op.push.w
                            )
                        } else if op.kernel.contains("norm") {
                            format!("{} k{}", op.kernel, op.push.kind)
                        } else {
                            op.kernel.to_string()
                        };
                        let e = by_key.entry(key).or_insert((0, 0.0));
                        e.0 += 1;
                        e.1 += ms;
                        total_ms += ms;
                    }
                    let mut rows: Vec<_> = by_key.into_iter().collect();
                    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
                    eprintln!(
                        "[gaterv2 profile {}x{} {:?}] tile total={total_ms:.2} ms",
                        batch.tile_h, batch.tile_w, self.precision
                    );
                    for (k, (cnt, ms)) in rows.into_iter().take(18) {
                        eprintln!(
                            "  {:52} x{cnt:2}  {ms:7.2} ms  ({:5.1}%)",
                            k,
                            ms / total_ms * 100.0
                        );
                    }
                }
                encode_graph(
                    encoder,
                    &graph_pipelines[model_idx],
                    GraphBuffers {
                        arena,
                        weights: weights_buf,
                        fp32_arena,
                        input: &io_buffers[model_idx],
                        output: &io_buffers[model_idx],
                        input_offset: batch.input_offset as usize,
                        output_offset: batch.output_offset as usize,
                        tiled: Some(tiled),
                        in_tiled: Some(&in_tiled),
                        out_copy_tiled: Some(&out_copy_tiled),
                        out_planar_tiled: Some(&out_planar_tiled),
                    },
                    &graphs[model_idx],
                );
                Ok(())
            },
        )
    }

    #[cfg(feature = "cuda")]
    fn enqueue_device(
        &mut self,
        _: Shape,
        _: u64,
        _: u64,
        _: pemulih_gambar_cuda::sys::cuda::CUstream,
    ) -> Result<()> {
        Err(InferError::Unimplemented(
            "CUDA device pointers on a Metal session; use host input",
        ))
    }

    fn session_info(&self) -> SessionInfo {
        SessionInfo {
            cache_status: CacheStatus::Disabled,
            prepared_input: self
                .active
                .as_ref()
                .map(|g| Shape::nchw(g.n as u32, 3, g.h as u32, g.w as u32)),
            buffer_bytes: [
                self.weights_buf.len() as u64,
                self.arena.as_ref().map_or(0, |b| b.len() as u64)
                    + self.fp32_arena.as_ref().map_or(0, |b| b.len() as u64),
                0,
                self.io_in.as_ref().map_or(0, |b| b.len() as u64)
                    + self.io_out.as_ref().map_or(0, |b| b.len() as u64),
            ],
            startup_device_used_bytes: [self.context.current_allocated_size(), 0, 0, 0],
            model_load_ms: 0.0,
            shape_setup_ms: self.setup_ms,
        }
    }

    fn kernel_message(&self) -> String {
        format!(
            "{} (Metal, {:?}{}, Apple{:?}, Metal4={})",
            self.context.info.device_name,
            self.precision,
            if self.use_tensor_ops {
                ", tensor_ops=1"
            } else {
                ""
            },
            self.context.info.apple_family,
            self.context.info.supports_metal4
        )
    }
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
    let use_tensor_ops = parse_tensor_ops(options)?;
    let precision = MetalPrecision::from_precision(options.precision);
    let (packed, weights) = pack_weights(arch, &net, package.section(3), &offsets, precision)?;
    let context = MetalContext::open(options.device_id)?;
    check_tensor_ops(&context, use_tensor_ops)?;
    let weights_buf = context.new_private_buffer_with_data(&packed)?;
    Ok(Box::new(MetalGaterv2Session {
        context,
        arch,
        weights,
        weights_buf,
        precision,
        use_tensor_ops,
        active: None,
        active_pipelines: Vec::new(),
        arena: None,
        fp32_arena: None,
        io_in: None,
        io_out: None,
        tiler: MetalTiler::default(),
        setup_ms: [0.0; 4],
    }))
}
