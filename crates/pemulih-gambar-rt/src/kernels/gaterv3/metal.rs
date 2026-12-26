//! Native Metal runtime for GateRV3 (FP32, Mixed, and FP16), driven by the package schedule.

use std::time::Instant;

use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelInfo, ModelPackage, Precision, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_metal::{
    Buffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLComputePipelineState,
    MetalContext, MetalError, ProtocolObject, Retained,
};

use super::network::{GateShape, ModelFile, OpKind, TensorGeom};
use crate::error::{InferError, Result, narrow};
use crate::kernel::KernelSession;
use crate::metal_tiler::{MetalModelBatch, MetalTiler, TiledIo};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

const MEAN_CHUNK: i32 = 256;
const HEAD_DIM: i32 = 32;

/// Push constants matching `Push` in `pemulih-gambar-metal/shaders/common.h` (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Push {
    offsets: [i32; 4],
    channels: [i32; 4],
    weights: [i32; 4],
    output_offset: i32,
    output_channels: i32,
    h: i32,
    w: i32,
    batch: i32,
    kind: i32,
    input_h: i32,
    input_w: i32,
    kernel_size: i32,
    channel_offset: i32,
    mixed: i32,
    scratch: i32,
    more: [i32; 8],
}

const _: () = assert!(size_of::<Push>() == 128);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetalPrecision {
    Fp32,
    Mixed,
    Fp16,
}

impl MetalPrecision {
    fn from_precision(precision: Precision) -> Self {
        match precision {
            Precision::Fp32 => Self::Fp32,
            Precision::Mixed => Self::Mixed,
            Precision::Fp16 => Self::Fp16,
        }
    }

    fn element_bytes(self) -> usize {
        match self {
            Self::Fp32 => 4,
            Self::Mixed | Self::Fp16 => 2,
        }
    }

    fn mixed_flag(self) -> i32 {
        match self {
            Self::Fp32 => 0,
            Self::Mixed | Self::Fp16 => 1,
        }
    }

    fn ops_kernel(self) -> &'static str {
        match self {
            Self::Fp32 => "gaterv3_ops_f32",
            Self::Mixed | Self::Fp16 => "gaterv3_ops_f16",
        }
    }

    fn conv_kernel(self) -> &'static str {
        match self {
            Self::Fp32 => "gaterv3_conv_f32",
            Self::Mixed => "gaterv3_conv_mixed",
            Self::Fp16 => "gaterv3_conv_f16",
        }
    }

    fn norm_kernel(self) -> &'static str {
        match self {
            Self::Fp32 => "gaterv3_norm_f32",
            Self::Mixed | Self::Fp16 => "gaterv3_norm_f16",
        }
    }

    fn local_kernel(self) -> &'static str {
        match self {
            Self::Fp32 => "gaterv3_local_f32",
            Self::Mixed | Self::Fp16 => "gaterv3_local_f16",
        }
    }

    fn mean_partial_kernel(self) -> &'static str {
        match self {
            Self::Fp32 => "gaterv3_mean_partial_f32",
            Self::Mixed | Self::Fp16 => "gaterv3_mean_partial_f16",
        }
    }

    fn mean_project_kernel(self) -> &'static str {
        match self {
            Self::Fp32 => "gaterv3_mean_project_f32",
            Self::Mixed | Self::Fp16 => "gaterv3_mean_project_f16",
        }
    }

    fn inception_kernel(self) -> &'static str {
        match self {
            Self::Fp32 => "gaterv3_inception_f32",
            Self::Mixed | Self::Fp16 => "gaterv3_inception_f16",
        }
    }

    fn attention_kernel(self) -> &'static str {
        match self {
            Self::Fp32 => "gaterv3_attention_f32",
            Self::Mixed | Self::Fp16 => "gaterv3_attention_f16",
        }
    }
}

struct PackedWeights {
    bytes: Vec<u8>,
    scale: i32,
    conv_bias: Vec<i32>,
    /// Pre-transformed Winograd F(2x2, 3x3) filter byte offset per op, or -1 if ineligible.
    winograd: Vec<i32>,
}

impl PackedWeights {
    fn offset(&self, schedule: i32) -> i32 {
        if schedule < 0 {
            -1
        } else {
            schedule * self.scale
        }
    }
}

fn transform_winograd_32x32(src: &[u8], base: usize, out: &mut Vec<u8>) {
    // src holds [Cout=32, ky=3, kx=3, Cin=32] f16 weights in little-endian.
    let read = |co: usize, ky: usize, kx: usize, ci: usize| -> f32 {
        let idx = base + (((co * 3 + ky) * 3 + kx) * 32 + ci) * 2;
        half::f16::from_le_bytes([src[idx], src[idx + 1]]).to_f32()
    };
    let start = out.len();
    out.resize(start + 4 * 32 * 32 * 4 * 2, 0);
    for co in 0..32 {
        for ci in 0..32 {
            let g = |y: usize, x: usize| read(co, y, x, ci);
            let mut t = [[0.0f32; 3]; 4];
            for x in 0..3 {
                let (g0, g1, g2) = (g(0, x), g(1, x), g(2, x));
                t[0][x] = g0;
                t[1][x] = 0.5 * (g0 + g1 + g2);
                t[2][x] = 0.5 * (g0 - g1 + g2);
                t[3][x] = g2;
            }
            for (row, tr) in t.iter().enumerate() {
                let (t0, t1, t2) = (tr[0], tr[1], tr[2]);
                let u = [t0, 0.5 * (t0 + t1 + t2), 0.5 * (t0 - t1 + t2), t2];
                let dst = start + (((row * 32 + ci) * 32 + co) * 4) * 2;
                for (col, &val) in u.iter().enumerate() {
                    let b = half::f16::from_f32(val).to_le_bytes();
                    out[dst + col * 2] = b[0];
                    out[dst + col * 2 + 1] = b[1];
                }
            }
        }
    }
}

fn transform_winograd_32x32_f32(src: &[u8], base: usize, out: &mut Vec<u8>) {
    // src holds [Cout=32, ky=3, kx=3, Cin=32] f32 weights in little-endian.
    let read = |co: usize, ky: usize, kx: usize, ci: usize| -> f32 {
        let idx = base + (((co * 3 + ky) * 3 + kx) * 32 + ci) * 4;
        f32::from_le_bytes([src[idx], src[idx + 1], src[idx + 2], src[idx + 3]])
    };
    let start = out.len();
    out.resize(start + 4 * 32 * 32 * 4 * 4, 0);
    for co in 0..32 {
        for ci in 0..32 {
            let g = |y: usize, x: usize| read(co, y, x, ci);
            let mut t = [[0.0f32; 3]; 4];
            for x in 0..3 {
                let (g0, g1, g2) = (g(0, x), g(1, x), g(2, x));
                t[0][x] = g0;
                t[1][x] = 0.5 * (g0 + g1 + g2);
                t[2][x] = 0.5 * (g0 - g1 + g2);
                t[3][x] = g2;
            }
            for (row, tr) in t.iter().enumerate() {
                let (t0, t1, t2) = (tr[0], tr[1], tr[2]);
                let u = [t0, 0.5 * (t0 + t1 + t2), 0.5 * (t0 - t1 + t2), t2];
                let dst = start + (((row * 32 + ci) * 32 + co) * 4) * 4;
                for (col, &val) in u.iter().enumerate() {
                    let b = val.to_le_bytes();
                    out[dst + col * 4..dst + col * 4 + 4].copy_from_slice(&b);
                }
            }
        }
    }
}

fn pack_weights(
    model: &ModelFile,
    package: &ModelPackage,
    precision: MetalPrecision,
) -> Result<PackedWeights> {
    if precision == MetalPrecision::Fp32 {
        let mut bytes = model.weights_fp32(package).into_owned();
        let has_wino = model.ops.iter().any(|op| {
            op.kind == OpKind::Conv
                && op.x == 3
                && op.y == 0
                && model.channels(op.input[0]) == 32
                && model.channels(op.out) == 32
        });
        let w_src = has_wino.then(|| bytes.clone());
        let mut conv_bias = Vec::with_capacity(model.ops.len());
        let mut winograd = vec![-1i32; model.ops.len()];
        for (idx, op) in model.ops.iter().enumerate() {
            if op.kind == OpKind::Conv && op.x == 3 && op.y == 0 {
                let cin = model.channels(op.input[0]);
                let cout = model.channels(op.out);
                if cin == 32 && cout == 32 && op.weight[0] >= 0 {
                    let start = bytes.len().div_ceil(16) * 16;
                    bytes.resize(start, 0);
                    transform_winograd_32x32_f32(
                        w_src.as_deref().expect("checked above"),
                        (op.weight[0] * 2) as usize,
                        &mut bytes,
                    );
                    winograd[idx] = narrow(start, "GateRV3 Metal FP32 Winograd weights")?;
                }
            }
            conv_bias.push(if op.weight[1] < 0 {
                -1
            } else {
                op.weight[1] * 2
            });
        }
        return Ok(PackedWeights {
            bytes,
            scale: 2,
            conv_bias,
            winograd,
        });
    }
    let mut bytes = model.weights_fp16(package).into_owned();
    let w_src = if model.ops.iter().any(|op| {
        op.kind == OpKind::Conv
            && op.x == 3
            && op.y == 0
            && model.channels(op.input[0]) == 32
            && model.channels(op.out) == 32
    }) {
        Some(bytes.clone())
    } else {
        None
    };
    let mut conv_bias = Vec::with_capacity(model.ops.len());
    let mut winograd = vec![-1i32; model.ops.len()];
    for (idx, op) in model.ops.iter().enumerate() {
        let bias = op.weight[1];
        if op.kind == OpKind::Conv && op.x == 3 && op.y == 0 {
            let cin = model.channels(op.input[0]);
            let cout = model.channels(op.out);
            if cin == 32 && cout == 32 && op.weight[0] >= 0 {
                let start = bytes.len().div_ceil(16) * 16;
                bytes.resize(start, 0);
                transform_winograd_32x32(
                    w_src.as_deref().expect("checked above"),
                    op.weight[0] as usize,
                    &mut bytes,
                );
                winograd[idx] = narrow(start, "GateRV3 Metal Winograd weights")?;
            }
        }
        if op.kind != OpKind::Conv || bias < 0 || precision == MetalPrecision::Fp16 {
            conv_bias.push(bias);
            continue;
        }
        // Mixed convolutions read FP32 biases: append FP32 copies of the FP16 values.
        let channels = model.channels(op.out) as usize;
        let start = bytes.len().div_ceil(16) * 16;
        let source = bias as usize;
        let values: Vec<u8> = bytes[source..source + 2 * channels]
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|h| half::f16::from_le_bytes(*h).to_f32().to_le_bytes())
            .collect();
        bytes.resize(start, 0);
        bytes.extend(values);
        conv_bias.push(narrow(start, "GateRV3 Metal weights")?);
    }
    Ok(PackedWeights {
        bytes,
        scale: 1,
        conv_bias,
        winograd,
    })
}

fn ceil_div(value: i32, divisor: i32) -> i32 {
    (value - 1) / divisor + 1
}

fn norm_threads(geom: TensorGeom) -> i32 {
    let quartets = geom.c / 4;
    let mut threads = 64;
    while threads > quartets || quartets % threads != 0 {
        threads >>= 1;
    }
    threads
}

/// First-fit interval allocator over the activation arena, in element units of `T`.
fn allocate_arena(
    model: &ModelFile,
    geoms: &[TensorGeom],
    batch: i32,
    elem_bytes: usize,
) -> Result<(Vec<i32>, usize)> {
    let num_tensors = geoms.len();
    let mut birth = vec![usize::MAX; num_tensors];
    let mut death = vec![0usize; num_tensors];
    for (idx, op) in model.ops.iter().enumerate() {
        let out = op.out as usize;
        if out != 0 {
            birth[out] = birth[out].min(idx);
            death[out] = death[out].max(idx);
        }
        for &inp in &op.input {
            if inp > 0 {
                let id = inp as usize;
                death[id] = death[id].max(idx);
            }
        }
        // Keep inputs live through fused pairs: Conv+Silu/Span, Skip+RMS/Add, Concat+1x1.
        let fused_next = model.ops.get(idx + 1).is_some_and(|n| {
            (op.kind == OpKind::Conv && matches!(n.kind, OpKind::Silu | OpKind::Span))
                || (matches!(op.kind, OpKind::LocalSkip | OpKind::GlobalSkip)
                    && matches!(n.kind, OpKind::Rms | OpKind::Add))
                || (op.kind == OpKind::Concat && n.kind == OpKind::Conv && n.x == 1 && n.y == 0)
        });
        if fused_next {
            for &inp in &op.input {
                if inp > 0 {
                    let id = inp as usize;
                    death[id] = death[id].max(idx + 1);
                }
            }
            if out != 0 {
                death[out] = death[out].max(idx + 1);
            }
        }
    }

    // Alignment in elements so every tensor stays 16-byte aligned.
    let align_elems = (16 / elem_bytes).max(1);
    let mut order: Vec<usize> = (1..num_tensors)
        .filter(|&id| birth[id] != usize::MAX && model.ops.iter().any(|op| op.out == id as i32))
        .collect();
    order.sort_by_key(|&id| (birth[id], id));

    let mut offsets = vec![0i32; num_tensors];
    let mut intervals: Vec<(usize, usize, usize, usize)> = Vec::new(); // (start, end, birth, death)
    let mut arena_elems = 0usize;

    for id in order {
        let geom = geoms[id];
        let elems = (batch as usize)
            .checked_mul(geom.h as usize)
            .and_then(|v| v.checked_mul(geom.w as usize))
            .and_then(|v| v.checked_mul(geom.c as usize))
            .ok_or_else(|| InferError::OutOfMemory("GateRV3 activation size overflow".into()))?;
        let size = elems.div_ceil(align_elems) * align_elems;
        let b = birth[id];
        let d = death[id];
        // Find the lowest offset that does not overlap any live interval.
        let mut live: Vec<(usize, usize)> = intervals
            .iter()
            .filter(|&&(_, _, ob, od)| ob <= d && od >= b)
            .map(|&(s, e, _, _)| (s, e))
            .collect();
        live.sort_unstable();
        let mut candidate = 0usize;
        for (s, e) in live {
            if candidate + size <= s {
                break;
            }
            if e > candidate {
                candidate = e;
            }
        }
        offsets[id] = narrow(candidate, "GateRV3 Metal activation offset")?;
        let end = candidate + size;
        intervals.push((candidate, end, b, d));
        arena_elems = arena_elems.max(end);
    }

    let arena_bytes = arena_elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| InferError::OutOfMemory("GateRV3 Metal arena overflow".into()))?;
    Ok((offsets, arena_bytes))
}

struct DispatchOp {
    kernel: &'static str,
    push: Push,
    groups: usize,
    threads: [usize; 3],
    io_offsets: (usize, usize),
}

struct CompiledGraph {
    shape: GateShape,
    padded: GateShape,
    ops: Vec<DispatchOp>,
    arena_bytes: usize,
    scratch_bytes: usize,
}

fn build_graph(
    model: &ModelFile,
    weights: &PackedWeights,
    precision: MetalPrecision,
    shape: GateShape,
    use_tensor_ops: bool,
) -> Result<CompiledGraph> {
    let padded = model.padded(shape);
    model.check_shape(padded)?;
    let geoms = model.tensor_shapes(padded)?;
    let ops = &model.ops;
    let (offsets, arena_bytes) =
        allocate_arena(model, &geoms, padded.n, precision.element_bytes())?;

    let mut uses = vec![0usize; geoms.len()];
    for op in ops {
        for &inp in &op.input {
            if inp >= 0 {
                uses[inp as usize] += 1;
            }
        }
    }

    let mixed = precision.mixed_flag();
    let n = padded.n;
    let mut dispatches = Vec::with_capacity(ops.len());
    let mut scratch_floats = 0usize;

    let mut i = 0;
    while i < ops.len() {
        let op = ops[i];
        let out = geoms[op.out as usize];
        let mut push = Push {
            output_offset: offsets[op.out as usize],
            output_channels: out.c,
            h: out.h,
            w: out.w,
            batch: n,
            kind: op.kind as i32,
            mixed,
            ..Push::default()
        };
        for slot in 0..4 {
            let id = op.input[slot];
            if id >= 0 {
                push.offsets[slot] = offsets[id as usize];
                push.channels[slot] = geoms[id as usize].c;
            } else {
                push.offsets[slot] = -1;
            }
        }
        for slot in 0..3 {
            push.weights[slot] = weights.offset(op.weight[slot]);
        }

        match op.kind {
            OpKind::Pack => {
                push.offsets[0] = 0;
                push.channels[0] = 3;
                push.input_h = padded.h;
                push.input_w = padded.w;
                let items = (n * out.pixels() * (out.c / 4)) as usize;
                dispatches.push(DispatchOp {
                    kernel: precision.ops_kernel(),
                    push,
                    groups: items.div_ceil(64),
                    threads: [64, 1, 1],
                    io_offsets: (0, 0),
                });
            }
            OpKind::Conv => {
                if op.y != 0 {
                    return Err(InferError::Unimplemented(
                        "GateRV3 convolution channel offsets",
                    ));
                }
                let cin = geoms[op.input[0] as usize].c;
                let wino_off = weights.winograd[i];
                push.kernel_size = op.x;
                push.weights[1] = weights.conv_bias[i];
                // Fuse Conv + Silu (or Winograd + Span) when conv output is only consumed by the next op.
                let fused_silu = ops.get(i + 1).is_some_and(|next| {
                    next.kind == OpKind::Silu
                        && next.input[0] == op.out
                        && uses[op.out as usize] == 1
                });
                let fused_span = !fused_silu
                    && wino_off >= 0
                    && ops.get(i + 1).is_some_and(|next| {
                        next.kind == OpKind::Span
                            && next.input[0] == op.out
                            && next.input[1] >= 0
                            && next.input[1] != op.out
                            && uses[op.out as usize] == 1
                    });
                if fused_silu {
                    let next = ops[i + 1];
                    push.output_offset = offsets[next.out as usize];
                    push.scratch = 1;
                    i += 1;
                } else if fused_span {
                    let next = ops[i + 1];
                    push.output_offset = offsets[next.out as usize];
                    push.scratch = 2;
                    push.more[0] = offsets[next.input[1] as usize];
                    i += 1;
                }
                let use_sg = (op.x == 1 || op.x == 3) && cin % 4 == 0 && out.c % 4 == 0;
                if wino_off >= 0 {
                    push.weights[0] = wino_off;
                    let kernel = match precision {
                        MetalPrecision::Mixed => "gaterv3_winograd_mixed",
                        MetalPrecision::Fp16 => "gaterv3_winograd_f16",
                        MetalPrecision::Fp32 => "gaterv3_winograd_f32",
                    };
                    let tiles_wide = ceil_div(out.w, 2);
                    let tiles_high = ceil_div(out.h, 2);
                    let total_tiles = n * tiles_wide * tiles_high;
                    dispatches.push(DispatchOp {
                        kernel,
                        push,
                        groups: ceil_div(total_tiles, 4) as usize,
                        threads: [32, 1, 1],
                        io_offsets: (0, 0),
                    });
                } else if use_sg && precision == MetalPrecision::Fp32 {
                    let m = n * out.pixels();
                    let can_direct = op.x == 1 && cin % 8 == 0;
                    let (kernel, bn, bm, threads) = if can_direct && out.c % 128 == 0 && m % 64 == 0
                    {
                        ("gaterv3_gemm_direct_f32_n128", 128, 64, 256)
                    } else if can_direct && out.c % 64 == 0 && m % 64 == 0 {
                        ("gaterv3_gemm_direct_f32_n64", 64, 64, 128)
                    } else if can_direct && out.c % 32 == 0 && m % 64 == 0 {
                        ("gaterv3_gemm_direct_f32_n32", 32, 64, 64)
                    } else if op.x == 3 && out.c <= 32 {
                        ("gaterv3_conv3_sg_f32_n32", 32, 64, 64)
                    } else if op.x == 3 && out.c >= 128 {
                        ("gaterv3_conv3_sg_f32_n128", 128, 64, 256)
                    } else if op.x == 3 {
                        ("gaterv3_conv3_sg_f32_n64", 64, 64, 128)
                    } else {
                        let output_blocks = ceil_div(out.c, 32);
                        let pixel_blocks = ceil_div(m, 32);
                        dispatches.push(DispatchOp {
                            kernel: precision.conv_kernel(),
                            push,
                            groups: (output_blocks * pixel_blocks) as usize,
                            threads: [8, 8, 1],
                            io_offsets: (0, 0),
                        });
                        i += 1;
                        continue;
                    };
                    let output_blocks = ceil_div(out.c, bn);
                    let pixel_blocks = ceil_div(m, bm);
                    dispatches.push(DispatchOp {
                        kernel,
                        push,
                        groups: (output_blocks * pixel_blocks) as usize,
                        threads: [threads, 1, 1],
                        io_offsets: (0, 0),
                    });
                } else if use_sg {
                    let m = n * out.pixels();
                    let can_direct = op.x == 1 && cin % 8 == 0;
                    let (kernel, bn, bm, threads) = if use_tensor_ops
                        && can_direct
                        && m % 64 == 0
                        && out.c % 32 == 0
                    {
                        if m % 128 == 0 && out.c % 128 == 0 {
                            let k = match precision {
                                MetalPrecision::Mixed => "gaterv3_mpp_gemm_128x128_mixed",
                                MetalPrecision::Fp16 => "gaterv3_mpp_gemm_128x128_f16",
                                MetalPrecision::Fp32 => unreachable!(),
                            };
                            (k, 128, 128, 256)
                        } else if out.c % 128 == 0 {
                            let k = match precision {
                                MetalPrecision::Mixed => "gaterv3_mpp_gemm_64x128_mixed",
                                MetalPrecision::Fp16 => "gaterv3_mpp_gemm_64x128_f16",
                                MetalPrecision::Fp32 => unreachable!(),
                            };
                            (k, 128, 64, 128)
                        } else if out.c % 64 == 0 {
                            let k = match precision {
                                MetalPrecision::Mixed => "gaterv3_mpp_gemm_64x64_mixed",
                                MetalPrecision::Fp16 => "gaterv3_mpp_gemm_64x64_f16",
                                MetalPrecision::Fp32 => unreachable!(),
                            };
                            (k, 64, 64, 128)
                        } else {
                            let k = match precision {
                                MetalPrecision::Mixed => "gaterv3_mpp_gemm_64x32_mixed",
                                MetalPrecision::Fp16 => "gaterv3_mpp_gemm_64x32_f16",
                                MetalPrecision::Fp32 => unreachable!(),
                            };
                            (k, 32, 64, 128)
                        }
                    } else if can_direct && out.c % 128 == 0 && m % 64 == 0 {
                        let h16_mode = std::env::var("PGRT_METAL_H16ALU").unwrap_or_default();
                        if h16_mode == "1" && cin % 16 == 0 {
                            let k = match precision {
                                MetalPrecision::Mixed => "gaterv3_gemm_h16alu_n128_mixed",
                                MetalPrecision::Fp16 => "gaterv3_gemm_h16alu_n128_f16",
                                MetalPrecision::Fp32 => unreachable!(),
                            };
                            (k, 128, 64, 128)
                        } else if h16_mode == "2"
                            && cin % 16 == 0
                            && precision == MetalPrecision::Fp16
                        {
                            ("gaterv3_gemm_h16alu_n128_v2_f16", 128, 64, 128)
                        } else if h16_mode == "3"
                            && cin % 16 == 0
                            && precision == MetalPrecision::Fp16
                        {
                            ("gaterv3_gemm_h16alu_n64_f16", 64, 64, 128)
                        } else if h16_mode == "4"
                            && cin % 16 == 0
                            && precision == MetalPrecision::Fp16
                        {
                            ("gaterv3_gemm_h16alu_n128_db_f16", 128, 64, 128)
                        } else {
                            let k = match precision {
                                MetalPrecision::Mixed => "gaterv3_gemm_direct_n128_mixed",
                                MetalPrecision::Fp16 => "gaterv3_gemm_direct_n128_f16",
                                MetalPrecision::Fp32 => unreachable!(),
                            };
                            (k, 128, 64, 256)
                        }
                    } else if can_direct && out.c % 64 == 0 && m % 64 == 0 {
                        let k = match precision {
                            MetalPrecision::Mixed => "gaterv3_gemm_direct_n64_mixed",
                            MetalPrecision::Fp16 => "gaterv3_gemm_direct_n64_f16",
                            MetalPrecision::Fp32 => unreachable!(),
                        };
                        (k, 64, 64, 128)
                    } else if can_direct && out.c % 32 == 0 && m % 128 == 0 {
                        let k = match precision {
                            MetalPrecision::Mixed => "gaterv3_gemm_direct_n32_mixed",
                            MetalPrecision::Fp16 => "gaterv3_gemm_direct_n32_f16",
                            MetalPrecision::Fp32 => unreachable!(),
                        };
                        (k, 32, 128, 128)
                    } else {
                        match (precision, op.x, out.c) {
                            (MetalPrecision::Mixed, 1, c) if c <= 32 => {
                                ("gaterv3_gemm_sg_n32_mixed", 32, 128, 128)
                            }
                            (MetalPrecision::Mixed, 1, c) if c >= 128 => {
                                ("gaterv3_gemm_sg_n128_mixed", 128, 64, 256)
                            }
                            (MetalPrecision::Mixed, 1, _) => ("gaterv3_gemm_sg_mixed", 64, 64, 128),
                            (MetalPrecision::Mixed, 3, c) if c <= 32 => {
                                ("gaterv3_conv3_sg_n32_mixed", 32, 128, 128)
                            }
                            (MetalPrecision::Mixed, 3, c) if c >= 128 => {
                                ("gaterv3_conv3_sg_n128_mixed", 128, 64, 256)
                            }
                            (MetalPrecision::Mixed, 3, _) => {
                                ("gaterv3_conv3_sg_mixed", 64, 64, 128)
                            }
                            (MetalPrecision::Fp16, 1, c) if c <= 32 => {
                                ("gaterv3_gemm_sg_n32_f16", 32, 128, 128)
                            }
                            (MetalPrecision::Fp16, 1, c) if c >= 128 => {
                                ("gaterv3_gemm_sg_n128_f16", 128, 64, 256)
                            }
                            (MetalPrecision::Fp16, 1, _) => ("gaterv3_gemm_sg_f16", 64, 64, 128),
                            (MetalPrecision::Fp16, 3, c) if c <= 32 => {
                                ("gaterv3_conv3_sg_n32_f16", 32, 128, 128)
                            }
                            (MetalPrecision::Fp16, 3, c) if c >= 128 => {
                                ("gaterv3_conv3_sg_n128_f16", 128, 64, 256)
                            }
                            (MetalPrecision::Fp16, 3, _) => ("gaterv3_conv3_sg_f16", 64, 64, 128),
                            _ => unreachable!(),
                        }
                    };
                    let output_blocks = ceil_div(out.c, bn);
                    let pixel_blocks = ceil_div(n * out.pixels(), bm);
                    dispatches.push(DispatchOp {
                        kernel,
                        push,
                        groups: (output_blocks * pixel_blocks) as usize,
                        threads: [threads, 1, 1],
                        io_offsets: (0, 0),
                    });
                } else {
                    let output_blocks = ceil_div(out.c, 32);
                    let pixel_blocks = ceil_div(n * out.pixels(), 32);
                    dispatches.push(DispatchOp {
                        kernel: precision.conv_kernel(),
                        push,
                        groups: (output_blocks * pixel_blocks) as usize,
                        threads: [8, 8, 1],
                        io_offsets: (0, 0),
                    });
                }
            }
            OpKind::LocalSkip | OpKind::GlobalSkip
                if ops
                    .get(i + 1)
                    .is_some_and(|next| next.kind == OpKind::Rms && next.input[0] == op.out) =>
            {
                let next = ops[i + 1];
                let norm_out = geoms[next.out as usize];
                push.offsets[3] = offsets[op.out as usize];
                push.output_offset = offsets[next.out as usize];
                push.output_channels = norm_out.c;
                push.weights = [
                    weights.offset(op.weight[0]),
                    weights.offset(next.weight[0]),
                    weights.offset(next.weight[1]),
                    0,
                ];
                let threads = norm_threads(norm_out);
                let groups = ceil_div(n * norm_out.pixels(), 64 / threads) as usize;
                dispatches.push(DispatchOp {
                    kernel: precision.norm_kernel(),
                    push,
                    groups,
                    threads: [64, 1, 1],
                    io_offsets: (0, 0),
                });
                i += 1;
            }
            OpKind::Rms => {
                let threads = norm_threads(out);
                let groups = ceil_div(n * out.pixels(), 64 / threads) as usize;
                dispatches.push(DispatchOp {
                    kernel: precision.norm_kernel(),
                    push,
                    groups,
                    threads: [64, 1, 1],
                    io_offsets: (0, 0),
                });
            }
            OpKind::Local => {
                let items = (n * out.pixels() * (out.c / 4)) as usize;
                dispatches.push(DispatchOp {
                    kernel: precision.local_kernel(),
                    push,
                    groups: items.div_ceil(64),
                    threads: [64, 1, 1],
                    io_offsets: (0, 0),
                });
            }
            OpKind::MeanProject => {
                let source = geoms[op.input[0] as usize];
                let chunks = ceil_div(source.pixels(), MEAN_CHUNK);
                scratch_floats = scratch_floats.max((n * chunks * out.c) as usize);
                let mut partial_push = push;
                partial_push.input_h = source.h;
                partial_push.input_w = source.w;
                partial_push.output_offset = 0;
                dispatches.push(DispatchOp {
                    kernel: precision.mean_partial_kernel(),
                    push: partial_push,
                    groups: (n * (out.c / 8) * chunks) as usize,
                    threads: [64, 1, 1],
                    io_offsets: (0, 0),
                });

                push.input_h = source.h;
                push.input_w = source.w;
                push.scratch = chunks;
                dispatches.push(DispatchOp {
                    kernel: precision.mean_project_kernel(),
                    push,
                    groups: (n * (out.c / 4)) as usize,
                    threads: [64, 1, 1],
                    io_offsets: (0, 0),
                });
            }
            OpKind::Inception => {
                let band = out.c / 12;
                let pixels = n * out.pixels();
                let groups = ceil_div(pixels * (out.c - 3 * band) / 4, 64)
                    + 3 * ceil_div(pixels * band / 4, 64);
                dispatches.push(DispatchOp {
                    kernel: precision.inception_kernel(),
                    push,
                    groups: groups as usize,
                    threads: [64, 1, 1],
                    io_offsets: (0, 0),
                });
            }
            OpKind::Attention => {
                let groups = n * (out.c / HEAD_DIM) * ceil_div(out.pixels(), 64);
                dispatches.push(DispatchOp {
                    kernel: precision.attention_kernel(),
                    push,
                    groups: groups as usize,
                    threads: [64, 1, 1],
                    io_offsets: (0, 0),
                });
            }
            OpKind::Rgb => {
                push.offsets[1] = 0;
                push.output_offset = 0;
                push.input_h = padded.h;
                push.input_w = padded.w;
                push.h = padded.h;
                push.w = padded.w;
                let items = (n * 3 * padded.h * padded.w) as usize;
                dispatches.push(DispatchOp {
                    kernel: precision.ops_kernel(),
                    push,
                    groups: items.div_ceil(64),
                    threads: [64, 1, 1],
                    io_offsets: (0, 0),
                });
            }
            OpKind::Silu => {
                let items = if precision == MetalPrecision::Fp32 {
                    (n * out.pixels() * out.c) as usize
                } else {
                    (n * out.pixels() * (out.c / 4)) as usize
                };
                dispatches.push(DispatchOp {
                    kernel: precision.ops_kernel(),
                    push,
                    groups: items.div_ceil(64),
                    threads: [64, 1, 1],
                    io_offsets: (0, 0),
                });
            }
            OpKind::Concat
                if uses[op.out as usize] == 1
                    && op.input.iter().all(|&id| id != 0)
                    && op.input.iter().filter(|&&id| id >= 0).all(|&id| {
                        let c = geoms[id as usize].c;
                        if use_tensor_ops && precision != MetalPrecision::Fp32 {
                            c % 32 == 0
                        } else {
                            c % 8 == 0
                        }
                    })
                    && ops.get(i + 1).is_some_and(|next| {
                        next.kind == OpKind::Conv
                            && next.x == 1
                            && next.y == 0
                            && next.input[0] == op.out
                            && geoms[next.out as usize].c % 32 == 0
                            && {
                                let m = n * geoms[next.out as usize].pixels();
                                let cout = geoms[next.out as usize].c;
                                (cout % 128 == 0 && m % 64 == 0)
                                    || (cout % 64 == 0 && m % 64 == 0)
                                    || (cout % 32 == 0
                                        && ((use_tensor_ops || precision == MetalPrecision::Fp32)
                                            && m % 64 == 0
                                            || m % 128 == 0))
                            }
                    }) =>
            {
                let next = ops[i + 1];
                let conv_out = geoms[next.out as usize];
                let m = n * conv_out.pixels();
                push.kind = OpKind::Conv as i32;
                push.kernel_size = 1;
                push.output_offset = offsets[next.out as usize];
                push.output_channels = conv_out.c;
                push.weights = [
                    weights.offset(next.weight[0]),
                    weights.conv_bias[i + 1],
                    weights.offset(next.weight[2]),
                    0,
                ];
                let (kernel, bn, bm, threads) =
                    if use_tensor_ops && precision != MetalPrecision::Fp32 {
                        if conv_out.c % 128 == 0 {
                            let k = match precision {
                                MetalPrecision::Mixed => "gaterv3_mpp_gemm_concat_64x128_mixed",
                                MetalPrecision::Fp16 => "gaterv3_mpp_gemm_concat_64x128_f16",
                                MetalPrecision::Fp32 => unreachable!(),
                            };
                            (k, 128, 64, 128)
                        } else if conv_out.c % 64 == 0 {
                            let k = match precision {
                                MetalPrecision::Mixed => "gaterv3_mpp_gemm_concat_64x64_mixed",
                                MetalPrecision::Fp16 => "gaterv3_mpp_gemm_concat_64x64_f16",
                                MetalPrecision::Fp32 => unreachable!(),
                            };
                            (k, 64, 64, 128)
                        } else {
                            let k = match precision {
                                MetalPrecision::Mixed => "gaterv3_mpp_gemm_concat_64x32_mixed",
                                MetalPrecision::Fp16 => "gaterv3_mpp_gemm_concat_64x32_f16",
                                MetalPrecision::Fp32 => unreachable!(),
                            };
                            (k, 32, 64, 128)
                        }
                    } else if conv_out.c % 128 == 0 && m % 64 == 0 {
                        let k = match precision {
                            MetalPrecision::Mixed => "gaterv3_gemm_concat_n128_mixed",
                            MetalPrecision::Fp16 => "gaterv3_gemm_concat_n128_f16",
                            MetalPrecision::Fp32 => "gaterv3_gemm_concat_f32_n128",
                        };
                        (k, 128, 64, 256)
                    } else if conv_out.c % 64 == 0 && m % 64 == 0 {
                        let k = match precision {
                            MetalPrecision::Mixed => "gaterv3_gemm_concat_n64_mixed",
                            MetalPrecision::Fp16 => "gaterv3_gemm_concat_n64_f16",
                            MetalPrecision::Fp32 => "gaterv3_gemm_concat_f32_n64",
                        };
                        (k, 64, 64, 128)
                    } else {
                        let k = match precision {
                            MetalPrecision::Mixed => "gaterv3_gemm_concat_n32_mixed",
                            MetalPrecision::Fp16 => "gaterv3_gemm_concat_n32_f16",
                            MetalPrecision::Fp32 => "gaterv3_gemm_concat_f32_n32",
                        };
                        if precision == MetalPrecision::Fp32 {
                            (k, 32, 64, 64)
                        } else {
                            (k, 32, 128, 128)
                        }
                    };
                let groups = ceil_div(conv_out.c, bn) * ceil_div(m, bm);
                dispatches.push(DispatchOp {
                    kernel,
                    push,
                    groups: groups as usize,
                    threads: [threads, 1, 1],
                    io_offsets: (0, 0),
                });
                i += 1;
            }
            OpKind::GlobalSkip
                if uses[op.out as usize] == 1
                    && ops.get(i + 1).is_some_and(|next| {
                        next.kind == OpKind::Add
                            && (next.input[0] == op.out || next.input[1] == op.out)
                    }) =>
            {
                let next = ops[i + 1];
                let other = if next.input[0] == op.out {
                    next.input[1]
                } else {
                    next.input[0]
                };
                push.output_offset = offsets[next.out as usize];
                push.scratch = 1;
                push.more[0] = offsets[other as usize];
                let items = (n * out.pixels() * (out.c / 4)) as usize;
                dispatches.push(DispatchOp {
                    kernel: precision.ops_kernel(),
                    push,
                    groups: items.div_ceil(64),
                    threads: [64, 1, 1],
                    io_offsets: (0, 0),
                });
                i += 1;
            }
            OpKind::LocalSkip
            | OpKind::GlobalSkip
            | OpKind::Shuffle
            | OpKind::Concat
            | OpKind::Span
            | OpKind::Depthwise
            | OpKind::Gate
            | OpKind::Add
            | OpKind::ShuffleConcat => {
                let source = geoms[op.input[0] as usize];
                push.input_h = source.h;
                push.input_w = source.w;
                let items = (n * out.pixels() * (out.c / 4)) as usize;
                dispatches.push(DispatchOp {
                    kernel: precision.ops_kernel(),
                    push,
                    groups: items.div_ceil(64),
                    threads: [64, 1, 1],
                    io_offsets: (0, 0),
                });
            }
        }
        i += 1;
    }

    Ok(CompiledGraph {
        shape,
        padded,
        ops: dispatches,
        arena_bytes,
        scratch_bytes: scratch_floats * 4,
    })
}

fn rgb_io(shape: Shape, bytes: u64) -> IoDesc {
    let tensor = |name| TensorDesc {
        name,
        shape,
        dtype: Dtype::Float32,
        bytes,
    };
    IoDesc {
        input: tensor("input"),
        output: tensor("output"),
    }
}

fn ensure_private_buffer(
    context: &MetalContext,
    slot: &mut Option<Buffer>,
    bytes: usize,
) -> Result<()> {
    if slot.as_ref().is_some_and(|b| b.len() >= bytes) {
        return Ok(());
    }
    *slot = None;
    *slot = Some(context.new_private_buffer(bytes.max(16))?);
    Ok(())
}

fn ensure_buffer(context: &MetalContext, slot: &mut Option<Buffer>, bytes: usize) -> Result<()> {
    if slot.as_ref().is_some_and(|b| b.len() >= bytes) {
        return Ok(());
    }
    *slot = None;
    *slot = Some(context.new_buffer(bytes.max(16))?);
    Ok(())
}

type ConvShapeKey = (i32, i32, i32, i32, i32);

struct GraphBuffers<'a> {
    arena: &'a Buffer,
    weights: &'a Buffer,
    input: &'a Buffer,
    output: &'a Buffer,
    scratch: &'a Buffer,
    input_offset: usize,
    output_offset: usize,
    tiled: Option<TiledIo<'a>>,
    pack_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
    rgb_copy_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
    rgb_planar_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
}

fn encode_graph(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipelines: &[Retained<ProtocolObject<dyn MTLComputePipelineState>>],
    bufs: GraphBuffers<'_>,
    graph: &CompiledGraph,
) {
    for (op, pipeline) in graph.ops.iter().zip(pipelines) {
        let mut push = op.push;
        if let Some(tiled) = bufs.tiled
            && tiled.extract_record >= 0
            && op.push.kind == OpKind::Pack as i32
            && let Some(pack_pipe) = bufs.pack_tiled
        {
            push.more[0] = tiled.extract_record;
            let groups = ((push.batch * push.h * push.w) as usize).div_ceil(64);
            // SAFETY: all buffers remain alive until submit_and_wait finishes.
            unsafe {
                MetalContext::dispatch_with_bytes(
                    encoder,
                    pack_pipe,
                    &[
                        bufs.arena.raw(),
                        tiled.args.raw(),
                        tiled.arena.raw(),
                        bufs.output.raw(),
                    ],
                    &push,
                    [groups.max(1), 1, 1],
                    [64, 1, 1],
                );
            }
            continue;
        }
        if let Some(tiled) = bufs.tiled
            && tiled.extract_record >= 0
            && op.push.kind == OpKind::Rgb as i32
        {
            push.more[0] = tiled.extract_record;
            let groups = ((push.batch * push.h * push.w) as usize).div_ceil(64);
            if tiled.skip_copy
                && let Some(rgb_pipe) = bufs.rgb_copy_tiled
            {
                push.scratch = 0;
                // SAFETY: all buffers remain alive until submit_and_wait finishes.
                unsafe {
                    MetalContext::dispatch_with_bytes(
                        encoder,
                        rgb_pipe,
                        &[
                            bufs.arena.raw(),
                            bufs.weights.raw(),
                            tiled.arena.raw(),
                            tiled.args.raw(),
                        ],
                        &push,
                        [groups.max(1), 1, 1],
                        [64, 1, 1],
                    );
                }
                continue;
            } else if let Some(rgb_pipe) = bufs.rgb_planar_tiled {
                push.scratch = 1;
                push.output_offset = (bufs.output_offset / 4) as i32;
                // SAFETY: all buffers remain alive until submit_and_wait finishes.
                unsafe {
                    encoder.setBuffer_offset_atIndex(Some(tiled.args.raw()), 0, 5);
                    MetalContext::dispatch_with_bytes(
                        encoder,
                        rgb_pipe,
                        &[
                            bufs.arena.raw(),
                            bufs.weights.raw(),
                            tiled.arena.raw(),
                            bufs.output.raw(),
                        ],
                        &push,
                        [groups.max(1), 1, 1],
                        [64, 1, 1],
                    );
                }
                continue;
            }
        }
        // Pack reads input; Rgb reads input and writes output; MeanProject uses scratch.
        let (aux_in, aux_out) =
            if op.push.kind == OpKind::MeanProject as i32 && op.kernel.contains("mean") {
                (bufs.input, bufs.scratch)
            } else {
                (bufs.input, bufs.output)
            };
        if op.push.kind == OpKind::Pack as i32 {
            push.offsets[0] = (bufs.input_offset / 4) as i32;
        } else if op.push.kind == OpKind::Rgb as i32 {
            push.offsets[1] = (bufs.input_offset / 4) as i32;
            push.output_offset = (bufs.output_offset / 4) as i32;
        }
        let _ = op.io_offsets;
        // SAFETY: all buffers remain alive until submit_and_wait finishes.
        unsafe {
            MetalContext::dispatch_with_bytes(
                encoder,
                pipeline,
                &[
                    bufs.arena.raw(),
                    bufs.weights.raw(),
                    aux_in.raw(),
                    aux_out.raw(),
                ],
                &push,
                [op.groups.max(1), 1, 1],
                op.threads,
            );
        }
    }
}

pub(in crate::kernels) struct MetalGaterv3Session {
    context: MetalContext,
    model: ModelFile,
    packed_weights: PackedWeights,
    weights_buf: Buffer,
    precision: MetalPrecision,
    use_tensor_ops: bool,
    alignment: i32,
    active: Option<CompiledGraph>,
    active_pipelines: Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    arena: Option<Buffer>,
    scratch: Option<Buffer>,
    io_in: Option<Buffer>,
    io_out: Option<Buffer>,
    tiler: MetalTiler,
    setup_ms: [f64; 4],
}

impl MetalGaterv3Session {
    fn checked_shape(shape: Shape) -> Result<GateShape> {
        if shape.rank != 4 || shape.dimensions[1] != 3 {
            return Err(InferError::InvalidArgument(
                "GateRV3 input requires RGB NCHW".into(),
            ));
        }
        GateShape::checked_dims(
            shape.dimensions[0],
            shape.dimensions[2],
            shape.dimensions[3],
        )
    }

    fn prepare_internal(&mut self, shape: GateShape) -> Result<()> {
        let padded = self.model.padded(shape);
        if self
            .active
            .as_ref()
            .is_some_and(|g| g.shape == shape && g.padded == padded)
        {
            return Ok(());
        }
        let start = Instant::now();
        let graph = build_graph(
            &self.model,
            &self.packed_weights,
            self.precision,
            shape,
            self.use_tensor_ops,
        )?;
        let mut pipelines = Vec::with_capacity(graph.ops.len());
        for op in &graph.ops {
            pipelines.push(Retained::from(self.context.pipeline(op.kernel)?));
        }
        ensure_private_buffer(&self.context, &mut self.arena, graph.arena_bytes)?;
        ensure_private_buffer(&self.context, &mut self.scratch, graph.scratch_bytes)?;
        let io_bytes = (padded.n as usize) * 3 * (padded.h as usize) * (padded.w as usize) * 4;
        ensure_buffer(&self.context, &mut self.io_in, io_bytes)?;
        ensure_buffer(&self.context, &mut self.io_out, io_bytes)?;
        self.active = Some(graph);
        self.active_pipelines = pipelines;
        self.setup_ms[0] = start.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
}

impl KernelSession for MetalGaterv3Session {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "gaterv3",
            scale: 1,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: self.alignment,
            minimum: 1,
            internal_border: 0,
            fixed_spatial_through: 0,
        }
    }

    fn tensors(&self) -> IoDesc {
        rgb_io(Shape::nchw(0, 3, 0, 0), 0)
    }

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        let dims = Self::checked_shape(shape)?;
        let padded = self.model.padded(dims);
        self.model.check_shape(padded)?;
        let bytes = (dims.n as u64) * 3 * (dims.h as u64) * (dims.w as u64) * 4;
        Ok(rgb_io(shape, bytes))
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let dims = Self::checked_shape(shape)?;
        let padded = self.model.padded(dims);
        self.model.check_shape(padded)?;
        let graph = build_graph(
            &self.model,
            &self.packed_weights,
            self.precision,
            dims,
            self.use_tensor_ops,
        )?;
        let io_bytes = (padded.n as u64) * 3 * (padded.h as u64) * (padded.w as u64) * 4;
        let vram = self.context.vram_info();
        Ok(MemoryInfo {
            buffer_bytes: [
                self.weights_buf.len() as u64,
                graph.arena_bytes as u64,
                graph.scratch_bytes as u64,
                io_bytes * 2,
            ],
            device_free: vram.free_bytes,
            device_total: vram.total_bytes,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        let dims = Self::checked_shape(shape)?;
        self.prepare_internal(dims)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let dims = Self::checked_shape(shape)?;
        self.prepare_internal(dims)?;
        let graph = self.active.as_ref().expect("prepared above");
        let padded = graph.padded;

        // Copy input RGB into the padded shared buffer (planes are [n, 3, h, w]).
        let io_in = self.io_in.as_mut().expect("prepared above");
        if dims.h == padded.h && dims.w == padded.w {
            let bytes = (dims.n as usize) * 3 * (dims.h as usize) * (dims.w as usize) * 4;
            io_in.contents_mut()[..bytes].copy_from_slice(&input[..bytes]);
        } else {
            let dst = io_in.contents_mut();
            let src_plane = (dims.h as usize) * (dims.w as usize);
            let dst_plane = (padded.h as usize) * (padded.w as usize);
            for n in 0..dims.n as usize {
                for c in 0..3 {
                    let s_base = (n * 3 + c) * src_plane * 4;
                    let d_base = (n * 3 + c) * dst_plane * 4;
                    for y in 0..padded.h as usize {
                        let sy = if y < dims.h as usize {
                            y
                        } else if padded.h - dims.h < dims.h {
                            2 * dims.h as usize - 2 - y
                        } else {
                            dims.h as usize - 1
                        };
                        for x in 0..padded.w as usize {
                            let sx = if x < dims.w as usize {
                                x
                            } else if padded.w - dims.w < dims.w {
                                2 * dims.w as usize - 2 - x
                            } else {
                                dims.w as usize - 1
                            };
                            let si = s_base + (sy * dims.w as usize + sx) * 4;
                            let di = d_base + (y * padded.w as usize + x) * 4;
                            dst[di..di + 4].copy_from_slice(&input[si..si + 4]);
                        }
                    }
                }
            }
        }

        let arena = self.arena.as_ref().expect("prepared above");
        let scratch = self.scratch.as_ref().expect("prepared above");
        let io_in = self.io_in.as_ref().expect("prepared above");
        let io_out = self.io_out.as_ref().expect("prepared above");
        let pipelines = &self.active_pipelines;
        let weights_buf = &self.weights_buf;
        let context = &self.context;

        let profile = std::env::var_os("PGRT_METAL_PROFILE").is_some_and(|v| v == "1");
        if profile {
            let mut by_kernel: std::collections::BTreeMap<&'static str, (usize, f64)> =
                std::collections::BTreeMap::new();
            let mut conv_shapes: std::collections::BTreeMap<ConvShapeKey, (usize, f64)> =
                std::collections::BTreeMap::new();
            let mut total_ms = 0.0;
            for (op, pipeline) in graph.ops.iter().zip(pipelines) {
                let push = op.push;
                let (aux_in, aux_out) =
                    if op.push.kind == OpKind::MeanProject as i32 && op.kernel.contains("mean") {
                        (io_in, scratch)
                    } else {
                        (io_in, io_out)
                    };
                let ms = context.submit_and_time(|cmd| {
                    let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
                        MetalError::Runtime("Failed to create Metal compute encoder".into())
                    })?;
                    unsafe {
                        MetalContext::dispatch_with_bytes(
                            &encoder,
                            pipeline,
                            &[arena.raw(), weights_buf.raw(), aux_in.raw(), aux_out.raw()],
                            &push,
                            [op.groups.max(1), 1, 1],
                            op.threads,
                        );
                    }
                    encoder.endEncoding();
                    Ok(())
                })?;
                total_ms += ms;
                let entry = by_kernel.entry(op.kernel).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += ms;
                if op.kernel.contains("conv") {
                    let key = (
                        op.push.h,
                        op.push.w,
                        op.push.channels[0],
                        op.push.output_channels,
                        op.push.kernel_size,
                    );
                    let ce = conv_shapes.entry(key).or_insert((0, 0.0));
                    ce.0 += 1;
                    ce.1 += ms;
                }
            }
            eprintln!(
                "=== Metal profile ({:?}, {}x{}x{}) total_gpu={total_ms:.2} ms ===",
                self.precision, dims.n, dims.h, dims.w
            );
            for (k, (cnt, ms)) in &by_kernel {
                eprintln!(
                    "  {k:28}  {cnt:3} ops  {ms:8.3} ms  ({:5.1}%)",
                    100.0 * ms / total_ms
                );
            }
            let mut cs: Vec<_> = conv_shapes.into_iter().collect();
            cs.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
            for ((h, w, cin, cout, k), (cnt, ms)) in cs.into_iter().take(15) {
                eprintln!(
                    "    conv {h:3}x{w:3} {cin:4}->{cout:4} k={k}  x{cnt:2}  {ms:8.3} ms  ({:5.1}%)",
                    100.0 * ms / total_ms
                );
            }
        } else {
            context.submit_and_wait(|cmd| {
                let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
                    MetalError::Runtime("Failed to create Metal compute encoder for GateRV3".into())
                })?;
                encode_graph(
                    &encoder,
                    pipelines,
                    GraphBuffers {
                        arena,
                        weights: weights_buf,
                        input: io_in,
                        output: io_out,
                        scratch,
                        input_offset: 0,
                        output_offset: 0,
                        tiled: None,
                        pack_tiled: None,
                        rgb_copy_tiled: None,
                        rgb_planar_tiled: None,
                    },
                    graph,
                );
                encoder.endEncoding();
                Ok(())
            })?;
        }

        let out_bytes = self.io_out.as_ref().expect("prepared above").contents();
        if dims.h == padded.h && dims.w == padded.w {
            let bytes = (dims.n as usize) * 3 * (dims.h as usize) * (dims.w as usize) * 4;
            output[..bytes].copy_from_slice(&out_bytes[..bytes]);
        } else {
            let src_plane = (padded.h as usize) * (padded.w as usize);
            let dst_plane = (dims.h as usize) * (dims.w as usize);
            for n in 0..dims.n as usize {
                for c in 0..3 {
                    let s_base = (n * 3 + c) * src_plane * 4;
                    let d_base = (n * 3 + c) * dst_plane * 4;
                    for y in 0..dims.h as usize {
                        let row_bytes = dims.w as usize * 4;
                        let si = s_base + y * padded.w as usize * 4;
                        let di = d_base + y * row_bytes;
                        output[di..di + row_bytes].copy_from_slice(&out_bytes[si..si + row_bytes]);
                    }
                }
            }
        }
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
        let mut graph_pipelines: Vec<Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>> =
            Vec::with_capacity(plan.plan.groups.len());
        let mut model_batches = Vec::with_capacity(plan.plan.groups.len());
        let mut io_buffers = Vec::with_capacity(plan.plan.groups.len());
        let mut max_arena = 0usize;
        let mut max_scratch = 0usize;

        for group in &plan.plan.groups {
            if model_batches
                .iter()
                .any(|m: &MetalModelBatch| m.shape == group.shape)
            {
                continue;
            }
            let dims = Self::checked_shape(group.shape)?;
            let graph = build_graph(
                &self.model,
                &self.packed_weights,
                self.precision,
                dims,
                self.use_tensor_ops,
            )?;
            let mut pipes = Vec::with_capacity(graph.ops.len());
            for op in &graph.ops {
                pipes.push(Retained::from(self.context.pipeline(op.kernel)?));
            }
            let tile_bytes = (graph.padded.n as usize)
                * 3
                * (graph.padded.h as usize)
                * (graph.padded.w as usize)
                * 4;
            let output_offset = tile_bytes.div_ceil(256) * 256;
            let io_buf = if options.overlap == 0 && !plan.raw && plan.grid.context == 0 {
                self.context.new_private_buffer(16)?
            } else {
                self.context
                    .new_private_buffer(output_offset + tile_bytes)?
            };
            max_arena = max_arena.max(graph.arena_bytes);
            max_scratch = max_scratch.max(graph.scratch_bytes);
            model_batches.push(MetalModelBatch {
                shape: group.shape,
                input_offset: 0,
                output_offset: output_offset as u64,
                tile_h: graph.padded.h,
                tile_w: graph.padded.w,
            });
            io_buffers.push(io_buf);
            graphs.push(graph);
            graph_pipelines.push(pipes);
        }

        ensure_private_buffer(&self.context, &mut self.arena, max_arena)?;
        ensure_private_buffer(&self.context, &mut self.scratch, max_scratch)?;

        let arena = self.arena.as_ref().expect("allocated above");
        let scratch = self.scratch.as_ref().expect("allocated above");
        let weights_buf = &self.weights_buf;
        let io_refs: Vec<&Buffer> = io_buffers.iter().collect();

        let pack_tiled_name = if self.precision == MetalPrecision::Fp32 {
            "gaterv3_pack_tiled_f32"
        } else {
            "gaterv3_pack_tiled_f16"
        };
        let rgb_copy_name = if self.precision == MetalPrecision::Fp32 {
            "gaterv3_rgb_copy_tiled_f32"
        } else {
            "gaterv3_rgb_copy_tiled_f16"
        };
        let rgb_planar_name = if self.precision == MetalPrecision::Fp32 {
            "gaterv3_rgb_planar_tiled_f32"
        } else {
            "gaterv3_rgb_planar_tiled_f16"
        };
        let pack_tiled = Retained::from(self.context.pipeline(pack_tiled_name)?);
        let rgb_copy_tiled = Retained::from(self.context.pipeline(rgb_copy_name)?);
        let rgb_planar_tiled = Retained::from(self.context.pipeline(rgb_planar_name)?);

        let mut profiled = false;
        let profile = std::env::var_os("PGRT_METAL_PROFILE").is_some_and(|v| v == "1");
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
                    let mut by_kernel: std::collections::BTreeMap<&'static str, (usize, f64)> =
                        std::collections::BTreeMap::new();
                    let mut conv_shapes: std::collections::BTreeMap<ConvShapeKey, (usize, f64)> =
                        std::collections::BTreeMap::new();
                    let mut total_ms = 0.0;
                    for (op, pipeline) in graphs[model_idx].ops.iter().zip(&graph_pipelines[model_idx]) {
                        let mut push = op.push;
                        let (aux_in, aux_out) =
                            if op.push.kind == OpKind::MeanProject as i32 && op.kernel.contains("mean") {
                                (&io_buffers[model_idx], scratch)
                            } else {
                                (&io_buffers[model_idx], &io_buffers[model_idx])
                            };
                        if op.push.kind == OpKind::Pack as i32 {
                            push.offsets[0] = (batch.input_offset / 4) as i32;
                        } else if op.push.kind == OpKind::Rgb as i32 {
                            push.offsets[1] = (batch.input_offset / 4) as i32;
                            push.output_offset = (batch.output_offset / 4) as i32;
                        }
                        let ms = ctx.submit_and_time(|pcmd| {
                            let enc = pcmd.computeCommandEncoder().ok_or_else(|| {
                                MetalError::Runtime("Failed to create compute encoder".into())
                            })?;
                            unsafe {
                                MetalContext::dispatch_with_bytes(
                                    &enc,
                                    pipeline,
                                    &[arena.raw(), weights_buf.raw(), aux_in.raw(), aux_out.raw()],
                                    &push,
                                    [op.groups.max(1), 1, 1],
                                    op.threads,
                                );
                            }
                            enc.endEncoding();
                            Ok(())
                        })?;
                        total_ms += ms;
                        let entry = by_kernel.entry(op.kernel).or_insert((0, 0.0));
                        entry.0 += 1;
                        entry.1 += ms;
                        if op.kernel.contains("conv") || op.kernel.contains("gemm") || op.kernel.contains("winograd") {
                            let key = (op.push.h, op.push.w, op.push.channels[0], op.push.output_channels, op.push.kernel_size);
                            let ce = conv_shapes.entry(key).or_insert((0, 0.0));
                            ce.0 += 1;
                            ce.1 += ms;
                        }
                    }
                    let d = graphs[model_idx].padded;
                    let mb = |b: usize| b as f64 / (1024.0 * 1024.0);
                    let io_total: usize = io_buffers.iter().map(Buffer::len).sum();
                    eprintln!(
                        "=== Metal memory ({:?}, ov={}) weights={:.1} MB arena={:.1} MB scratch={:.1} MB io={:.1} MB tiler={:.1} MB allocated={:.1} MB max_ws={:.1} MB ===",
                        self.precision,
                        options.overlap,
                        mb(weights_buf.len()),
                        mb(arena.len()),
                        mb(scratch.len()),
                        mb(io_total),
                        mb(tiled.arena.len() + tiled.args.len()),
                        mb(ctx.current_allocated_size() as usize),
                        mb(ctx.recommended_max_working_set_size() as usize),
                    );
                    eprintln!("=== Batch GPU profile ({:?}, {}x{}x{}) total_gpu={total_ms:.2} ms ===", self.precision, d.n, d.h, d.w);
                    for (k, (cnt, ms)) in &by_kernel {
                        eprintln!("  {k:28}  {cnt:3} ops  {ms:8.3} ms  ({:5.1}%)", 100.0 * ms / total_ms);
                    }
                    let mut cs: Vec<_> = conv_shapes.into_iter().collect();
                    cs.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
                    for ((h, w, cin, cout, k), (cnt, ms)) in cs.into_iter().take(12) {
                        eprintln!("    conv {h:3}x{w:3} {cin:4}->{cout:4} k={k}  x{cnt:2}  {ms:8.3} ms  ({:5.1}%)", 100.0 * ms / total_ms);
                    }
                }
                encode_graph(
                    encoder,
                    &graph_pipelines[model_idx],
                    GraphBuffers {
                        arena,
                        weights: weights_buf,
                        input: &io_buffers[model_idx],
                        output: &io_buffers[model_idx],
                        scratch,
                        input_offset: batch.input_offset as usize,
                        output_offset: batch.output_offset as usize,
                        tiled: Some(tiled),
                        pack_tiled: Some(&pack_tiled),
                        rgb_copy_tiled: Some(&rgb_copy_tiled),
                        rgb_planar_tiled: Some(&rgb_planar_tiled),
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
                .map(|g| Shape::nchw(g.shape.n as u32, 3, g.shape.h as u32, g.shape.w as u32)),
            buffer_bytes: [
                self.weights_buf.len() as u64,
                self.arena.as_ref().map_or(0, |b| b.len() as u64),
                self.scratch.as_ref().map_or(0, |b| b.len() as u64),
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
            "{} (Metal, {:?}, Apple{:?}, Metal4={})",
            self.context.info.device_name,
            self.precision,
            self.context.info.apple_family,
            self.context.info.supports_metal4
        )
    }
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    let use_tensor_ops = match options.kernel_options.get("tensor_ops") {
        Some(&v) => crate::kernels::flag_option("Metal GateRV3 option", "tensor_ops", v)?,
        None => false,
    };
    let model = ModelFile::parse(package)?;
    let precision = MetalPrecision::from_precision(options.precision);
    let mut packed_weights = pack_weights(&model, package, precision)?;
    let context = MetalContext::open(options.device_id)?;
    if use_tensor_ops && !context.supports_tensor_ops() {
        return Err(InferError::InvalidArgument(format!(
            "Metal 4 MPP TensorOps requested on '{}', but Metal4={}/library unavailable",
            context.info.device_name, context.info.supports_metal4
        )));
    }
    let weights_buf = context.new_private_buffer_with_data(&packed_weights.bytes)?;
    // Free the CPU copy once uploaded to GPU private memory; only offset tables remain needed.
    packed_weights.bytes = Vec::new();
    let alignment = model.padded(GateShape { n: 1, h: 1, w: 1 }).h;
    Ok(Box::new(MetalGaterv3Session {
        context,
        model,
        packed_weights,
        weights_buf,
        precision,
        use_tensor_ops,
        alignment,
        active: None,
        active_pipelines: Vec::new(),
        arena: None,
        scratch: None,
        io_in: None,
        io_out: None,
        tiler: MetalTiler::default(),
        setup_ms: [0.0; 4],
    }))
}
