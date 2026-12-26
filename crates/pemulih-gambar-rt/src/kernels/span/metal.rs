//! Native Metal runtime for SPAN (FP32, Mixed, and FP16).
//!
//! Uses shared Winograd F(2x2, 3x3) 48-channel kernels (`winograd_48.metal`) for all
//! 19 48->48 3x3 convolutions (with fused SiLU and fused SPAN gate), fused 1x1 mix
//! addition for merged `conv_2 + conv_cat`, and fused `MetalTiler::run_fused` page I/O.

use std::time::Instant;

use half::f16;
use pemulih_gambar_common::binary::BinaryReader;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::schema::SPAN_CONFIG;
use pemulih_gambar_common::{ModelInfo, ModelPackage, Shape, TilingConstraints, TilingOptions};
use pemulih_gambar_metal::{
    Buffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLComputePipelineState,
    MetalContext, MetalError, ProtocolObject, Retained,
};

use super::memory::checked_shape;
use super::network::{CONV_1, CONV_CAT, Network, UPSAMPLER};
use super::{BLOCKS, FEATURES, SCALE};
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

#[derive(Clone, Copy)]
struct FilterOffsets {
    w: usize,
    b: usize,
    wino: i32,
}

struct PackedWeights {
    conv1: FilterOffsets,
    blocks: [[FilterOffsets; 3]; BLOCKS],
    conv2: FilterOffsets,
    mix_taps: [usize; 3],
    upsampler: FilterOffsets,
}

fn read_f32_slice(data: &[u8], byte_offset: usize, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let start = byte_offset + i * 4;
            f32::from_le_bytes(std::array::from_fn(|k| data[start + k]))
        })
        .collect()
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
                    "SPAN weights exceed the finite FP16 range".into(),
                ));
            }
            out.extend_from_slice(&h.to_le_bytes());
        }
    }
    Ok(start)
}

fn push_conv_bias(out: &mut Vec<u8>, values: &[f32], precision: MetalPrecision) -> Result<usize> {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    if precision == MetalPrecision::Fp16 {
        for &v in values {
            let h = f16::from_f32(v);
            if v.is_finite() && h.is_infinite() {
                return Err(InferError::InvalidArgument(
                    "SPAN biases exceed the finite FP16 range".into(),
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

fn push_wino48(
    out: &mut Vec<u8>,
    w_ohwi: &[f32],
    b_vals: &[f32],
    precision: MetalPrecision,
) -> Result<FilterOffsets> {
    const C: usize = FEATURES as usize;
    let wino = if precision == MetalPrecision::Fp32 {
        let mut f32_bytes = Vec::with_capacity(w_ohwi.len() * 4);
        for &v in w_ohwi {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        append_ohwi_winograd_f32(&f32_bytes, 0, C, C, out)?
    } else {
        let mut f16_bytes = Vec::with_capacity(w_ohwi.len() * 2);
        let mut ok = true;
        for &v in w_ohwi {
            let h = f16::from_f32(v);
            if v.is_finite() && h.is_infinite() {
                ok = false;
                break;
            }
            f16_bytes.extend_from_slice(&h.to_le_bytes());
        }
        if ok {
            append_ohwi_winograd_f16(&f16_bytes, 0, C, C, out)?.unwrap_or(-1)
        } else {
            -1
        }
    };
    let w = if wino >= 0 {
        0
    } else {
        push_conv_weights(out, w_ohwi, precision)?
    };
    let b = push_conv_bias(out, b_vals, precision)?;
    Ok(FilterOffsets { w, b, wino })
}

fn pack_weights(raw: &[u8], precision: MetalPrecision) -> Result<(Vec<u8>, PackedWeights)> {
    const C: usize = FEATURES as usize;
    let net = Network::source();
    let mut bytes = Vec::with_capacity(net.bytes);

    // conv_1: 3 -> 48 (3x3), pad cin 3 -> 8.
    let f1 = net.filters[CONV_1];
    let w1 = read_f32_slice(raw, f1.weight, f1.elements());
    let b1 = read_f32_slice(raw, f1.bias, f1.cout as usize);
    let mut w1_pad = vec![0.0f32; C * 9 * 8];
    for oc in 0..C {
        for tap in 0..9 {
            for ic in 0..3 {
                w1_pad[(oc * 9 + tap) * 8 + ic] = w1[(oc * 9 + tap) * 3 + ic];
            }
        }
    }
    let conv1 = FilterOffsets {
        w: push_conv_weights(&mut bytes, &w1_pad, precision)?,
        b: push_conv_bias(&mut bytes, &b1, precision)?,
        wino: -1,
    };

    // 6 SPAB blocks: 3x (48 -> 48, 3x3).
    let mut blocks = [[FilterOffsets {
        w: 0,
        b: 0,
        wino: -1,
    }; 3]; BLOCKS];
    for (bi, block) in blocks.iter_mut().enumerate() {
        for (li, slot) in block.iter_mut().enumerate() {
            let f = net.filters[CONV_1 + 1 + 3 * bi + li];
            let w_vals = read_f32_slice(raw, f.weight, f.elements());
            let b_vals = read_f32_slice(raw, f.bias, f.cout as usize);
            *slot = push_wino48(&mut bytes, &w_vals, &b_vals, precision)?;
        }
    }

    // Merged conv_2 + conv_cat: [cout=48, tap=12, cin=48].
    let (merged_w, merged_b) = net.merge_conv_cat(raw);
    let mut w2_3x3 = Vec::with_capacity(C * 9 * C);
    let mut taps = [
        vec![0.0f32; C * C],
        vec![0.0f32; C * C],
        vec![0.0f32; C * C],
    ];
    for oc in 0..C {
        let base = oc * 12 * C;
        w2_3x3.extend_from_slice(&merged_w[base..base + 9 * C]);
        for s in 0..3 {
            let src = &merged_w[base + (9 + s) * C..base + (10 + s) * C];
            taps[s][oc * C..(oc + 1) * C].copy_from_slice(src);
        }
    }
    let conv2 = push_wino48(&mut bytes, &w2_3x3, &merged_b, precision)?;
    let mix_taps = [
        push_conv_weights(&mut bytes, &taps[0], precision)?,
        push_conv_weights(&mut bytes, &taps[1], precision)?,
        push_conv_weights(&mut bytes, &taps[2], precision)?,
    ];

    // upsampler: 48 -> 12 (3x3), pad cout 12 -> 16, transform to Winograd F(2x2, 3x3).
    let fu = net.filters[UPSAMPLER];
    let wu = read_f32_slice(raw, fu.weight, fu.elements());
    let mut bu = read_f32_slice(raw, fu.bias, fu.cout as usize);
    let mut wu_pad = vec![0.0f32; 16 * 9 * C];
    wu_pad[..12 * 9 * C].copy_from_slice(&wu);
    bu.resize(16, 0.0);
    let up_wino = if precision == MetalPrecision::Fp32 {
        let mut f32_bytes = Vec::with_capacity(wu_pad.len() * 4);
        for &v in &wu_pad {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        append_ohwi_winograd_f32(&f32_bytes, 0, C, 16, &mut bytes)?
    } else {
        let mut f16_bytes = Vec::with_capacity(wu_pad.len() * 2);
        let mut ok = true;
        for &v in &wu_pad {
            let h = f16::from_f32(v);
            if v.is_finite() && h.is_infinite() {
                ok = false;
                break;
            }
            f16_bytes.extend_from_slice(&h.to_le_bytes());
        }
        if ok {
            append_ohwi_winograd_f16(&f16_bytes, 0, C, 16, &mut bytes)?.unwrap_or(-1)
        } else {
            -1
        }
    };
    let upsampler = FilterOffsets {
        w: if up_wino >= 0 {
            0
        } else {
            push_conv_weights(&mut bytes, &wu_pad, precision)?
        },
        b: push_conv_bias(&mut bytes, &bu, precision)?,
        wino: up_wino,
    };

    let _ = CONV_CAT;
    Ok((
        bytes,
        PackedWeights {
            conv1,
            blocks,
            conv2,
            mix_taps,
            upsampler,
        },
    ))
}

#[derive(Clone, Copy)]
enum OpMode {
    Standard,
    PackRgb,
    ShuffleRgb,
}

struct DispatchOp {
    kernel: &'static str,
    mode: OpMode,
    push: Push,
    groups: usize,
    threads: [usize; 3],
}

struct CompiledGraph {
    n: i32,
    h: i32,
    w: i32,
    ops: Vec<DispatchOp>,
    arena_bytes: usize,
}

fn wino48_groups(n: i32, h: i32, w: i32) -> usize {
    let tx = ((w + 1) / 2 + 3) / 4;
    let ty = ((h + 1) / 2 + 3) / 4;
    (n * tx * ty) as usize
}

fn build_graph(
    p: &PackedWeights,
    precision: MetalPrecision,
    use_tensor_ops: bool,
    n: i32,
    h: i32,
    w: i32,
) -> Result<CompiledGraph> {
    let elem_bytes = precision.element_bytes();
    let align_elems = (16 / elem_bytes).max(1);
    let pixels = (n as usize) * (h as usize) * (w as usize);
    let mixed = precision.mixed_flag();

    let mut arena_elems = 0usize;
    let mut alloc = |ch: i32| -> Result<i32> {
        let off = arena_elems;
        let elems = pixels
            .checked_mul(ch as usize)
            .ok_or_else(|| InferError::OutOfMemory("SPAN Metal arena overflow".into()))?;
        arena_elems += elems.div_ceil(align_elems) * align_elems;
        narrow(off, "SPAN Metal tensor offset")
    };

    let pad = alloc(8)?;
    let first = alloc(FEATURES)?;
    let saved = alloc(FEATURES)?;
    let state_a = alloc(FEATURES)?;
    let state_b = alloc(FEATURES)?;
    let hidden = alloc(FEATURES)?;
    let tmp = alloc(FEATURES)?;

    let mut ops = Vec::with_capacity(28);
    let wino_groups = wino48_groups(n, h, w);
    let (wino_kernel, wino_threads) = match (precision, use_tensor_ops) {
        (MetalPrecision::Fp32, _) => ("smosr_winograd48_f32", 192),
        (MetalPrecision::Mixed, true) => ("span_mpp_winograd48_mixed", 128),
        (MetalPrecision::Fp16, true) => ("span_mpp_winograd48_f16", 128),
        (MetalPrecision::Mixed, false) => ("smosr_winograd48_mixed", 192),
        (MetalPrecision::Fp16, false) => ("smosr_winograd48_f16", 192),
    };

    let push_direct = |ops: &mut Vec<DispatchOp>,
                       x_off: i32,
                       x_c: i32,
                       out_off: i32,
                       cout: i32,
                       f: FilterOffsets| {
        let mut push = Push {
            output_offset: out_off,
            output_channels: cout,
            h,
            w,
            batch: n,
            input_h: h,
            input_w: w,
            kernel_size: 3,
            mixed,
            ..Push::default()
        };
        push.offsets[0] = x_off;
        push.channels[0] = x_c;
        push.weights[0] = f.w as i32;
        push.weights[1] = f.b as i32;
        let (kernel, bn, bm, threads) = match (precision, cout) {
            (MetalPrecision::Fp32, c) if c <= 32 => ("gaterv3_conv3_sg_f32_n32", 32, 64, 64),
            (MetalPrecision::Fp32, c) if c >= 128 => ("gaterv3_conv3_sg_f32_n128", 128, 64, 256),
            (MetalPrecision::Fp32, _) => ("gaterv3_conv3_sg_f32_n64", 64, 64, 128),
            (MetalPrecision::Mixed, c) if c <= 32 => ("gaterv3_conv3_sg_n32_mixed", 32, 128, 128),
            (MetalPrecision::Mixed, _) => ("gaterv3_conv3_sg_mixed", 64, 64, 128),
            (MetalPrecision::Fp16, c) if c <= 32 => ("gaterv3_conv3_sg_n32_f16", 32, 128, 128),
            (MetalPrecision::Fp16, _) => ("gaterv3_conv3_sg_f16", 64, 64, 128),
        };
        let groups = (cout as usize).div_ceil(bn) * pixels.div_ceil(bm);
        ops.push(DispatchOp {
            kernel,
            mode: OpMode::Standard,
            push,
            groups,
            threads: [threads, 1, 1],
        });
    };

    let push_48 = |ops: &mut Vec<DispatchOp>,
                   x_off: i32,
                   skip_off: i32,
                   out_off: i32,
                   f: FilterOffsets,
                   scratch: i32| {
        if f.wino >= 0 {
            ops.push(DispatchOp {
                kernel: wino_kernel,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [x_off, skip_off, -1, -1],
                    channels: [FEATURES, FEATURES, 0, 0],
                    weights: [f.wino, f.b as i32, 0, 0],
                    output_offset: out_off,
                    output_channels: FEATURES,
                    h,
                    w,
                    batch: n,
                    kernel_size: 3,
                    mixed,
                    scratch,
                    ..Push::default()
                },
                groups: wino_groups,
                threads: [wino_threads, 1, 1],
            });
        } else {
            push_direct(ops, x_off, FEATURES, out_off, FEATURES, f);
        }
    };

    // PackRgb
    ops.push(DispatchOp {
        kernel: if precision == MetalPrecision::Fp32 {
            "span_pack_rgb_f32"
        } else {
            "span_pack_rgb_f16"
        },
        mode: OpMode::PackRgb,
        push: Push {
            offsets: [0, -1, -1, -1],
            channels: [3, 0, 0, 0],
            output_offset: pad,
            output_channels: 8,
            h,
            w,
            batch: n,
            mixed,
            ..Push::default()
        },
        groups: pixels.div_ceil(64),
        threads: [64, 1, 1],
    });

    // conv_1: 8 -> 48 -> first
    push_direct(&mut ops, pad, 8, first, FEATURES, p.conv1);

    // 6 SPAB blocks
    let mut state = first;
    for (bi, bf) in p.blocks.iter().enumerate() {
        let next_state = if bi == 0 {
            saved
        } else if state == state_a {
            state_b
        } else {
            state_a
        };
        push_48(&mut ops, state, -1, hidden, bf[0], 1); // c1 + SiLU
        push_48(&mut ops, hidden, -1, tmp, bf[1], 1); // c2 + SiLU
        push_48(&mut ops, tmp, state, next_state, bf[2], 2); // c3 + SPAN gate
        state = next_state;
    }

    // Merged conv_2 (3x3 -> tmp) + fused 1x1 mix (first, saved, hidden)
    push_48(&mut ops, state, -1, tmp, p.conv2, 0);
    ops.push(DispatchOp {
        kernel: if precision == MetalPrecision::Fp32 {
            "span_mix_add48_f32"
        } else {
            "span_mix_add48_f16"
        },
        mode: OpMode::Standard,
        push: Push {
            offsets: [first, saved, hidden, -1],
            channels: [FEATURES, FEATURES, FEATURES, 0],
            weights: [
                p.mix_taps[0] as i32,
                p.mix_taps[1] as i32,
                p.mix_taps[2] as i32,
                0,
            ],
            output_offset: tmp,
            output_channels: FEATURES,
            h,
            w,
            batch: n,
            mixed,
            ..Push::default()
        },
        groups: pixels.div_ceil(16),
        threads: [192, 1, 1],
    });

    // upsampler: 48 -> 16 (12 used) -> state_b (Winograd F(2x2, 3x3))
    if p.upsampler.wino >= 0 {
        let up_kernel = match precision {
            MetalPrecision::Fp32 => "span_winograd_up_f32",
            MetalPrecision::Mixed => "span_winograd_up_mixed",
            MetalPrecision::Fp16 => "span_winograd_up_f16",
        };
        ops.push(DispatchOp {
            kernel: up_kernel,
            mode: OpMode::Standard,
            push: Push {
                offsets: [tmp, -1, -1, -1],
                channels: [FEATURES, 0, 0, 0],
                weights: [p.upsampler.wino, p.upsampler.b as i32, 0, 0],
                output_offset: state_b,
                output_channels: 16,
                h,
                w,
                batch: n,
                kernel_size: 3,
                mixed,
                ..Push::default()
            },
            groups: wino_groups,
            threads: [64, 1, 1],
        });
    } else {
        push_direct(&mut ops, tmp, FEATURES, state_b, 16, p.upsampler);
    }

    // ShuffleRgb: [N, h, w, 16] -> 2x RGB
    let out_h = h * SCALE;
    let out_w = w * SCALE;
    let out_elems = (n as usize) * 3 * (out_h as usize) * (out_w as usize);
    ops.push(DispatchOp {
        kernel: if precision == MetalPrecision::Fp32 {
            "span_shuffle_rgb_f32"
        } else {
            "span_shuffle_rgb_f16"
        },
        mode: OpMode::ShuffleRgb,
        push: Push {
            offsets: [state_b, -1, -1, -1],
            channels: [16, 0, 0, 0],
            output_offset: 0,
            output_channels: 3,
            h: out_h,
            w: out_w,
            batch: n,
            input_h: h,
            input_w: w,
            mixed,
            ..Push::default()
        },
        groups: out_elems.div_ceil(64),
        threads: [64, 1, 1],
    });

    Ok(CompiledGraph {
        n,
        h,
        w,
        ops,
        arena_bytes: arena_elems * elem_bytes,
    })
}

struct GraphBuffers<'a> {
    arena: &'a Buffer,
    weights: &'a Buffer,
    input: &'a Buffer,
    output: &'a Buffer,
    input_offset: usize,
    output_offset: usize,
    tiled: Option<TiledIo<'a>>,
    pack_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
    shuffle_copy_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
    shuffle_planar_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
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
                        bufs.output.raw(),
                    ],
                    &push,
                    [op.groups.max(1), 1, 1],
                    op.threads,
                );
            },
            OpMode::PackRgb => {
                if let (Some(tiled), Some(pack_pipe)) = (bufs.tiled, bufs.pack_tiled) {
                    push.more[0] = tiled.extract_record;
                    unsafe {
                        MetalContext::dispatch_with_bytes(
                            encoder,
                            pack_pipe,
                            &[
                                bufs.arena.raw(),
                                bufs.weights.raw(),
                                tiled.arena.raw(),
                                tiled.args.raw(),
                            ],
                            &push,
                            [op.groups.max(1), 1, 1],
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
                        [op.groups.max(1), 1, 1],
                        op.threads,
                    );
                }
            }
            OpMode::ShuffleRgb => {
                if let Some(tiled) = bufs.tiled {
                    push.more[0] = tiled.extract_record;
                    let pixels = (push.batch * push.h * push.w) as usize;
                    let groups = pixels.div_ceil(64);
                    if tiled.skip_copy
                        && let Some(copy_pipe) = bufs.shuffle_copy_tiled
                    {
                        push.scratch = 0;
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
                                [groups.max(1), 1, 1],
                                [64, 1, 1],
                            );
                        }
                        continue;
                    }
                    if let Some(planar_pipe) = bufs.shuffle_planar_tiled {
                        push.scratch = 1;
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
                                [groups.max(1), 1, 1],
                                [64, 1, 1],
                            );
                        }
                        continue;
                    }
                }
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
                        [op.groups.max(1), 1, 1],
                        op.threads,
                    );
                }
            }
        }
    }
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

pub(in crate::kernels) struct MetalSpanSession {
    context: MetalContext,
    weights: PackedWeights,
    weights_buf: Buffer,
    precision: MetalPrecision,
    use_tensor_ops: bool,
    active: Option<CompiledGraph>,
    active_pipelines: Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    arena: Option<Buffer>,
    io_in: Option<Buffer>,
    io_out: Option<Buffer>,
    tiler: MetalTiler,
    setup_ms: [f64; 4],
}

impl MetalSpanSession {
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
        let in_bytes = (n as usize) * 3 * (h as usize) * (w as usize) * 4;
        let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
        ensure_buffer(&self.context, &mut self.io_in, in_bytes)?;
        ensure_buffer(&self.context, &mut self.io_out, out_bytes)?;
        self.active = Some(graph);
        self.active_pipelines = pipelines;
        self.setup_ms[0] = start.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
}

impl KernelSession for MetalSpanSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "span",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 1,
            minimum: 1,
            internal_border: 0,
            fixed_spatial_through: 0,
        }
    }

    fn tensors(&self) -> IoDesc {
        rgb_io(Shape::nchw(0, 3, 0, 0), 0)
    }

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        let dims = checked_shape(shape)?;
        let in_bytes = (dims.n as u64) * 3 * (dims.h as u64) * (dims.w as u64) * 4;
        let out_h = (dims.h * SCALE) as u32;
        let out_w = (dims.w * SCALE) as u32;
        let out_bytes = in_bytes * (SCALE as u64) * (SCALE as u64);
        Ok(IoDesc {
            input: TensorDesc {
                name: "input",
                shape,
                dtype: Dtype::Float32,
                bytes: in_bytes,
            },
            output: TensorDesc {
                name: "output",
                shape: Shape::nchw(dims.n as u32, 3, out_h, out_w),
                dtype: Dtype::Float32,
                bytes: out_bytes,
            },
        })
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let dims = checked_shape(shape)?;
        let graph = build_graph(
            &self.weights,
            self.precision,
            self.use_tensor_ops,
            dims.n,
            dims.h,
            dims.w,
        )?;
        let in_bytes = (dims.n as u64) * 3 * (dims.h as u64) * (dims.w as u64) * 4;
        let out_bytes = in_bytes * (SCALE as u64) * (SCALE as u64);
        let vram = self.context.vram_info();
        Ok(MemoryInfo {
            buffer_bytes: [
                self.weights_buf.len() as u64,
                graph.arena_bytes as u64,
                0,
                in_bytes + out_bytes,
            ],
            device_free: vram.free_bytes,
            device_total: vram.total_bytes,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        let dims = checked_shape(shape)?;
        self.prepare_internal(dims.n, dims.h, dims.w)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let dims = checked_shape(shape)?;
        self.prepare_internal(dims.n, dims.h, dims.w)?;
        let in_bytes = (dims.n as usize) * 3 * (dims.h as usize) * (dims.w as usize) * 4;
        let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
        self.io_in.as_mut().expect("prepared").contents_mut()[..in_bytes]
            .copy_from_slice(&input[..in_bytes]);

        let arena = self.arena.as_ref().expect("prepared");
        let io_in = self.io_in.as_ref().expect("prepared");
        let io_out = self.io_out.as_ref().expect("prepared");
        let graph = self.active.as_ref().expect("prepared");
        let pipelines = &self.active_pipelines;
        let weights_buf = &self.weights_buf;

        self.context.submit_and_wait(|cmd| {
            let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
                MetalError::Runtime("Failed to create Metal compute encoder for SPAN".into())
            })?;
            encode_graph(
                &encoder,
                pipelines,
                GraphBuffers {
                    arena,
                    weights: weights_buf,
                    input: io_in,
                    output: io_out,
                    input_offset: 0,
                    output_offset: 0,
                    tiled: None,
                    pack_tiled: None,
                    shuffle_copy_tiled: None,
                    shuffle_planar_tiled: None,
                },
                graph,
            );
            encoder.endEncoding();
            Ok(())
        })?;

        output[..out_bytes].copy_from_slice(&io_out.contents()[..out_bytes]);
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

        for group in &plan.plan.groups {
            if model_batches
                .iter()
                .any(|m: &MetalModelBatch| m.shape == group.shape)
            {
                continue;
            }
            let dims = checked_shape(group.shape)?;
            let graph = build_graph(
            &self.weights,
            self.precision,
            self.use_tensor_ops,
            dims.n,
            dims.h,
            dims.w,
        )?;
            let mut pipes = Vec::with_capacity(graph.ops.len());
            for op in &graph.ops {
                pipes.push(Retained::from(self.context.pipeline(op.kernel)?));
            }
            let in_bytes = (dims.n as usize) * 3 * (dims.h as usize) * (dims.w as usize) * 4;
            let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
            let output_offset = in_bytes.div_ceil(256) * 256;
            let io_buf = if options.overlap == 0 && !plan.raw && plan.grid.context == 0 {
                self.context.new_private_buffer(16)?
            } else {
                self.context.new_private_buffer(output_offset + out_bytes)?
            };
            max_arena = max_arena.max(graph.arena_bytes);
            model_batches.push(MetalModelBatch {
                shape: group.shape,
                input_offset: 0,
                output_offset: output_offset as u64,
                tile_h: dims.h,
                tile_w: dims.w,
            });
            io_buffers.push(io_buf);
            graphs.push(graph);
            graph_pipelines.push(pipes);
        }

        ensure_private_buffer(&self.context, &mut self.arena, max_arena)?;
        let arena = self.arena.as_ref().expect("allocated above");
        let weights_buf = &self.weights_buf;
        let io_refs: Vec<&Buffer> = io_buffers.iter().collect();

        let (pack_name, copy_name, planar_name) = if self.precision == MetalPrecision::Fp32 {
            (
                "span_pack_tiled_f32",
                "span_shuffle_copy_tiled_f32",
                "span_shuffle_planar_tiled_f32",
            )
        } else {
            (
                "span_pack_tiled_f16",
                "span_shuffle_copy_tiled_f16",
                "span_shuffle_planar_tiled_f16",
            )
        };
        let pack_tiled = Retained::from(self.context.pipeline(pack_name)?);
        let shuffle_copy_tiled = Retained::from(self.context.pipeline(copy_name)?);
        let shuffle_planar_tiled = Retained::from(self.context.pipeline(planar_name)?);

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
                                            io_buffers[model_idx].raw(),
                                        ],
                                        &push,
                                        [op.groups.max(1), 1, 1],
                                        op.threads,
                                    );
                                },
                                OpMode::PackRgb => {
                                    push.more[0] = tiled.extract_record;
                                    unsafe {
                                        MetalContext::dispatch_with_bytes(
                                            &enc,
                                            &pack_tiled,
                                            &[
                                                arena.raw(),
                                                weights_buf.raw(),
                                                tiled.arena.raw(),
                                                tiled.args.raw(),
                                            ],
                                            &push,
                                            [op.groups.max(1), 1, 1],
                                            op.threads,
                                        );
                                    }
                                }
                                OpMode::ShuffleRgb => {
                                    push.more[0] = tiled.extract_record;
                                    let pixels = (push.batch * push.h * push.w) as usize;
                                    let groups = pixels.div_ceil(64);
                                    if tiled.skip_copy {
                                        push.scratch = 0;
                                        unsafe {
                                            MetalContext::dispatch_with_bytes(
                                                &enc,
                                                &shuffle_copy_tiled,
                                                &[
                                                    arena.raw(),
                                                    weights_buf.raw(),
                                                    tiled.arena.raw(),
                                                    tiled.args.raw(),
                                                ],
                                                &push,
                                                [groups.max(1), 1, 1],
                                                [64, 1, 1],
                                            );
                                        }
                                    } else {
                                        push.scratch = 1;
                                        push.output_offset = (batch.output_offset / 4) as i32;
                                        unsafe {
                                            enc.setBuffer_offset_atIndex(
                                                Some(tiled.args.raw()),
                                                0,
                                                5,
                                            );
                                            MetalContext::dispatch_with_bytes(
                                                &enc,
                                                &shuffle_planar_tiled,
                                                &[
                                                    arena.raw(),
                                                    weights_buf.raw(),
                                                    tiled.arena.raw(),
                                                    io_buffers[model_idx].raw(),
                                                ],
                                                &push,
                                                [groups.max(1), 1, 1],
                                                [64, 1, 1],
                                            );
                                        }
                                    }
                                }
                            }
                            enc.endEncoding();
                            Ok(())
                        })?;
                        total_ms += ms;
                        let key = if op.kernel.contains("winograd48") {
                            format!("{} scratch={}", op.kernel, op.push.scratch)
                        } else if op.kernel.contains("conv") {
                            format!(
                                "{} {}->{} k={}",
                                op.kernel,
                                op.push.channels[0],
                                op.push.output_channels,
                                op.push.kernel_size
                            )
                        } else {
                            op.kernel.to_string()
                        };
                        let e = by_key.entry(key).or_insert((0, 0.0));
                        e.0 += 1;
                        e.1 += ms;
                    }
                    let mb = |b: usize| b as f64 / (1024.0 * 1024.0);
                    let io_total: usize = io_buffers.iter().map(Buffer::len).sum();
                    eprintln!(
                        "=== SPAN memory ({:?}, ov={}) weights={:.1} MB arena={:.1} MB io={:.1} MB tiler={:.1} MB allocated={:.1} MB ===",
                        self.precision,
                        options.overlap,
                        mb(weights_buf.len()),
                        mb(arena.len()),
                        mb(io_total),
                        mb(tiled.arena.len() + tiled.args.len()),
                        mb(ctx.current_allocated_size() as usize),
                    );
                    eprintln!(
                        "=== SPAN profile ({:?}, {}x{}x{}) total_gpu={total_ms:.2} ms ===",
                        self.precision, batch.shape.dimensions[0], batch.tile_h, batch.tile_w
                    );
                    let mut rows: Vec<_> = by_key.into_iter().collect();
                    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
                    for (k, (cnt, ms)) in rows {
                        eprintln!(
                            "  {k:44} {cnt:3} ops {ms:7.3} ms ({:5.1}%)",
                            100.0 * ms / total_ms
                        );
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
                        input_offset: batch.input_offset as usize,
                        output_offset: batch.output_offset as usize,
                        tiled: Some(tiled),
                        pack_tiled: Some(&pack_tiled),
                        shuffle_copy_tiled: Some(&shuffle_copy_tiled),
                        shuffle_planar_tiled: Some(&shuffle_planar_tiled),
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
                self.arena.as_ref().map_or(0, |b| b.len() as u64),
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
            "{} (Metal, {:?}, Apple{:?}, Metal4={}{})",
            self.context.info.device_name,
            self.precision,
            self.context.info.apple_family,
            self.context.info.supports_metal4,
            if self.use_tensor_ops {
                ", tensor_ops=1"
            } else {
                ""
            }
        )
    }
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    let mut arch = BinaryReader::new(package.section(1));
    let mut supported = package.schema == 1;
    for expected in SPAN_CONFIG {
        supported &= arch.read_u32()? == expected;
    }
    let raw = package.section(3);
    if !supported
        || !arch.is_empty()
        || !package.section(2).is_empty()
        || package.section(4).len() != 32
        || raw.len() != Network::source().bytes
    {
        return Err(InferError::InvalidArgument(
            "Unsupported SPAN architecture or invalid weights".into(),
        ));
    }
    let precision = MetalPrecision::from_precision(options.precision);
    let use_tensor_ops = parse_tensor_ops(options)?;
    let (packed, weights) = pack_weights(raw, precision)?;
    let context = MetalContext::open(options.device_id)?;
    check_tensor_ops(&context, use_tensor_ops)?;
    let weights_buf = context.new_private_buffer_with_data(&packed)?;
    Ok(Box::new(MetalSpanSession {
        context,
        weights,
        weights_buf,
        precision,
        use_tensor_ops,
        active: None,
        active_pipelines: Vec::new(),
        arena: None,
        io_in: None,
        io_out: None,
        tiler: MetalTiler::default(),
        setup_ms: [0.0; 4],
    }))
}
