//! Native Metal runtime for MoESR (FP32, Mixed, and FP16).
//!
//! Uses general Winograd F(2x2, 3x3) (`moesr_winograd_k32` / `moesr_winograd_k16`,
//! 10.5 KB TG mem sweet spot, `tg.y` over output-channel blocks of 32), fused
//! `InputConvNorm`, `GateFused` (sq 3x3 + row 1x11 + col 11x1), `Norm` (Mish + res +
//! LayerNorm / LeakyUnshuffle / LeakyShuffle), and `MetalTiler::run_fused` page I/O.

use std::time::Instant;

use half::f16;
use pemulih_gambar_common::binary::BinaryReader;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelFamily, ModelInfo, ModelPackage, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_metal::{
    Buffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLComputePipelineState, MetalContext, MetalError, ProtocolObject, Retained,
};

use super::memory::checked_shape;
use super::network::{Block, Filter, Network};
use super::{CHANNELS, CONFIGURATION, FULL_HIDDEN, REDUCED_HIDDEN, SCALE};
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

const FULL_PLAIN: usize = FULL_HIDDEN - 24;
const FULL_PLAIN_PAD: usize = FULL_PLAIN.div_ceil(8) * 8; // 152
const FULL_GATE_CH: i32 = (FULL_PLAIN_PAD + 24) as i32; // 176
// For FP16/Mixed, pad full project Cin 176->192 so it hits branchless KT=32 (10.5 KB TG mem).
const FULL_GATE_STRIDE_F16: i32 = 192;

const REDUCED_PLAIN: usize = REDUCED_HIDDEN - 24; // 72
const REDUCED_GATE_CH: i32 = (REDUCED_PLAIN + 24) as i32; // 96

const NORM_MISH_RESIDUAL_PAIR: i32 = 0;
const NORM_MISH_RESIDUAL_ONLY: i32 = 1;
const NORM_REDUCE_PAIR: i32 = 2;
const NORM_SHUFFLE_RESIDUAL_PAIR: i32 = 3;
const NORM_SHUFFLE_RESIDUAL_LAST: i32 = 4;

#[derive(Clone, Copy)]
struct ConvOffsets {
    cin: i32,
    cout: i32,
    wino: i32,
    b: usize,
}

#[derive(Clone, Copy)]
struct BlockOffsets {
    norm_w: usize,
    norm_b: usize,
    expand: ConvOffsets,
    dw_w: usize,
    dw_b: usize,
    project: ConvOffsets,
    gamma: usize,
}

struct GroupOffsets {
    full: Vec<BlockOffsets>,
    down: ConvOffsets,
    reduced: Vec<BlockOffsets>,
    up: ConvOffsets,
}

struct PackedWeights {
    first_w: usize,
    first_b: usize,
    groups: Vec<GroupOffsets>,
    last: ConvOffsets,
}

fn validate_package(package: &ModelPackage, expected_bytes: usize) -> Result<()> {
    if package.family != ModelFamily::MoESR || package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported MoESR model payload version".into(),
        ));
    }
    let mut reader = BinaryReader::new(package.section(1));
    for &expected in &CONFIGURATION {
        if reader.read_u32()? != expected {
            return Err(InferError::InvalidArgument(
                "Unsupported MoESR architecture".into(),
            ));
        }
    }
    if reader.remaining_len() != 0
        || !package.section(2).is_empty()
        || package.section(4).len() != 32
        || package.section(3).len() != expected_bytes
    {
        return Err(InferError::InvalidArgument(
            "Invalid MoESR metadata or weights".into(),
        ));
    }
    Ok(())
}

fn read_f32_slice(data: &[u8], byte_offset: usize, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let start = byte_offset + i * 4;
            f32::from_le_bytes(std::array::from_fn(|k| data[start + k]))
        })
        .collect()
}

fn read_f16_as_f32(data: &[u8], byte_offset: usize, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let start = byte_offset + i * 2;
            f16::from_le_bytes([data[start], data[start + 1]]).to_f32()
        })
        .collect()
}

fn push_f32_slice(out: &mut Vec<u8>, values: &[f32]) -> usize {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    start
}

fn push_conv_weights(out: &mut Vec<u8>, values: &[f32], precision: MetalPrecision) -> usize {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    if precision == MetalPrecision::Fp32 {
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    } else {
        for &v in values {
            out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
    }
    start
}

fn push_conv_bias(out: &mut Vec<u8>, values: &[f32], precision: MetalPrecision) -> Result<usize> {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    if precision == MetalPrecision::Fp16 {
        for &v in values {
            let h = f16::from_f32(v);
            if v.is_finite() && h.is_infinite() {
                return Err(InferError::InvalidArgument(
                    "MoESR biases exceed the finite FP16 range".into(),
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

fn pack_wino_ohwi(
    out: &mut Vec<u8>,
    ohwi: &[f32],
    bias: &[f32],
    cin: usize,
    cout: usize,
    precision: MetalPrecision,
) -> Result<ConvOffsets> {
    let wino = if precision == MetalPrecision::Fp32 {
        let mut raw = Vec::with_capacity(ohwi.len() * 4);
        for &v in ohwi {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        append_ohwi_winograd_f32(&raw, 0, cin, cout, out)?
    } else {
        let mut raw = Vec::with_capacity(ohwi.len() * 2);
        for &v in ohwi {
            let h = f16::from_f32(v);
            if v.is_finite() && h.is_infinite() {
                return Err(InferError::Unimplemented(
                    "MoESR Metal Winograd weights overflowed finite FP16",
                ));
            }
            raw.extend_from_slice(&h.to_le_bytes());
        }
        append_ohwi_winograd_f16(&raw, 0, cin, cout, out)?.ok_or(InferError::Unimplemented(
            "MoESR Metal Winograd weights overflowed finite FP16",
        ))?
    };
    let b = push_conv_bias(out, bias, precision)?;
    Ok(ConvOffsets {
        cin: cin as i32,
        cout: cout as i32,
        wino,
        b,
    })
}

fn pack_dense_filter(
    out: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    cin: usize,
    cout: usize,
    precision: MetalPrecision,
) -> Result<ConvOffsets> {
    let w = read_f16_as_f32(raw, f.weight, cout * 9 * cin);
    let b = read_f32_slice(raw, f.bias, cout);
    pack_wino_ohwi(out, &w, &b, cin, cout, precision)
}

fn pack_block(
    out: &mut Vec<u8>,
    raw: &[u8],
    b: &Block,
    hidden: usize,
    precision: MetalPrecision,
) -> Result<BlockOffsets> {
    let norm_w = push_f32_slice(out, &read_f32_slice(raw, b.norm_weight, CHANNELS));
    let norm_b = push_f32_slice(out, &read_f32_slice(raw, b.norm_bias, CHANNELS));

    let plain = hidden - 24;
    let plain_pad = plain.div_ceil(8) * 8;
    let exp_cout = 2 * (plain_pad + 24);
    let row_elems = 9 * CHANNELS;
    let src_exp_w = read_f16_as_f32(raw, b.expand.weight, 2 * hidden * row_elems);
    let src_exp_b = read_f32_slice(raw, b.expand.bias, 2 * hidden);
    let mut dst_exp_w = vec![0.0f32; exp_cout * row_elems];
    let mut dst_exp_b = vec![0.0f32; exp_cout];

    for o in 0..(2 * hidden) {
        let is_val = o >= hidden;
        let k = if is_val { o - hidden } else { o };
        let dst_o = if k < plain {
            (k / 4) * 8 + if is_val { 4 } else { 0 } + (k % 4)
        } else {
            2 * plain_pad + if is_val { 24 } else { 0 } + (k - plain)
        };
        dst_exp_w[dst_o * row_elems..(dst_o + 1) * row_elems]
            .copy_from_slice(&src_exp_w[o * row_elems..(o + 1) * row_elems]);
        dst_exp_b[dst_o] = src_exp_b[o];
    }
    let expand = pack_wino_ohwi(out, &dst_exp_w, &dst_exp_b, CHANNELS, exp_cout, precision)?;

    let mut dw_w_vals = Vec::with_capacity(31 * 8);
    let mut dw_b_vals = Vec::with_capacity(24);
    for (filter, taps) in [(b.square, 9usize), (b.row, 11usize), (b.column, 11usize)] {
        let w = read_f32_slice(raw, filter.weight, 8 * taps);
        for tap in 0..taps {
            for c in 0..8 {
                dw_w_vals.push(w[c * taps + tap]);
            }
        }
        dw_b_vals.extend_from_slice(&read_f32_slice(raw, filter.bias, 8));
    }
    let dw_w = push_conv_weights(out, &dw_w_vals, precision);
    let dw_b = push_f32_slice(out, &dw_b_vals);

    let gate_cin = plain_pad + 24;
    let gate_cin_pad = if precision != MetalPrecision::Fp32 && gate_cin == 176 {
        192
    } else {
        gate_cin
    };
    let src_proj_w = read_f16_as_f32(raw, b.project.weight, CHANNELS * 9 * hidden);
    let mut dst_proj_w = vec![0.0f32; CHANNELS * 9 * gate_cin_pad];
    for oc in 0..CHANNELS {
        for tap in 0..9 {
            for ic in 0..hidden {
                let dst_ic = if ic < plain {
                    ic
                } else {
                    plain_pad + (ic - plain)
                };
                dst_proj_w[(oc * 9 + tap) * gate_cin_pad + dst_ic] =
                    src_proj_w[(oc * 9 + tap) * hidden + ic];
            }
        }
    }
    let proj_b = read_f32_slice(raw, b.project.bias, CHANNELS);
    let project = pack_wino_ohwi(out, &dst_proj_w, &proj_b, gate_cin_pad, CHANNELS, precision)?;
    let gamma = push_f32_slice(out, &read_f32_slice(raw, b.gamma, CHANNELS));

    Ok(BlockOffsets {
        norm_w,
        norm_b,
        expand,
        dw_w,
        dw_b,
        project,
        gamma,
    })
}

fn pack_weights(
    net: &Network,
    raw: &[u8],
    precision: MetalPrecision,
) -> Result<(Vec<u8>, PackedWeights)> {
    let mut bytes = Vec::with_capacity(net.bytes);

    let first_src = read_f16_as_f32(raw, net.first.weight, CHANNELS * 9 * 3);
    let mut first_reordered = vec![0.0f32; CHANNELS * 27];
    for o in 0..CHANNELS {
        for tap in 0..9 {
            for c in 0..3 {
                first_reordered[o * 27 + c * 9 + tap] = first_src[(o * 9 + tap) * 3 + c];
            }
        }
    }
    let first_w = push_f32_slice(&mut bytes, &first_reordered);
    let first_b = push_f32_slice(&mut bytes, &read_f32_slice(raw, net.first.bias, CHANNELS));

    let mut groups = Vec::with_capacity(net.groups.len());
    for g in &net.groups {
        let mut full = Vec::with_capacity(g.full.len());
        for b in &g.full {
            full.push(pack_block(&mut bytes, raw, b, FULL_HIDDEN, precision)?);
        }
        let down = pack_dense_filter(&mut bytes, raw, g.down, CHANNELS, CHANNELS / 4, precision)?;
        let mut reduced = Vec::with_capacity(g.reduced.len());
        for b in &g.reduced {
            reduced.push(pack_block(&mut bytes, raw, b, REDUCED_HIDDEN, precision)?);
        }
        let up = pack_dense_filter(&mut bytes, raw, g.up, CHANNELS, 4 * CHANNELS, precision)?;
        groups.push(GroupOffsets {
            full,
            down,
            reduced,
            up,
        });
    }
    let last = pack_dense_filter(
        &mut bytes,
        raw,
        net.last,
        CHANNELS,
        3 * (SCALE as usize) * (SCALE as usize),
        precision,
    )?;
    Ok((
        bytes,
        PackedWeights {
            first_w,
            first_b,
            groups,
            last,
        },
    ))
}

#[derive(Clone, Copy)]
enum OpMode {
    Standard,
    InputConvNorm,
    ShuffleOut,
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
}

fn wino_groups(n: i32, h: i32, w: i32, cout: i32) -> [usize; 3] {
    let tx = ((w + 1) / 2 + 3) / 4;
    let ty = ((h + 1) / 2 + 3) / 4;
    [(n * tx * ty) as usize, (cout as usize).div_ceil(32), 1]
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
    let ph = h + (h & 1);
    let pw = w + (w & 1);
    let ph2 = ph / 2;
    let pw2 = pw / 2;
    let full_px = (n as usize) * (ph as usize) * (pw as usize);
    let red_px = (n as usize) * (ph2 as usize) * (pw2 as usize);
    let mixed = precision.mixed_flag();
    let c = CHANNELS as i32;

    let mut arena_elems = 0usize;
    let mut alloc = |pixels: usize, ch: i32| -> Result<i32> {
        let off = arena_elems;
        let elems = pixels
            .checked_mul(ch as usize)
            .ok_or_else(|| InferError::OutOfMemory("MoESR Metal arena overflow".into()))?;
        arena_elems += elems.div_ceil(align_elems) * align_elems;
        narrow(off, "MoESR Metal tensor offset")
    };

    let init = alloc(full_px, c)?;
    let state_a = alloc(full_px, c)?;
    let state_b = alloc(full_px, c)?;
    let norm_buf = alloc(full_px, c)?;
    let exp_buf = alloc(full_px, 48)?; // branch-only [g_br(24), v_br(24)]; plain MishGate fused in Winograd!
    let full_gate_stride = if precision != MetalPrecision::Fp32 {
        FULL_GATE_STRIDE_F16
    } else {
        FULL_GATE_CH
    };
    let full_gate_pad = full_gate_stride - FULL_GATE_CH;
    let dw_buf = alloc(full_px, 24)?;
    let gate_buf = alloc(full_px, full_gate_stride)?;
    let proj_buf = alloc(full_px, c)?;
    let low_a = alloc(red_px, c)?;
    let low_b = alloc(red_px, c)?;
    let low_norm = alloc(red_px, c)?;
    let up_buf = alloc(red_px, 4 * c)?; // >= down[full_px, 16] = up[red_px, 256]

    let (in_k, norm_k, gate_k, mish_k, out_k) = if precision == MetalPrecision::Fp32 {
        (
            "moesr_input_conv_norm_f32",
            "moesr_norm_f32",
            "moesr_gate_fused_f32",
            "moesr_gate_mish_f32",
            "moesr_shuffle_out_f32",
        )
    } else {
        (
            "moesr_input_conv_norm_f16",
            "moesr_norm_f16",
            "moesr_gate_fused_f16",
            "moesr_gate_mish_f16",
            "moesr_shuffle_out_f16",
        )
    };

    let wino_kernel = |cin: i32| match (precision, use_tensor_ops) {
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

    let mut ops = Vec::with_capacity(p.groups.len() * 34 + 4);
    let push_wino_ex = |ops: &mut Vec<DispatchOp>,
                        x_off: i32,
                        y_off: i32,
                        out_off: i32,
                        eh: i32,
                        ew: i32,
                        scratch: i32,
                        gate_stride: i32,
                        cf: ConvOffsets| {
        ops.push(DispatchOp {
            kernel: wino_kernel(cf.cin),
            mode: OpMode::Standard,
            push: Push {
                offsets: [x_off, y_off, -1, -1],
                channels: [cf.cin, gate_stride, 0, 0],
                weights: [cf.wino, cf.b as i32, 0, 0],
                output_offset: out_off,
                output_channels: cf.cout,
                h: eh,
                w: ew,
                batch: n,
                kernel_size: 3,
                mixed,
                scratch,
                ..Push::default()
            },
            groups: wino_groups(n, eh, ew, cf.cout),
            threads: [128, 1, 1],
        });
    };
    let push_wino = |ops: &mut Vec<DispatchOp>,
                     x_off: i32,
                     out_off: i32,
                     eh: i32,
                     ew: i32,
                     cf: ConvOffsets| {
        push_wino_ex(ops, x_off, -1, out_off, eh, ew, 0, 0, cf);
    };

    // InputConvNorm: [N, 3, h, w] -> norm_buf + init
    ops.push(DispatchOp {
        kernel: in_k,
        mode: OpMode::InputConvNorm,
        push: Push {
            offsets: [0, -1, -1, init],
            channels: [3, 0, 0, 0],
            weights: [
                p.first_w as i32,
                p.first_b as i32,
                p.groups[0].full[0].norm_w as i32,
                p.groups[0].full[0].norm_b as i32,
            ],
            output_offset: norm_buf,
            output_channels: c,
            h: ph,
            w: pw,
            batch: n,
            input_h: h,
            input_w: w,
            mixed,
            ..Push::default()
        },
        groups: [full_px.div_ceil(64), 1, 1],
        threads: [64, 1, 1],
    });

    let full_norm_g = [full_px.div_ceil(16), 1, 1];
    let red_norm_g = [red_px.div_ceil(16), 1, 1];
    let full_gate_g = [(n * ((ph + 7) / 8) * ((pw + 15) / 16)) as usize, 1, 1];
    let red_gate_g = [(n * ((ph2 + 7) / 8) * ((pw2 + 15) / 16)) as usize, 1, 1];
    let mut x = init;

    for (gi, grp) in p.groups.iter().enumerate() {
        for (bi, b) in grp.full.iter().enumerate() {
            push_wino_ex(&mut ops, norm_buf, gate_buf, exp_buf, ph, pw, 1, full_gate_stride, b.expand);
            ops.push(DispatchOp {
                kernel: gate_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [exp_buf, -1, -1, -1],
                    channels: [48, 0, 0, 0],
                    weights: [b.dw_w as i32, b.dw_b as i32, 0, 0],
                    output_offset: dw_buf,
                    output_channels: 24,
                    h: ph,
                    w: pw,
                    batch: n,
                    channel_offset: 24,
                    mixed,
                    ..Push::default()
                },
                groups: full_gate_g,
                threads: [128, 1, 1],
            });
            ops.push(DispatchOp {
                kernel: mish_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [exp_buf, dw_buf, -1, -1],
                    channels: [48, 24, full_gate_pad, 0],
                    output_offset: gate_buf,
                    output_channels: full_gate_stride,
                    h: ph,
                    w: pw,
                    batch: n,
                    mixed,
                    ..Push::default()
                },
                groups: [full_px.div_ceil(8), 1, 1],
                threads: [64, 1, 1],
            });
            push_wino(&mut ops, gate_buf, proj_buf, ph, pw, b.project);

            let next_x = if x == state_a { state_b } else { state_a };
            if bi + 1 < grp.full.len() {
                let nb = &grp.full[bi + 1];
                ops.push(DispatchOp {
                    kernel: norm_k,
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [proj_buf, x, -1, next_x],
                        channels: [c, c, 0, 0],
                        weights: [b.gamma as i32, nb.norm_w as i32, nb.norm_b as i32, 0],
                        output_offset: norm_buf,
                        output_channels: c,
                        h: ph,
                        w: pw,
                        batch: n,
                        kind: NORM_MISH_RESIDUAL_PAIR,
                        mixed,
                        ..Push::default()
                    },
                    groups: full_norm_g,
                    threads: [64, 1, 1],
                });
            } else {
                ops.push(DispatchOp {
                    kernel: norm_k,
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [proj_buf, x, -1, -1],
                        channels: [c, c, 0, 0],
                        weights: [b.gamma as i32, 0, 0, 0],
                        output_offset: next_x,
                        output_channels: c,
                        h: ph,
                        w: pw,
                        batch: n,
                        kind: NORM_MISH_RESIDUAL_ONLY,
                        mixed,
                        ..Push::default()
                    },
                    groups: full_norm_g,
                    threads: [64, 1, 1],
                });
            }
            x = next_x;
        }

        let x_after_full = x;
        push_wino(&mut ops, x_after_full, up_buf, ph, pw, grp.down);
        let mut low = low_a;
        ops.push(DispatchOp {
            kernel: norm_k,
            mode: OpMode::Standard,
            push: Push {
                offsets: [up_buf, -1, -1, low],
                channels: [c / 4, 0, 0, 0],
                weights: [
                    0,
                    grp.reduced[0].norm_w as i32,
                    grp.reduced[0].norm_b as i32,
                    0,
                ],
                output_offset: low_norm,
                output_channels: c,
                h: ph2,
                w: pw2,
                batch: n,
                kind: NORM_REDUCE_PAIR,
                input_h: ph,
                input_w: pw,
                mixed,
                ..Push::default()
            },
            groups: red_norm_g,
            threads: [64, 1, 1],
        });

        for (bi, b) in grp.reduced.iter().enumerate() {
            push_wino_ex(&mut ops, low_norm, gate_buf, exp_buf, ph2, pw2, 1, 0, b.expand);
            ops.push(DispatchOp {
                kernel: gate_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [exp_buf, -1, -1, -1],
                    channels: [48, 0, 0, 0],
                    weights: [b.dw_w as i32, b.dw_b as i32, 0, 0],
                    output_offset: dw_buf,
                    output_channels: 24,
                    h: ph2,
                    w: pw2,
                    batch: n,
                    channel_offset: 24,
                    mixed,
                    ..Push::default()
                },
                groups: red_gate_g,
                threads: [128, 1, 1],
            });
            ops.push(DispatchOp {
                kernel: mish_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [exp_buf, dw_buf, -1, -1],
                    channels: [48, 24, 0, 0],
                    output_offset: gate_buf,
                    output_channels: REDUCED_GATE_CH,
                    h: ph2,
                    w: pw2,
                    batch: n,
                    mixed,
                    ..Push::default()
                },
                groups: [red_px.div_ceil(8), 1, 1],
                threads: [64, 1, 1],
            });
            push_wino(&mut ops, gate_buf, proj_buf, ph2, pw2, b.project);

            let next_low = if low == low_a { low_b } else { low_a };
            if bi + 1 < grp.reduced.len() {
                let nb = &grp.reduced[bi + 1];
                ops.push(DispatchOp {
                    kernel: norm_k,
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [proj_buf, low, -1, next_low],
                        channels: [c, c, 0, 0],
                        weights: [b.gamma as i32, nb.norm_w as i32, nb.norm_b as i32, 0],
                        output_offset: low_norm,
                        output_channels: c,
                        h: ph2,
                        w: pw2,
                        batch: n,
                        kind: NORM_MISH_RESIDUAL_PAIR,
                        mixed,
                        ..Push::default()
                    },
                    groups: red_norm_g,
                    threads: [64, 1, 1],
                });
            } else {
                ops.push(DispatchOp {
                    kernel: norm_k,
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [proj_buf, low, -1, -1],
                        channels: [c, c, 0, 0],
                        weights: [b.gamma as i32, 0, 0, 0],
                        output_offset: next_low,
                        output_channels: c,
                        h: ph2,
                        w: pw2,
                        batch: n,
                        kind: NORM_MISH_RESIDUAL_ONLY,
                        mixed,
                        ..Push::default()
                    },
                    groups: red_norm_g,
                    threads: [64, 1, 1],
                });
            }
            low = next_low;
        }

        push_wino(&mut ops, low, up_buf, ph2, pw2, grp.up);
        let next_x = if x_after_full == state_a {
            state_b
        } else {
            state_a
        };
        if gi + 1 < p.groups.len() {
            let ng = &p.groups[gi + 1];
            ops.push(DispatchOp {
                kernel: norm_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [up_buf, x_after_full, -1, next_x],
                    channels: [4 * c, c, 0, 0],
                    weights: [0, ng.full[0].norm_w as i32, ng.full[0].norm_b as i32, 0],
                    output_offset: norm_buf,
                    output_channels: c,
                    h: ph,
                    w: pw,
                    batch: n,
                    kind: NORM_SHUFFLE_RESIDUAL_PAIR,
                    mixed,
                    ..Push::default()
                },
                groups: full_norm_g,
                threads: [64, 1, 1],
            });
        } else {
            ops.push(DispatchOp {
                kernel: norm_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [up_buf, x_after_full, init, -1],
                    channels: [4 * c, c, c, 0],
                    output_offset: next_x,
                    output_channels: c,
                    h: ph,
                    w: pw,
                    batch: n,
                    kind: NORM_SHUFFLE_RESIDUAL_LAST,
                    mixed,
                    ..Push::default()
                },
                groups: full_norm_g,
                threads: [64, 1, 1],
            });
        }
        x = next_x;
    }

    // Tail: 64 -> 48 -> 4x PixelShuffle -> RGB
    push_wino(&mut ops, x, proj_buf, ph, pw, p.last);
    let out_h = h * SCALE;
    let out_w = w * SCALE;
    let out_elems = (n as usize) * 3 * (out_h as usize) * (out_w as usize);
    ops.push(DispatchOp {
        kernel: out_k,
        mode: OpMode::ShuffleOut,
        push: Push {
            offsets: [proj_buf, -1, -1, -1],
            channels: [48, 0, 0, 0],
            output_offset: 0,
            output_channels: 3,
            h: out_h,
            w: out_w,
            batch: n,
            input_h: ph,
            input_w: pw,
            mixed,
            ..Push::default()
        },
        groups: [out_elems.div_ceil(64), 1, 1],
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
    in_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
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
                    op.groups,
                    op.threads,
                );
            },
            OpMode::InputConvNorm => {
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
            OpMode::ShuffleOut => {
                if let Some(tiled) = bufs.tiled {
                    push.more[0] = tiled.extract_record;
                    let pixels = (push.batch * push.h * push.w) as usize;
                    let groups = [pixels.div_ceil(64), 1, 1];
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
                                groups,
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
                                groups,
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
                        op.groups,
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

pub(in crate::kernels) struct MetalMoesrSession {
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

impl MetalMoesrSession {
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

impl KernelSession for MetalMoesrSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "moesr",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 2,
            minimum: 2,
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
                shape: Shape::nchw(
                    dims.n as u32,
                    3,
                    (dims.h * SCALE) as u32,
                    (dims.w * SCALE) as u32,
                ),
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
                MetalError::Runtime("Failed to create Metal compute encoder for MoESR".into())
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
                    in_tiled: None,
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

        let (in_name, copy_name, planar_name) = if self.precision == MetalPrecision::Fp32 {
            (
                "moesr_input_conv_norm_tiled_f32",
                "moesr_shuffle_copy_tiled_f32",
                "moesr_shuffle_planar_tiled_f32",
            )
        } else {
            (
                "moesr_input_conv_norm_tiled_f16",
                "moesr_shuffle_copy_tiled_f16",
                "moesr_shuffle_planar_tiled_f16",
            )
        };
        let in_tiled = Retained::from(self.context.pipeline(in_name)?);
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
                                        op.groups,
                                        op.threads,
                                    );
                                },
                                OpMode::InputConvNorm => {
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
                                OpMode::ShuffleOut => {
                                    push.more[0] = tiled.extract_record;
                                    let pixels = (push.batch * push.h * push.w) as usize;
                                    let groups = [pixels.div_ceil(64), 1, 1];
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
                                                groups,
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
                                                groups,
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
                        let key = format!(
                            "{} {}->{} {}x{} k={}",
                            op.kernel,
                            op.push.channels[0],
                            op.push.output_channels,
                            op.push.h,
                            op.push.w,
                            op.push.kind
                        );
                        let e = by_key.entry(key).or_insert((0, 0.0));
                        e.0 += 1;
                        e.1 += ms;
                    }
                    eprintln!(
                        "[moesr metal profile] {:?} tile={}x{} total={:.2} ms (arena={:.1} MB, alloc={:.1} MB)",
                        self.precision,
                        graphs[model_idx].h,
                        graphs[model_idx].w,
                        total_ms,
                        graphs[model_idx].arena_bytes as f64 / (1024.0 * 1024.0),
                        ctx.current_allocated_size() as f64 / (1024.0 * 1024.0),
                    );
                    let mut rows: Vec<_> = by_key.into_iter().collect();
                    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
                    for (k, (cnt, ms)) in rows {
                        eprintln!(
                            "  {:48} x{:<3} {:6.2} ms ({:5.1}%)",
                            k,
                            cnt,
                            ms,
                            ms * 100.0 / total_ms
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
                        in_tiled: Some(&in_tiled),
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
    let net = Network::new(false, false);
    validate_package(package, net.bytes)?;
    let use_tensor_ops = parse_tensor_ops(options)?;
    let precision = MetalPrecision::from_precision(options.precision);
    let (packed, weights) = pack_weights(&net, package.section(3), precision)?;
    let context = MetalContext::open(options.device_id)?;
    check_tensor_ops(&context, use_tensor_ops)?;
    let weights_buf = context.new_private_buffer_with_data(&packed)?;
    Ok(Box::new(MetalMoesrSession {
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
