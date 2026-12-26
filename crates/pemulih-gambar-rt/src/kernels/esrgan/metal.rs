//! Native Metal runtime for ESRGAN / RRDBNet (`nf=64, gc=32`) in FP32, Mixed, and FP16.
//!
//! Uses `esrgan_winograd_{32,64}_{f16,mixed,f32}` (F(2x2, 3x3), `K_TILE=32`, reading growth
//! planes directly with zero concat copy and fusing LeakyReLU / RDB / RRDB / body residuals),
//! `simdgroup_float8x8` for FP32, and fused `MetalTiler::run_fused` page I/O.

use std::time::Instant;

use half::f16;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{ModelInfo, ModelPackage, Shape, TilingConstraints, TilingOptions};
use pemulih_gambar_metal::{
    Buffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLComputePipelineState, MetalContext, MetalError, ProtocolObject, Retained,
};

use super::network::{Architecture, Filter, Network, parse_architecture};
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
    cin: i32,
    cout: i32,
    w: usize,
    b: usize,
    wino: i32,
}

struct PackedWeights {
    first: FilterOffsets,
    dense: Vec<[FilterOffsets; 5]>,
    body: FilterOffsets,
    upconvs: Vec<FilterOffsets>,
    hr0: FilterOffsets,
    hr1: FilterOffsets,
}

fn read_f32_slice(data: &[u8], byte_offset: usize, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let start = byte_offset + i * 4;
            f32::from_le_bytes(std::array::from_fn(|k| data[start + k]))
        })
        .collect()
}

fn oihw_to_ohwi(src: &[f32], cin: usize, _cout: usize, pad_cin: usize, pad_cout: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; pad_cout * 9 * pad_cin];
    for (i, &v) in src.iter().enumerate() {
        let tap = i % 9;
        let ci = (i / 9) % cin;
        let co = i / (9 * cin);
        dst[(co * 9 + tap) * pad_cin + ci] = v;
    }
    dst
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
                    "ESRGAN weights exceed the finite FP16 range".into(),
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
                    "ESRGAN biases exceed the finite FP16 range".into(),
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

fn pack_plain(
    out: &mut Vec<u8>,
    raw: &[u8],
    f: &Filter,
    pad_cin: usize,
    pad_cout: usize,
    precision: MetalPrecision,
) -> Result<FilterOffsets> {
    let w_src = read_f32_slice(raw, f.weight, f.cout * f.cin * 9);
    let mut b_src = read_f32_slice(raw, f.bias, f.cout);
    let ohwi = oihw_to_ohwi(&w_src, f.cin, f.cout, pad_cin, pad_cout);
    b_src.resize(pad_cout, 0.0);
    Ok(FilterOffsets {
        cin: pad_cin as i32,
        cout: pad_cout as i32,
        w: push_conv_weights(out, &ohwi, precision)?,
        b: push_conv_bias(out, &b_src, precision)?,
        wino: -1,
    })
}

fn pack_wino(
    out: &mut Vec<u8>,
    raw: &[u8],
    f: &Filter,
    precision: MetalPrecision,
) -> Result<FilterOffsets> {
    let w_src = read_f32_slice(raw, f.weight, f.cout * f.cin * 9);
    let b_src = read_f32_slice(raw, f.bias, f.cout);
    let ohwi = oihw_to_ohwi(&w_src, f.cin, f.cout, f.cin, f.cout);
    let wino = if precision == MetalPrecision::Fp32 {
        let mut f32_bytes = Vec::with_capacity(ohwi.len() * 4);
        for &v in &ohwi {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        append_ohwi_winograd_f32(&f32_bytes, 0, f.cin, f.cout, out)?
    } else {
        let mut f16_bytes = Vec::with_capacity(ohwi.len() * 2);
        let mut ok = true;
        for &v in &ohwi {
            let h = f16::from_f32(v);
            if v.is_finite() && h.is_infinite() {
                ok = false;
                break;
            }
            f16_bytes.extend_from_slice(&h.to_le_bytes());
        }
        if ok {
            append_ohwi_winograd_f16(&f16_bytes, 0, f.cin, f.cout, out)?.unwrap_or(-1)
        } else {
            -1
        }
    };
    let w = if wino >= 0 {
        0
    } else {
        push_conv_weights(out, &ohwi, precision)?
    };
    Ok(FilterOffsets {
        cin: f.cin as i32,
        cout: f.cout as i32,
        w,
        b: push_conv_bias(out, &b_src, precision)?,
        wino,
    })
}

fn pack_weights(
    raw: &[u8],
    arch: Architecture,
    net: &Network,
    precision: MetalPrecision,
) -> Result<(Vec<u8>, PackedWeights)> {
    let mut bytes = Vec::with_capacity(net.bytes);
    let in_pad = arch.in_nc_internal().next_multiple_of(8);
    let first = pack_plain(&mut bytes, raw, &net.conv_first, in_pad, 64, precision)?;
    let mut dense = Vec::with_capacity(3 * net.blocks.len());
    for rdb in net.blocks.iter().flat_map(|b| &b.rdbs) {
        let convs = [
            pack_wino(&mut bytes, raw, &rdb.convs[0], precision)?,
            pack_wino(&mut bytes, raw, &rdb.convs[1], precision)?,
            pack_wino(&mut bytes, raw, &rdb.convs[2], precision)?,
            pack_wino(&mut bytes, raw, &rdb.convs[3], precision)?,
            pack_wino(&mut bytes, raw, &rdb.convs[4], precision)?,
        ];
        if convs.iter().any(|c| c.wino < 0) {
            return Err(InferError::Unimplemented(
                "ESRGAN Metal Winograd weights overflowed finite FP16",
            ));
        }
        dense.push(convs);
    }
    let body = pack_wino(&mut bytes, raw, &net.conv_body, precision)?;
    let mut upconvs = Vec::with_capacity(net.upconvs.len());
    for up in &net.upconvs {
        let p = pack_wino(&mut bytes, raw, up, precision)?;
        if p.wino < 0 {
            return Err(InferError::Unimplemented(
                "ESRGAN Metal Winograd upsample weights overflowed finite FP16",
            ));
        }
        upconvs.push(p);
    }
    let hr0 = pack_wino(&mut bytes, raw, &net.hr_conv0, precision)?;
    if body.wino < 0 || hr0.wino < 0 {
        return Err(InferError::Unimplemented(
            "ESRGAN Metal Winograd tail weights overflowed finite FP16",
        ));
    }
    let hr1 = pack_plain(&mut bytes, raw, &net.hr_conv1, 64, 8, precision)?;
    Ok((
        bytes,
        PackedWeights {
            first,
            dense,
            body,
            upconvs,
            hr0,
            hr1,
        },
    ))
}

#[derive(Clone, Copy)]
enum OpMode {
    Standard,
    PackRgb,
    UnpackRgb,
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

fn wino_groups(n: i32, h: i32, w: i32) -> usize {
    let tx = ((w + 1) / 2 + 3) / 4;
    let ty = ((h + 1) / 2 + 3) / 4;
    (n * tx * ty) as usize
}

fn build_graph(
    arch: Architecture,
    p: &PackedWeights,
    precision: MetalPrecision,
    use_tensor_ops: bool,
    n: i32,
    h: i32,
    w: i32,
) -> Result<CompiledGraph> {
    let elem_bytes = precision.element_bytes();
    let align_elems = (16 / elem_bytes).max(1);
    let sf = arch.shuffle_factor;
    let hb = (h + sf - 1) / sf;
    let wb = (w + sf - 1) / sf;
    let body_pixels = (n as usize) * (hb as usize) * (wb as usize);
    let iscale = arch.internal_scale();
    let tail_pixels = (n as usize) * ((hb * iscale) as usize) * ((wb * iscale) as usize);
    let mixed = precision.mixed_flag();

    let mut arena_elems = 0usize;
    let mut alloc = |pixels: usize, ch: i32| -> Result<i32> {
        let off = arena_elems;
        let elems = pixels
            .checked_mul(ch as usize)
            .ok_or_else(|| InferError::OutOfMemory("ESRGAN Metal arena overflow".into()))?;
        arena_elems += elems.div_ceil(align_elems) * align_elems;
        narrow(off, "ESRGAN Metal tensor offset")
    };

    let in_ch = p.first.cin;
    let pad = alloc(body_pixels, in_ch)?;
    let first = alloc(body_pixels, 64)?;
    let rrdb_a = alloc(body_pixels, 64)?;
    let rrdb_b = alloc(body_pixels, 64)?;
    let growth = alloc(body_pixels, 128)?; // 4 contiguous 32-ch growth planes
    let tmp = alloc(body_pixels, 64)?;
    let tail_a = alloc(tail_pixels, 64)?;
    let tail_b = alloc(tail_pixels, 64)?;

    let wino32 = match (precision, use_tensor_ops) {
        (MetalPrecision::Fp32, _) => "esrgan_winograd_32_f32",
        (MetalPrecision::Mixed, true) => "esrgan_mpp_winograd_32_mixed",
        (MetalPrecision::Fp16, true) => "esrgan_mpp_winograd_32_f16",
        (MetalPrecision::Mixed, false) => "esrgan_winograd_32_mixed",
        (MetalPrecision::Fp16, false) => "esrgan_winograd_32_f16",
    };
    let wino64 = match (precision, use_tensor_ops) {
        (MetalPrecision::Fp32, _) => "esrgan_winograd_64_f32",
        (MetalPrecision::Mixed, true) => "esrgan_mpp_winograd_64_mixed",
        (MetalPrecision::Fp16, true) => "esrgan_mpp_winograd_64_f16",
        (MetalPrecision::Mixed, false) => "esrgan_winograd_64_mixed",
        (MetalPrecision::Fp16, false) => "esrgan_winograd_64_f16",
    };
    let (pack_k, near_k, unpack_k) = if precision == MetalPrecision::Fp32 {
        ("esrgan_pack_f32", "esrgan_nearest2x_f32", "esrgan_unpack_rgb_f32")
    } else {
        ("esrgan_pack_f16", "esrgan_nearest2x_f16", "esrgan_unpack_rgb_f16")
    };

    let mut ops = Vec::with_capacity(p.dense.len() * 5 + 16);
    let push_direct = |ops: &mut Vec<DispatchOp>,
                       x_off: i32,
                       out_off: i32,
                       ph: i32,
                       pw: i32,
                       f: FilterOffsets| {
        let mut push = Push {
            output_offset: out_off,
            output_channels: f.cout,
            h: ph,
            w: pw,
            batch: n,
            input_h: ph,
            input_w: pw,
            kernel_size: 3,
            mixed,
            ..Push::default()
        };
        push.offsets[0] = x_off;
        push.channels[0] = f.cin;
        push.weights[0] = f.w as i32;
        push.weights[1] = f.b as i32;
        let m = (n * ph * pw) as usize;
        let (kernel, bn, bm, threads) = match (precision, f.cout) {
            (MetalPrecision::Fp32, c) if c <= 32 => ("gaterv3_conv3_sg_f32_n32", 32, 64, 64),
            (MetalPrecision::Fp32, _) => ("gaterv3_conv3_sg_f32_n64", 64, 64, 128),
            (MetalPrecision::Mixed, c) if c <= 32 => ("gaterv3_conv3_sg_n32_mixed", 32, 128, 128),
            (MetalPrecision::Mixed, _) => ("gaterv3_conv3_sg_mixed", 64, 64, 128),
            (MetalPrecision::Fp16, c) if c <= 32 => ("gaterv3_conv3_sg_n32_f16", 32, 128, 128),
            (MetalPrecision::Fp16, _) => ("gaterv3_conv3_sg_f16", 64, 64, 128),
        };
        ops.push(DispatchOp {
            kernel,
            mode: OpMode::Standard,
            push,
            groups: (f.cout as usize).div_ceil(bn) * m.div_ceil(bm),
            threads: [threads, 1, 1],
        });
    };

    // PackRgb (+ optional pixel_unshuffle)
    let pack_quads = (n * hb * wb * (in_ch / 4)) as usize;
    ops.push(DispatchOp {
        kernel: pack_k,
        mode: OpMode::PackRgb,
        push: Push {
            offsets: [0, -1, -1, -1],
            channels: [3, 0, 0, 0],
            output_offset: pad,
            output_channels: in_ch,
            h: hb,
            w: wb,
            batch: n,
            input_h: h,
            input_w: w,
            kernel_size: sf,
            mixed,
            ..Push::default()
        },
        groups: pack_quads.div_ceil(64),
        threads: [64, 1, 1],
    });

    // conv_first: in_ch -> 64 -> first
    push_direct(&mut ops, pad, first, hb, wb, p.first);

    // RRDB blocks
    let body_groups = wino_groups(n, hb, wb);
    let mut outer = first;
    for block in p.dense.as_chunks::<3>().0 {
        let mut cur = outer;
        for (ri, convs) in block.iter().enumerate() {
            for (gi, cf) in convs.iter().enumerate().take(4) {
                ops.push(DispatchOp {
                    kernel: wino32,
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [cur, growth, -1, -1],
                        channels: [cf.cin, 0, 0, 0],
                        weights: [cf.wino, cf.b as i32, 0, 0],
                        output_offset: growth,
                        output_channels: 32,
                        h: hb,
                        w: wb,
                        batch: n,
                        kernel_size: 3,
                        channel_offset: gi as i32,
                        mixed,
                        scratch: 1, // LeakyReLU(0.2)
                        ..Push::default()
                    },
                    groups: body_groups,
                    threads: [128, 1, 1],
                });
            }
            let dst = [rrdb_a, rrdb_b, tmp]
                .into_iter()
                .find(|&b| b != cur && b != outer)
                .expect("three scratch buffers cover cur and outer");
            let (mode, outer_off) = if ri == 2 {
                (3, outer) // RRDB residual
            } else {
                (2, -1) // RDB residual
            };
            let cf = convs[4];
            ops.push(DispatchOp {
                kernel: wino64,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [cur, growth, cur, outer_off],
                    channels: [cf.cin, 0, 0, 0],
                    weights: [cf.wino, cf.b as i32, 0, 0],
                    output_offset: dst,
                    output_channels: 64,
                    h: hb,
                    w: wb,
                    batch: n,
                    kernel_size: 3,
                    mixed,
                    scratch: mode,
                    ..Push::default()
                },
                groups: body_groups,
                threads: [128, 1, 1],
            });
            cur = dst;
        }
        outer = cur;
    }

    // conv_body: 64 -> 64 + first -> tmp
    let body_out = if outer == tmp { rrdb_a } else { tmp };
    ops.push(DispatchOp {
        kernel: wino64,
        mode: OpMode::Standard,
        push: Push {
            offsets: [outer, -1, first, -1],
            channels: [64, 0, 0, 0],
            weights: [p.body.wino, p.body.b as i32, 0, 0],
            output_offset: body_out,
            output_channels: 64,
            h: hb,
            w: wb,
            batch: n,
            kernel_size: 3,
            mixed,
            scratch: 4, // + first
            ..Push::default()
        },
        groups: body_groups,
        threads: [128, 1, 1],
    });

    // Upsample stages: nearest2x + winograd64 + LeakyReLU(0.2)
    let mut cur = body_out;
    let mut ch = hb;
    let mut cw = wb;
    for up in &p.upconvs {
        let nh = ch * 2;
        let nw = cw * 2;
        let up_quads = (n * nh * nw * 16) as usize;
        ops.push(DispatchOp {
            kernel: near_k,
            mode: OpMode::Standard,
            push: Push {
                offsets: [cur, -1, -1, -1],
                channels: [64, 0, 0, 0],
                output_offset: tail_a,
                output_channels: 64,
                h: nh,
                w: nw,
                batch: n,
                input_h: ch,
                input_w: cw,
                mixed,
                ..Push::default()
            },
            groups: up_quads.div_ceil(64),
            threads: [64, 1, 1],
        });
        ops.push(DispatchOp {
            kernel: wino64,
            mode: OpMode::Standard,
            push: Push {
                offsets: [tail_a, -1, -1, -1],
                channels: [64, 0, 0, 0],
                weights: [up.wino, up.b as i32, 0, 0],
                output_offset: tail_b,
                output_channels: 64,
                h: nh,
                w: nw,
                batch: n,
                kernel_size: 3,
                mixed,
                scratch: 1, // LeakyReLU(0.2)
                ..Push::default()
            },
            groups: wino_groups(n, nh, nw),
            threads: [128, 1, 1],
        });
        cur = tail_b;
        ch = nh;
        cw = nw;
    }

    // hr_conv0: 64 -> 64 + LeakyReLU(0.2) -> tail_a
    ops.push(DispatchOp {
        kernel: wino64,
        mode: OpMode::Standard,
        push: Push {
            offsets: [cur, -1, -1, -1],
            channels: [64, 0, 0, 0],
            weights: [p.hr0.wino, p.hr0.b as i32, 0, 0],
            output_offset: tail_a,
            output_channels: 64,
            h: ch,
            w: cw,
            batch: n,
            kernel_size: 3,
            mixed,
            scratch: 1, // LeakyReLU(0.2)
            ..Push::default()
        },
        groups: wino_groups(n, ch, cw),
        threads: [128, 1, 1],
    });

    // hr_conv1: 64 -> 8 (3 used) -> tail_b
    push_direct(&mut ops, tail_a, tail_b, ch, cw, p.hr1);

    // UnpackRgb: [N, ch, cw, 8] -> RGB [N, h*scale, w*scale, 3]
    let out_h = h * arch.scale;
    let out_w = w * arch.scale;
    let out_elems = (n as usize) * 3 * (out_h as usize) * (out_w as usize);
    ops.push(DispatchOp {
        kernel: unpack_k,
        mode: OpMode::UnpackRgb,
        push: Push {
            offsets: [tail_b, -1, -1, -1],
            channels: [8, 0, 0, 0],
            output_offset: 0,
            output_channels: 3,
            h: out_h,
            w: out_w,
            batch: n,
            input_h: ch,
            input_w: cw,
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
    unpack_copy_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
    unpack_planar_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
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
            OpMode::UnpackRgb => {
                if let Some(tiled) = bufs.tiled {
                    push.more[0] = tiled.extract_record;
                    let pixels = (push.batch * push.h * push.w) as usize;
                    let groups = pixels.div_ceil(64);
                    if tiled.skip_copy
                        && let Some(copy_pipe) = bufs.unpack_copy_tiled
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
                    if let Some(planar_pipe) = bufs.unpack_planar_tiled {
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

pub(in crate::kernels) struct MetalEsrganSession {
    context: MetalContext,
    arch: Architecture,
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

impl MetalEsrganSession {
    fn prepare_internal(&mut self, n: i32, h: i32, w: i32) -> Result<()> {
        if self
            .active
            .as_ref()
            .is_some_and(|g| g.n == n && g.h == h && g.w == w)
        {
            return Ok(());
        }
        let start = Instant::now();
        let graph = build_graph(
            self.arch,
            &self.weights,
            self.precision,
            self.use_tensor_ops,
            n,
            h,
            w,
        )?;
        let mut pipelines = Vec::with_capacity(graph.ops.len());
        for op in &graph.ops {
            pipelines.push(Retained::from(self.context.pipeline(op.kernel)?));
        }
        ensure_private_buffer(&self.context, &mut self.arena, graph.arena_bytes)?;
        let in_bytes = (n as usize) * 3 * (h as usize) * (w as usize) * 4;
        let s = self.arch.scale as usize;
        let out_bytes = in_bytes * s * s;
        ensure_buffer(&self.context, &mut self.io_in, in_bytes)?;
        ensure_buffer(&self.context, &mut self.io_out, out_bytes)?;
        self.active = Some(graph);
        self.active_pipelines = pipelines;
        self.setup_ms[0] = start.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
}

impl KernelSession for MetalEsrganSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "esrgan",
            scale: self.arch.scale_u32(),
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
        let dims = self.arch.checked_shape(shape)?;
        let in_bytes = (dims.n as u64) * 3 * (dims.h as u64) * (dims.w as u64) * 4;
        let s = self.arch.scale;
        let out_h = (dims.h * s) as u32;
        let out_w = (dims.w * s) as u32;
        let out_bytes = in_bytes * (s as u64) * (s as u64);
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
        let dims = self.arch.checked_shape(shape)?;
        let graph = build_graph(
            self.arch,
            &self.weights,
            self.precision,
            self.use_tensor_ops,
            dims.n,
            dims.h,
            dims.w,
        )?;
        let in_bytes = (dims.n as u64) * 3 * (dims.h as u64) * (dims.w as u64) * 4;
        let s = self.arch.scale as u64;
        let out_bytes = in_bytes * s * s;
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
        let dims = self.arch.checked_shape(shape)?;
        self.prepare_internal(dims.n, dims.h, dims.w)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let dims = self.arch.checked_shape(shape)?;
        self.prepare_internal(dims.n, dims.h, dims.w)?;
        let in_bytes = (dims.n as usize) * 3 * (dims.h as usize) * (dims.w as usize) * 4;
        let s = self.arch.scale as usize;
        let out_bytes = in_bytes * s * s;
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
                MetalError::Runtime("Failed to create Metal compute encoder for ESRGAN".into())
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
                    unpack_copy_tiled: None,
                    unpack_planar_tiled: None,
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
            let dims = self.arch.checked_shape(group.shape)?;
            let graph = build_graph(
            self.arch,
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
            let s = self.arch.scale as usize;
            let out_bytes = in_bytes * s * s;
            let output_offset = in_bytes.div_ceil(256) * 256;
            let io_buf = if options.overlap == 0 && !plan.raw && plan.grid.context == 0 {
                self.context.new_private_buffer(16)?
            } else {
                self.context
                    .new_private_buffer(output_offset + out_bytes)?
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
                "esrgan_pack_tiled_f32",
                "esrgan_unpack_copy_tiled_f32",
                "esrgan_unpack_planar_tiled_f32",
            )
        } else {
            (
                "esrgan_pack_tiled_f16",
                "esrgan_unpack_copy_tiled_f16",
                "esrgan_unpack_planar_tiled_f16",
            )
        };
        let pack_tiled = Retained::from(self.context.pipeline(pack_name)?);
        let unpack_copy_tiled = Retained::from(self.context.pipeline(copy_name)?);
        let unpack_planar_tiled = Retained::from(self.context.pipeline(planar_name)?);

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
                                OpMode::UnpackRgb => {
                                    push.more[0] = tiled.extract_record;
                                    let pixels = (push.batch * push.h * push.w) as usize;
                                    let groups = pixels.div_ceil(64);
                                    if tiled.skip_copy {
                                        push.scratch = 0;
                                        unsafe {
                                            MetalContext::dispatch_with_bytes(
                                                &enc,
                                                &unpack_copy_tiled,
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
                                                &unpack_planar_tiled,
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
                        let key = format!(
                            "{} {}->{} {}x{} s={}",
                            op.kernel,
                            op.push.channels[0],
                            op.push.output_channels,
                            op.push.h,
                            op.push.w,
                            op.push.scratch
                        );
                        let entry = by_key.entry(key).or_insert((0, 0.0));
                        entry.0 += 1;
                        entry.1 += ms;
                    }
                    let mut rows: Vec<_> = by_key.into_iter().collect();
                    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
                    eprintln!(
                        "[esrgan metal profile] tile={}x{} total={:.2} ms (arena={:.1} MB, alloc={:.1} MB)",
                        graphs[model_idx].h,
                        graphs[model_idx].w,
                        total_ms,
                        graphs[model_idx].arena_bytes as f64 / (1024.0 * 1024.0),
                        ctx.current_allocated_size() as f64 / (1024.0 * 1024.0),
                    );
                    for (k, (cnt, ms)) in rows {
                        eprintln!(
                            "  {:46} x{:<3} {:6.2} ms ({:5.1}%)",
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
                        pack_tiled: Some(&pack_tiled),
                        unpack_copy_tiled: Some(&unpack_copy_tiled),
                        unpack_planar_tiled: Some(&unpack_planar_tiled),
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
    if package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported ESRGAN model payload version".into(),
        ));
    }
    let arch = parse_architecture(package.section(1))?;
    if (arch.nf(), arch.gc()) != (64, 32) {
        return Err(InferError::Unimplemented(
            "ESRGAN Metal currently requires nf=64, gc=32",
        ));
    }
    let net = Network::build(arch, false, false, false, false, false);
    let raw = package.section(3);
    if package.section(4).len() != 32 || !package.section(2).is_empty() || raw.len() != net.bytes {
        return Err(InferError::InvalidArgument(
            "Invalid ESRGAN metadata or weight layout".into(),
        ));
    }
    let precision = MetalPrecision::from_precision(options.precision);
    let use_tensor_ops = parse_tensor_ops(options)?;
    let (packed, weights) = pack_weights(raw, arch, &net, precision)?;
    let context = MetalContext::open(options.device_id)?;
    check_tensor_ops(&context, use_tensor_ops)?;
    let weights_buf = context.new_private_buffer_with_data(&packed)?;
    Ok(Box::new(MetalEsrganSession {
        context,
        arch,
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
