//! Native Metal runtime for MoSR (`mosr_v2`, `mosr_l` k=17, and `mosr_t` dim=48 DySample).
//!
//! Reuses `moesr_winograd_{k32,k16}` for all 3x3 convolutions, `gaterv3_gemm_direct_*` for
//! 1x1 convolutions, folds the 8x GPS ensemble into a single 3*s*s conv, and uses
//! `MetalTiler::run_fused` for page I/O.

use std::time::Instant;

use half::f16;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelFamily, ModelInfo, ModelPackage, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_metal::{
    Buffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLComputePipelineState, MetalContext, MetalError, ProtocolObject, Retained,
};

use super::network::{Architecture, Filter, Network, UpsamplerKind, parse_architecture};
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
struct ConvOffsets {
    cin: i32,
    cout: i32,
    w: usize,
    b: usize,
    wino: i32,
}

#[derive(Clone, Copy)]
struct BlockOffsets {
    norm_w: usize,
    norm_b: usize,
    fc1: ConvOffsets,
    dw_w: usize,
    dw_b: usize,
    fc2: ConvOffsets,
}

enum UpsamplerOffsets {
    Gps {
        up: ConvOffsets,
        up_ch: i32,
    },
    Dys {
        off: ConvOffsets,
        scope: ConvOffsets,
        off_lanes: i32,
        groups: i32,
        end_w: usize,
        end_b: usize,
    },
}

struct PackedWeights {
    arch: Architecture,
    stem_w: usize,
    stem_b: usize,
    blocks: Vec<BlockOffsets>,
    tail0: ConvOffsets,
    tail1: ConvOffsets,
    tail2: ConvOffsets,
    sc0_w: usize,
    sc0_b: usize,
    sc1: ConvOffsets,
    sc11_w: usize,
    sc11_b: usize,
    upsampler: UpsamplerOffsets,
}

fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

fn read_f32(raw: &[u8], byte_off: usize, idx: usize) -> f32 {
    let off = byte_off + idx * 4;
    f32::from_le_bytes(std::array::from_fn(|i| raw[off + i]))
}

fn push_f32_vec(dst: &mut Vec<u8>, raw: &[u8], byte_off: usize, count: usize) -> usize {
    let aligned = align_up(dst.len(), 16);
    dst.resize(aligned + count * 4, 0);
    dst[aligned..aligned + count * 4].copy_from_slice(&raw[byte_off..byte_off + count * 4]);
    aligned
}

fn push_conv_weights(dst: &mut Vec<u8>, values: &[f32], precision: MetalPrecision) -> usize {
    let aligned = align_up(dst.len(), 16);
    dst.resize(aligned, 0);
    if precision == MetalPrecision::Fp32 {
        for &v in values {
            dst.extend_from_slice(&v.to_le_bytes());
        }
    } else {
        for &v in values {
            dst.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
    }
    aligned
}

fn push_conv_bias(
    dst: &mut Vec<u8>,
    values: &[f32],
    precision: MetalPrecision,
) -> Result<usize> {
    let aligned = align_up(dst.len(), 16);
    dst.resize(aligned, 0);
    if precision == MetalPrecision::Fp16 {
        for &v in values {
            let h = f16::from_f32(v);
            if v.is_finite() && h.is_infinite() {
                return Err(InferError::InvalidArgument(
                    "MoSR biases exceed the finite FP16 range".into(),
                ));
            }
            dst.extend_from_slice(&h.to_le_bytes());
        }
    } else {
        for &v in values {
            dst.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(aligned)
}

fn oihw_to_ohwi(raw: &[u8], f: Filter, pad_cin: usize, pad_cout: usize) -> Vec<f32> {
    let taps = f.k * f.k;
    let mut dst = vec![0.0f32; pad_cout * taps * pad_cin];
    for oc in 0..f.cout {
        for tap in 0..taps {
            for ic in 0..f.cin {
                dst[(oc * taps + tap) * pad_cin + ic] =
                    read_f32(raw, f.weight, (oc * f.cin + ic) * taps + tap);
            }
        }
    }
    dst
}

fn pack_wino_from_ohwi(
    dst: &mut Vec<u8>,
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
        append_ohwi_winograd_f32(&raw, 0, cin, cout, dst)?
    } else {
        let mut raw = Vec::with_capacity(ohwi.len() * 2);
        for &v in ohwi {
            let h = f16::from_f32(v);
            if v.is_finite() && h.is_infinite() {
                return Err(InferError::Unimplemented(
                    "MoSR Metal Winograd weights overflowed finite FP16",
                ));
            }
            raw.extend_from_slice(&h.to_le_bytes());
        }
        append_ohwi_winograd_f16(&raw, 0, cin, cout, dst)?.ok_or(InferError::Unimplemented(
            "MoSR Metal Winograd weights overflowed finite FP16",
        ))?
    };
    let b = push_conv_bias(dst, bias, precision)?;
    Ok(ConvOffsets {
        cin: cin as i32,
        cout: cout as i32,
        w: 0,
        b,
        wino,
    })
}

fn pack_wino(
    dst: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    pad_cin: usize,
    pad_cout: usize,
    precision: MetalPrecision,
) -> Result<ConvOffsets> {
    let ohwi = oihw_to_ohwi(raw, f, pad_cin, pad_cout);
    let mut bias: Vec<f32> = (0..f.cout).map(|i| read_f32(raw, f.bias, i)).collect();
    bias.resize(pad_cout, 0.0);
    pack_wino_from_ohwi(dst, &ohwi, &bias, pad_cin, pad_cout, precision)
}

fn pack_1x1(
    dst: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    has_bias: bool,
    pad_cout: usize,
    precision: MetalPrecision,
) -> Result<ConvOffsets> {
    let ohwi = oihw_to_ohwi(raw, f, f.cin, pad_cout);
    let w = push_conv_weights(dst, &ohwi, precision);
    let b = if has_bias {
        let mut bias: Vec<f32> = (0..f.cout).map(|i| read_f32(raw, f.bias, i)).collect();
        bias.resize(pad_cout, 0.0);
        push_conv_bias(dst, &bias, precision)?
    } else {
        usize::MAX
    };
    Ok(ConvOffsets {
        cin: f.cin as i32,
        cout: pad_cout as i32,
        w,
        b,
        wino: -1,
    })
}

fn pack_fc1_fused(
    dst: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    dim: usize,
    hidden: usize,
    precision: MetalPrecision,
) -> Result<ConvOffsets> {
    let plain = hidden - dim;
    let taps = f.k * f.k;
    let cout = 2 * hidden;
    let mut ohwi = vec![0.0f32; cout * taps * dim];
    let mut bias = vec![0.0f32; cout];
    let mut emit_pair = |dst_base: usize, g_src: usize, v_src: usize| {
        for i in 0..4 {
            let g_oc = g_src + i;
            let v_oc = v_src + i;
            let g_dst = dst_base + i;
            let v_dst = dst_base + 4 + i;
            bias[g_dst] = read_f32(raw, f.bias, g_oc);
            bias[v_dst] = read_f32(raw, f.bias, v_oc);
            for tap in 0..taps {
                for ic in 0..dim {
                    ohwi[(g_dst * taps + tap) * dim + ic] =
                        read_f32(raw, f.weight, (g_oc * dim + ic) * taps + tap);
                    ohwi[(v_dst * taps + tap) * dim + ic] =
                        read_f32(raw, f.weight, (v_oc * dim + ic) * taps + tap);
                }
            }
        }
    };
    let mut out_c = 0;
    for g in (0..plain).step_by(4) {
        emit_pair(out_c, g, hidden + g);
        out_c += 8;
    }
    for g in (0..dim).step_by(4) {
        emit_pair(out_c, plain + g, hidden + plain + g);
        out_c += 8;
    }
    debug_assert_eq!(out_c, cout);
    pack_wino_from_ohwi(dst, &ohwi, &bias, dim, cout, precision)
}

fn pack_dw(
    dst: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    precision: MetalPrecision,
) -> Result<(usize, usize)> {
    let taps = f.k * f.k;
    let slices = f.cout / 4;
    let mut vals = Vec::with_capacity(f.cout * taps);
    for slice in 0..slices {
        for tap in 0..taps {
            for c in 0..4 {
                vals.push(read_f32(raw, f.weight, (slice * 4 + c) * taps + tap));
            }
        }
    }
    let w = push_conv_weights(dst, &vals, precision);
    let b = push_f32_vec(dst, raw, f.bias, f.cout);
    Ok((w, b))
}

fn pack_weights(
    arch: Architecture,
    net: &Network,
    raw: &[u8],
    precision: MetalPrecision,
) -> Result<(Vec<u8>, PackedWeights)> {
    let mut dst = Vec::new();
    let d = arch.d();
    let fc2_cin_pad = arch.hd().next_multiple_of(16);

    let stem_w = push_f32_vec(&mut dst, raw, net.stem.weight, d * 27);
    let stem_b = push_f32_vec(&mut dst, raw, net.stem.bias, d);

    let mut blocks = Vec::with_capacity(net.blocks.len());
    for b in &net.blocks {
        let norm_w = push_f32_vec(&mut dst, raw, b.norm_weight, d);
        let norm_b = push_f32_vec(&mut dst, raw, b.norm_bias, d);
        let fc1 = pack_fc1_fused(&mut dst, raw, b.fc1, d, arch.hd(), precision)?;
        let (dw_w, dw_b) = pack_dw(&mut dst, raw, b.dw, precision)?;
        let fc2 = pack_wino(&mut dst, raw, b.fc2, fc2_cin_pad, d, precision)?;
        blocks.push(BlockOffsets {
            norm_w,
            norm_b,
            fc1,
            dw_w,
            dw_b,
            fc2,
        });
    }

    let tail0 = pack_wino(&mut dst, raw, net.tail0, d, 2 * d, precision)?;
    let tail1 = pack_wino(&mut dst, raw, net.tail1, 2 * d, d, precision)?;
    let tail2 = pack_1x1(&mut dst, raw, net.tail2, true, d, precision)?;
    let sc0_w = push_f32_vec(&mut dst, raw, net.sc0.weight, d * 27);
    let sc0_b = push_f32_vec(&mut dst, raw, net.sc0.bias, d);
    let sc1 = pack_wino(&mut dst, raw, net.sc1, d, d, precision)?;
    let sc11_w = push_f32_vec(&mut dst, raw, net.sc11.weight, d * 3);
    let sc11_b = push_f32_vec(&mut dst, raw, net.sc11.bias, d);

    let upsampler = if arch.upsampler == UpsamplerKind::Dys as u32 {
        let off_lanes = net.dys_offset.cout.next_multiple_of(8);
        let off = pack_1x1(&mut dst, raw, net.dys_offset, true, off_lanes, precision)?;
        let scope = pack_1x1(&mut dst, raw, net.dys_scope, false, off_lanes, precision)?;
        let end_w = push_f32_vec(&mut dst, raw, net.dys_end.weight, 3 * d);
        let end_b = push_f32_vec(&mut dst, raw, net.dys_end.bias, 3);
        UpsamplerOffsets::Dys {
            off,
            scope,
            off_lanes: off_lanes as i32,
            groups: arch.dysample_groups,
            end_w,
            end_b,
        }
    } else {
        // Always fold the 8x GPS ensemble into one 3*s*s conv (8x smaller & identical math).
        let ens = arch.gps_ensemble();
        let up_ch = 3 * arch.s() * arch.s();
        let inv = 1.0f64 / (ens as f64);
        let mut ohwi = vec![0.0f32; up_ch * 9 * d];
        let mut bias = vec![0.0f32; up_ch];
        for c in 0..up_ch {
            let mut b_acc = 0.0f64;
            for k in 0..ens {
                b_acc += f64::from(read_f32(raw, net.upsample_conv.bias, k * up_ch + c));
            }
            bias[c] = (b_acc * inv) as f32;
            for tap in 0..9 {
                for ic in 0..d {
                    let mut w_acc = 0.0f64;
                    for k in 0..ens {
                        let o = k * up_ch + c;
                        w_acc += f64::from(read_f32(
                            raw,
                            net.upsample_conv.weight,
                            (o * d + ic) * 9 + tap,
                        ));
                    }
                    ohwi[(c * 9 + tap) * d + ic] = (w_acc * inv) as f32;
                }
            }
        }
        let up = pack_wino_from_ohwi(&mut dst, &ohwi, &bias, d, up_ch, precision)?;
        UpsamplerOffsets::Gps {
            up,
            up_ch: up_ch as i32,
        }
    };

    Ok((
        dst,
        PackedWeights {
            arch,
            stem_w,
            stem_b,
            blocks,
            tail0,
            tail1,
            tail2,
            sc0_w,
            sc0_b,
            sc1,
            sc11_w,
            sc11_b,
            upsampler,
        },
    ))
}

fn checked_mosr_shape(arch: Architecture, req: Shape) -> Result<(i32, i32, i32)> {
    let d = req.dimensions;
    let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
    if req.rank != 4
        || c != 3
        || n == 0
        || h == 0
        || w == 0
        || n > 4096
        || h > 65536
        || w > 65536
    {
        return Err(InferError::InvalidArgument(
            "MoSR requires positive RGB NCHW dimensions".into(),
        ));
    }
    let max_ch = (2 * arch.hd())
        .max(3 * arch.s() * arch.s())
        .max(arch.d() * arch.s() * arch.s());
    let total = u64::from(n) * u64::from(h) * u64::from(w) * (max_ch as u64);
    if total > (i32::MAX as u64 / 4) {
        return Err(InferError::InvalidArgument(
            "MoSR tensor buffer size exceeds indexing limit".into(),
        ));
    }
    Ok((
        narrow(n, "MoSR batch")?,
        narrow(h, "MoSR height")?,
        narrow(w, "MoSR width")?,
    ))
}

#[derive(Clone, Copy)]
enum OpMode {
    Standard,
    RgbIn,
    RgbOut,
}

struct DispatchOp {
    kernel: &'static str,
    tiled_kernel: Option<&'static str>,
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
    let dim = p.arch.dim;
    let hidden = p.arch.hidden;
    let plain = hidden - dim;
    let fc2_cin_pad = p.arch.hd().next_multiple_of(16) as i32;
    let fc2_pad = fc2_cin_pad - hidden;
    let k = p.arch.kernel_size;
    let s = p.arch.scale;
    let pixels = (n as usize) * (h as usize) * (w as usize);
    let h_out = h * s;
    let w_out = w * s;
    let out_px = (n as usize) * (h_out as usize) * (w_out as usize);
    let mixed = precision.mixed_flag();

    let mut arena_elems = 0usize;
    let mut alloc = |px: usize, ch: i32| -> Result<i32> {
        let off = arena_elems;
        let elems = px
            .checked_mul(ch as usize)
            .ok_or_else(|| InferError::OutOfMemory("MoSR Metal arena overflow".into()))?;
        arena_elems += elems.div_ceil(align_elems) * align_elems;
        narrow(off, "MoSR Metal tensor offset")
    };

    let state_a = alloc(pixels, dim)?;
    let state_b = alloc(pixels, dim)?;
    let norm_buf = alloc(pixels, dim)?;
    let dw_pair = alloc(pixels, 2 * dim)?;
    let gate_buf = alloc(pixels, fc2_cin_pad)?;
    let sc_buf = alloc(pixels, dim)?;
    let (up_buf, aux_buf) = match &p.upsampler {
        UpsamplerOffsets::Gps { up_ch, .. } => (alloc(pixels, (*up_ch).max(dim))?, -1),
        UpsamplerOffsets::Dys { off_lanes, .. } => {
            (alloc(out_px, dim)?, alloc(pixels, 2 * (*off_lanes))?)
        }
    };

    let is_f32 = precision == MetalPrecision::Fp32;
    let (stem_k, stem_tk) = if is_f32 {
        ("mosr_input_stem_norm_f32", "mosr_input_stem_norm_tiled_f32")
    } else {
        ("mosr_input_stem_norm_f16", "mosr_input_stem_norm_tiled_f16")
    };
    let mish_k = if is_f32 {
        "mosr_mish_f32"
    } else {
        "mosr_mish_f16"
    };
    let (sc0_k, sc0_tk) = if is_f32 {
        ("mosr_sc0_mish_f32", "mosr_sc0_mish_tiled_f32")
    } else {
        ("mosr_sc0_mish_f16", "mosr_sc0_mish_tiled_f16")
    };
    let (merge_k, merge_tk) = if is_f32 {
        ("mosr_tail_merge_sc11_f32", "mosr_tail_merge_sc11_tiled_f32")
    } else {
        ("mosr_tail_merge_sc11_f16", "mosr_tail_merge_sc11_tiled_f16")
    };
    let norm_k = if is_f32 {
        "mosr_norm_f32"
    } else {
        "mosr_norm_f16"
    };
    let fc1_k = match (precision, use_tensor_ops) {
        (MetalPrecision::Fp32, _) => "mosr_winograd_fc1_k16_f32",
        (MetalPrecision::Mixed, true) if dim % 32 == 0 => "mosr_mpp_winograd_fc1_k32_mixed",
        (MetalPrecision::Mixed, true) => "mosr_mpp_winograd_fc1_k16_mixed",
        (MetalPrecision::Mixed, false) if dim % 32 == 0 => "mosr_winograd_fc1_k32_mixed",
        (MetalPrecision::Mixed, false) => "mosr_winograd_fc1_k16_mixed",
        (MetalPrecision::Fp16, true) if dim % 32 == 0 => "mosr_mpp_winograd_fc1_k32_f16",
        (MetalPrecision::Fp16, true) => "mosr_mpp_winograd_fc1_k16_f16",
        (MetalPrecision::Fp16, false) if dim % 32 == 0 => "mosr_winograd_fc1_k32_f16",
        (MetalPrecision::Fp16, false) => "mosr_winograd_fc1_k16_f16",
    };
    let (dw_k, dw_groups, dw_threads) = if is_f32 {
        if k == 17 {
            (
                "mosr_dw_conv_k17_f32",
                [((dim / 2) * n * ((w + 31) / 32) * ((h + 15) / 16)) as usize, 1, 1],
                [128, 1, 1],
            )
        } else {
            (
                "mosr_dw_conv_k7_f32",
                [((dim / 4) * n * ((w + 31) / 32) * ((h + 7) / 8)) as usize, 1, 1],
                [64, 1, 1],
            )
        }
    } else if k == 17 {
        (
            "mosr_dw_conv_k17_f16",
            [((dim / 4) * n * ((w + 31) / 32) * ((h + 15) / 16)) as usize, 1, 1],
            [128, 1, 1],
        )
    } else {
        (
            "mosr_dw_conv_k7_f16",
            [((dim / 4) * n * ((w + 31) / 32) * ((h + 15) / 16)) as usize, 1, 1],
            [256, 1, 1],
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

    let mut ops = Vec::with_capacity(p.blocks.len() * 5 + 16);
    let push_wino = |ops: &mut Vec<DispatchOp>, x_off: i32, out_off: i32, cf: ConvOffsets| {
        ops.push(DispatchOp {
            kernel: wino_kernel(cf.cin),
            tiled_kernel: None,
            mode: OpMode::Standard,
            push: Push {
                offsets: [x_off, -1, -1, -1],
                channels: [cf.cin, 0, 0, 0],
                weights: [cf.wino, cf.b as i32, 0, 0],
                output_offset: out_off,
                output_channels: cf.cout,
                h,
                w,
                batch: n,
                kernel_size: 3,
                mixed,
                ..Push::default()
            },
            groups: wino_groups(n, h, w, cf.cout),
            threads: [128, 1, 1],
        });
    };
    let push_1x1 = |ops: &mut Vec<DispatchOp>, x_off: i32, out_off: i32, cf: ConvOffsets| {
        let m = pixels;
        let cout = cf.cout as usize;
        let cin = cf.cin as usize;
        let bm32 = if is_f32 { 64 } else { 128 };
        let (kernel, groups, threads) = if cout.is_multiple_of(64) && m.is_multiple_of(64) && cin.is_multiple_of(8) {
            let (k, th) = match precision {
                MetalPrecision::Fp32 => ("gaterv3_gemm_direct_f32_n64", 128),
                MetalPrecision::Mixed => ("gaterv3_gemm_direct_n64_mixed", 128),
                MetalPrecision::Fp16 => ("gaterv3_gemm_direct_n64_f16", 128),
            };
            (k, [(cout / 64) * (m / 64), 1, 1], [th, 1, 1])
        } else if cout.is_multiple_of(32) && m.is_multiple_of(bm32) && cin.is_multiple_of(8) {
            let (k, th) = match precision {
                MetalPrecision::Fp32 => ("gaterv3_gemm_direct_f32_n32", 64),
                MetalPrecision::Mixed => ("gaterv3_gemm_direct_n32_mixed", 128),
                MetalPrecision::Fp16 => ("gaterv3_gemm_direct_n32_f16", 128),
            };
            (k, [(cout / 32) * (m / bm32), 1, 1], [th, 1, 1])
        } else {
            let k = match precision {
                MetalPrecision::Fp32 => "gaterv3_conv_f32",
                MetalPrecision::Mixed => "gaterv3_conv_mixed",
                MetalPrecision::Fp16 => "gaterv3_conv_f16",
            };
            (k, [m.div_ceil(32) * cout.div_ceil(32), 1, 1], [8, 8, 1])
        };
        ops.push(DispatchOp {
            kernel,
            tiled_kernel: None,
            mode: OpMode::Standard,
            push: Push {
                offsets: [x_off, -1, -1, -1],
                channels: [cf.cin, 0, 0, 0],
                weights: [cf.w as i32, if cf.b == usize::MAX { -1 } else { cf.b as i32 }, 0, 0],
                output_offset: out_off,
                output_channels: cf.cout,
                h,
                w,
                batch: n,
                kernel_size: 1,
                mixed,
                ..Push::default()
            },
            groups,
            threads,
        });
    };

    let norm_g = [pixels.div_ceil(16), 1, 1];
    let mut x = state_a;
    if let Some(b0) = p.blocks.first() {
        ops.push(DispatchOp {
            kernel: stem_k,
            tiled_kernel: Some(stem_tk),
            mode: OpMode::RgbIn,
            push: Push {
                offsets: [0, -1, -1, x],
                channels: [3, 0, 0, 0],
                weights: [p.stem_w as i32, p.stem_b as i32, b0.norm_w as i32, b0.norm_b as i32],
                output_offset: norm_buf,
                output_channels: dim,
                h,
                w,
                batch: n,
                input_h: h,
                input_w: w,
                mixed,
                ..Push::default()
            },
            groups: norm_g,
            threads: [64, 1, 1],
        });
    } else {
        ops.push(DispatchOp {
            kernel: stem_k,
            tiled_kernel: Some(stem_tk),
            mode: OpMode::RgbIn,
            push: Push {
                offsets: [0, -1, -1, -1],
                channels: [3, 0, 0, 0],
                weights: [p.stem_w as i32, p.stem_b as i32, -1, -1],
                output_offset: x,
                output_channels: dim,
                h,
                w,
                batch: n,
                input_h: h,
                input_w: w,
                mixed,
                ..Push::default()
            },
            groups: norm_g,
            threads: [64, 1, 1],
        });
    }

    for (bi, b) in p.blocks.iter().enumerate() {
        ops.push(DispatchOp {
            kernel: fc1_k,
            tiled_kernel: None,
            mode: OpMode::Standard,
            push: Push {
                offsets: [norm_buf, gate_buf, dw_pair, -1],
                channels: [b.fc1.cin, fc2_cin_pad, 2 * plain, 0],
                weights: [b.fc1.wino, b.fc1.b as i32, 0, 0],
                output_offset: dw_pair,
                output_channels: b.fc1.cout,
                h,
                w,
                batch: n,
                kernel_size: 3,
                mixed,
                ..Push::default()
            },
            groups: wino_groups(n, h, w, b.fc1.cout),
            threads: [128, 1, 1],
        });
        ops.push(DispatchOp {
            kernel: dw_k,
            tiled_kernel: None,
            mode: OpMode::Standard,
            push: Push {
                offsets: [dw_pair, -1, -1, -1],
                channels: [2 * dim, dim, fc2_cin_pad, 0],
                weights: [b.dw_w as i32, b.dw_b as i32, plain, fc2_pad],
                output_offset: gate_buf,
                output_channels: fc2_cin_pad,
                h,
                w,
                batch: n,
                kernel_size: k,
                mixed,
                ..Push::default()
            },
            groups: dw_groups,
            threads: dw_threads,
        });
        push_wino(&mut ops, gate_buf, norm_buf, b.fc2);
        let next_x = if x == state_a { state_b } else { state_a };
        if let Some(nb) = p.blocks.get(bi + 1) {
            ops.push(DispatchOp {
                kernel: norm_k,
                tiled_kernel: None,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [norm_buf, x, -1, next_x],
                    channels: [dim, dim, 0, 0],
                    weights: [nb.norm_w as i32, nb.norm_b as i32, 0, 0],
                    output_offset: norm_buf,
                    output_channels: dim,
                    h,
                    w,
                    batch: n,
                    kind: 0,
                    mixed,
                    ..Push::default()
                },
                groups: norm_g,
                threads: [64, 1, 1],
            });
        } else {
            ops.push(DispatchOp {
                kernel: norm_k,
                tiled_kernel: None,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [norm_buf, x, -1, -1],
                    channels: [dim, dim, 0, 0],
                    output_offset: next_x,
                    output_channels: dim,
                    h,
                    w,
                    batch: n,
                    kind: 1,
                    mixed,
                    ..Push::default()
                },
                groups: norm_g,
                threads: [64, 1, 1],
            });
        }
        x = next_x;
    }

    // Tail: t0 (d->2d) + mish -> t1 (2d->d) + mish -> t2 (1x1 d->d)
    let mish_groups = |ch: i32| {
        let total = if is_f32 {
            pixels * (ch as usize)
        } else {
            (pixels * (ch as usize)) >> 2
        };
        [total.div_ceil(64), 1, 1]
    };
    let tail0_buf = dw_pair;
    push_wino(&mut ops, x, tail0_buf, p.tail0);
    ops.push(DispatchOp {
        kernel: mish_k,
        tiled_kernel: None,
        mode: OpMode::Standard,
        push: Push {
            offsets: [tail0_buf, -1, -1, -1],
            output_offset: tail0_buf,
            output_channels: 2 * dim,
            h,
            w,
            batch: n,
            mixed,
            ..Push::default()
        },
        groups: mish_groups(2 * dim),
        threads: [64, 1, 1],
    });
    push_wino(&mut ops, tail0_buf, norm_buf, p.tail1);
    ops.push(DispatchOp {
        kernel: mish_k,
        tiled_kernel: None,
        mode: OpMode::Standard,
        push: Push {
            offsets: [norm_buf, -1, -1, -1],
            output_offset: norm_buf,
            output_channels: dim,
            h,
            w,
            batch: n,
            mixed,
            ..Push::default()
        },
        groups: mish_groups(dim),
        threads: [64, 1, 1],
    });
    let t2_buf = if x == state_a { state_b } else { state_a };
    push_1x1(&mut ops, norm_buf, t2_buf, p.tail2);

    // Shortcut: sc0 (3->d + mish) -> sc1 (d->d) -> tail_merge_sc11
    ops.push(DispatchOp {
        kernel: sc0_k,
        tiled_kernel: Some(sc0_tk),
        mode: OpMode::RgbIn,
        push: Push {
            offsets: [0, -1, -1, -1],
            channels: [3, 0, 0, 0],
            weights: [p.sc0_w as i32, p.sc0_b as i32, 0, 0],
            output_offset: sc_buf,
            output_channels: dim,
            h,
            w,
            batch: n,
            input_h: h,
            input_w: w,
            mixed,
            ..Push::default()
        },
        groups: norm_g,
        threads: [64, 1, 1],
    });
    push_wino(&mut ops, sc_buf, norm_buf, p.sc1);
    ops.push(DispatchOp {
        kernel: merge_k,
        tiled_kernel: Some(merge_tk),
        mode: OpMode::RgbIn,
        push: Push {
            offsets: [t2_buf, norm_buf, 0, -1],
            channels: [dim, dim, 3, 0],
            weights: [p.sc11_w as i32, p.sc11_b as i32, 0, 0],
            output_offset: sc_buf,
            output_channels: dim,
            h,
            w,
            batch: n,
            input_h: h,
            input_w: w,
            mixed,
            ..Push::default()
        },
        groups: norm_g,
        threads: [64, 1, 1],
    });

    match &p.upsampler {
        UpsamplerOffsets::Gps { up, up_ch } => {
            push_wino(&mut ops, sc_buf, up_buf, *up);
            ops.push(DispatchOp {
                kernel: if is_f32 {
                    "mosr_shuffle_out_f32"
                } else {
                    "mosr_shuffle_out_f16"
                },
                tiled_kernel: None,
                mode: OpMode::RgbOut,
                push: Push {
                    offsets: [up_buf, -1, -1, -1],
                    weights: [s, 1, *up_ch, 0],
                    output_offset: 0,
                    output_channels: 3,
                    h: h_out,
                    w: w_out,
                    batch: n,
                    input_h: h,
                    input_w: w,
                    mixed,
                    ..Push::default()
                },
                groups: [(out_px * 3).div_ceil(64), 1, 1],
                threads: [64, 1, 1],
            });
        }
        UpsamplerOffsets::Dys {
            off,
            scope,
            off_lanes,
            groups,
            end_w,
            end_b,
        } => {
            let off_buf = aux_buf;
            let scope_buf = aux_buf + (pixels * (*off_lanes as usize)) as i32;
            push_1x1(&mut ops, sc_buf, off_buf, *off);
            push_1x1(&mut ops, sc_buf, scope_buf, *scope);
            let group_ch = dim / *groups;
            let vec_path = i32::from(group_ch % 4 == 0);
            let dys_total = if vec_path != 0 {
                out_px * ((dim / 4) as usize)
            } else {
                out_px * (dim as usize)
            };
            ops.push(DispatchOp {
                kernel: if is_f32 {
                    "mosr_dysample_f32"
                } else {
                    "mosr_dysample_f16"
                },
                tiled_kernel: None,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [sc_buf, off_buf, scope_buf, -1],
                    channels: [dim, *off_lanes, 0, 0],
                    weights: [s, *groups, group_ch, vec_path],
                    output_offset: up_buf,
                    output_channels: dim,
                    h: h_out,
                    w: w_out,
                    batch: n,
                    input_h: h,
                    input_w: w,
                    mixed,
                    ..Push::default()
                },
                groups: [dys_total.div_ceil(64), 1, 1],
                threads: [64, 1, 1],
            });
            ops.push(DispatchOp {
                kernel: if is_f32 {
                    "mosr_dys_end_f32"
                } else {
                    "mosr_dys_end_f16"
                },
                tiled_kernel: None,
                mode: OpMode::RgbOut,
                push: Push {
                    offsets: [up_buf, -1, -1, -1],
                    channels: [dim, 0, 0, 0],
                    weights: [*end_w as i32, *end_b as i32, 0, 0],
                    output_offset: 0,
                    output_channels: 3,
                    h: h_out,
                    w: w_out,
                    batch: n,
                    mixed,
                    ..Push::default()
                },
                groups: [out_px.div_ceil(64), 1, 1],
                threads: [64, 1, 1],
            });
        }
    }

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
    out_copy_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
    out_planar_tiled: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
}

fn encode_graph(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipelines: &[Retained<ProtocolObject<dyn MTLComputePipelineState>>],
    tiled_in_pipelines: &[Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>],
    bufs: GraphBuffers<'_>,
    graph: &CompiledGraph,
) {
    for ((op, pipeline), tiled_in) in graph.ops.iter().zip(pipelines).zip(tiled_in_pipelines) {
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
            OpMode::RgbIn => {
                if let (Some(tiled), Some(in_pipe)) = (bufs.tiled, tiled_in.as_ref()) {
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
                if op.kernel.contains("tail_merge") {
                    push.offsets[2] = (bufs.input_offset / 4) as i32;
                } else {
                    push.offsets[0] = (bufs.input_offset / 4) as i32;
                }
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
                    let pixels = (push.batch * push.h * push.w) as usize;
                    let groups = [pixels.div_ceil(64), 1, 1];
                    if tiled.skip_copy
                        && let Some(copy_pipe) = bufs.out_copy_tiled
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
                    if let Some(planar_pipe) = bufs.out_planar_tiled {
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

pub(in crate::kernels) struct MetalMosrSession {
    context: MetalContext,
    arch: Architecture,
    weights: PackedWeights,
    weights_buf: Buffer,
    precision: MetalPrecision,
    use_tensor_ops: bool,
    active: Option<CompiledGraph>,
    active_pipelines: Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    active_tiled_in: Vec<Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
    arena: Option<Buffer>,
    io_in: Option<Buffer>,
    io_out: Option<Buffer>,
    tiler: MetalTiler,
    setup_ms: [f64; 4],
}

impl MetalMosrSession {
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
        let mut tiled_in = Vec::with_capacity(graph.ops.len());
        for op in &graph.ops {
            pipelines.push(Retained::from(self.context.pipeline(op.kernel)?));
            tiled_in.push(match op.tiled_kernel {
                Some(k) => Some(Retained::from(self.context.pipeline(k)?)),
                None => None,
            });
        }
        ensure_private_buffer(&self.context, &mut self.arena, graph.arena_bytes)?;
        let in_bytes = (n as usize) * 3 * (h as usize) * (w as usize) * 4;
        let s = self.arch.scale as usize;
        let out_bytes = in_bytes * s * s;
        ensure_buffer(&self.context, &mut self.io_in, in_bytes)?;
        ensure_buffer(&self.context, &mut self.io_out, out_bytes)?;
        self.active = Some(graph);
        self.active_pipelines = pipelines;
        self.active_tiled_in = tiled_in;
        self.setup_ms[0] = start.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
}

impl KernelSession for MetalMosrSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "mosr",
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
        let (n, h, w) = checked_mosr_shape(self.arch, shape)?;
        let in_bytes = (n as u64) * 3 * (h as u64) * (w as u64) * 4;
        let s = self.arch.scale;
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
                shape: Shape::nchw(n as u32, 3, (h * s) as u32, (w * s) as u32),
                dtype: Dtype::Float32,
                bytes: out_bytes,
            },
        })
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let (n, h, w) = checked_mosr_shape(self.arch, shape)?;
        let graph = build_graph(&self.weights, self.precision, self.use_tensor_ops, n, h, w)?;
        let in_bytes = (n as u64) * 3 * (h as u64) * (w as u64) * 4;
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
        let (n, h, w) = checked_mosr_shape(self.arch, shape)?;
        self.prepare_internal(n, h, w)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let (n, h, w) = checked_mosr_shape(self.arch, shape)?;
        self.prepare_internal(n, h, w)?;
        let in_bytes = (n as usize) * 3 * (h as usize) * (w as usize) * 4;
        let s = self.arch.scale as usize;
        let out_bytes = in_bytes * s * s;
        self.io_in.as_mut().expect("prepared").contents_mut()[..in_bytes]
            .copy_from_slice(&input[..in_bytes]);

        let arena = self.arena.as_ref().expect("prepared");
        let io_in = self.io_in.as_ref().expect("prepared");
        let io_out = self.io_out.as_ref().expect("prepared");
        let graph = self.active.as_ref().expect("prepared");
        let pipelines = &self.active_pipelines;
        let tiled_in = &self.active_tiled_in;
        let weights_buf = &self.weights_buf;

        self.context.submit_and_wait(|cmd| {
            let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
                MetalError::Runtime("Failed to create Metal compute encoder for MoSR".into())
            })?;
            encode_graph(
                &encoder,
                pipelines,
                tiled_in,
                GraphBuffers {
                    arena,
                    weights: weights_buf,
                    input: io_in,
                    output: io_out,
                    input_offset: 0,
                    output_offset: 0,
                    tiled: None,
                    out_copy_tiled: None,
                    out_planar_tiled: None,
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
        let mut graph_tiled_in = Vec::with_capacity(plan.plan.groups.len());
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
            let (n, h, w) = checked_mosr_shape(self.arch, group.shape)?;
            let graph = build_graph(&self.weights, self.precision, self.use_tensor_ops, n, h, w)?;
            let mut pipes = Vec::with_capacity(graph.ops.len());
            let mut t_in = Vec::with_capacity(graph.ops.len());
            for op in &graph.ops {
                pipes.push(Retained::from(self.context.pipeline(op.kernel)?));
                t_in.push(match op.tiled_kernel {
                    Some(k) => Some(Retained::from(self.context.pipeline(k)?)),
                    None => None,
                });
            }
            let in_bytes = (n as usize) * 3 * (h as usize) * (w as usize) * 4;
            let s = self.arch.scale as usize;
            let out_bytes = in_bytes * s * s;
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
                tile_h: h,
                tile_w: w,
            });
            io_buffers.push(io_buf);
            graphs.push(graph);
            graph_pipelines.push(pipes);
            graph_tiled_in.push(t_in);
        }

        ensure_private_buffer(&self.context, &mut self.arena, max_arena)?;
        let arena = self.arena.as_ref().expect("allocated above");
        let weights_buf = &self.weights_buf;
        let io_refs: Vec<&Buffer> = io_buffers.iter().collect();

        let (copy_name, planar_name) = match (
            &self.weights.upsampler,
            self.precision == MetalPrecision::Fp32,
        ) {
            (UpsamplerOffsets::Gps { .. }, true) => (
                "mosr_shuffle_copy_tiled_f32",
                "mosr_shuffle_planar_tiled_f32",
            ),
            (UpsamplerOffsets::Gps { .. }, false) => (
                "mosr_shuffle_copy_tiled_f16",
                "mosr_shuffle_planar_tiled_f16",
            ),
            (UpsamplerOffsets::Dys { .. }, true) => (
                "mosr_dys_end_copy_tiled_f32",
                "mosr_dys_end_planar_tiled_f32",
            ),
            (UpsamplerOffsets::Dys { .. }, false) => (
                "mosr_dys_end_copy_tiled_f16",
                "mosr_dys_end_planar_tiled_f16",
            ),
        };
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
                    for ((op, pipeline), tiled_in) in graphs[model_idx]
                        .ops
                        .iter()
                        .zip(&graph_pipelines[model_idx])
                        .zip(&graph_tiled_in[model_idx])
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
                                OpMode::RgbIn => {
                                    if let Some(in_pipe) = tiled_in.as_ref() {
                                        push.more[0] = tiled.extract_record;
                                        unsafe {
                                            MetalContext::dispatch_with_bytes(
                                                &enc,
                                                in_pipe,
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
                                }
                                OpMode::RgbOut => {
                                    push.more[0] = tiled.extract_record;
                                    let pixels = (push.batch * push.h * push.w) as usize;
                                    let groups = [pixels.div_ceil(64), 1, 1];
                                    if tiled.skip_copy {
                                        push.scratch = 0;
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
                                                &out_planar_tiled,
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
                        let key = if op.kernel.contains("winograd")
                            || op.kernel.contains("gemm_direct")
                            || op.kernel.contains("conv_")
                        {
                            format!(
                                "{} {}->{}",
                                op.kernel, op.push.channels[0], op.push.output_channels
                            )
                        } else {
                            op.kernel.to_string()
                        };
                        let entry = by_key.entry(key).or_insert((0, 0.0));
                        entry.0 += 1;
                        entry.1 += ms;
                        total_ms += ms;
                    }
                    let mut rows: Vec<_> = by_key.into_iter().collect();
                    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
                    eprintln!(
                        "[mosr profile {}x{} {:?}] tile total={total_ms:.2} ms",
                        batch.tile_h, batch.tile_w, self.precision
                    );
                    for (k, (cnt, ms)) in rows {
                        eprintln!("  {:44} x{cnt:2}  {ms:7.2} ms  ({:5.1}%)", k, ms / total_ms * 100.0);
                    }
                }
                encode_graph(
                    encoder,
                    &graph_pipelines[model_idx],
                    &graph_tiled_in[model_idx],
                    GraphBuffers {
                        arena,
                        weights: weights_buf,
                        input: &io_buffers[model_idx],
                        output: &io_buffers[model_idx],
                        input_offset: batch.input_offset as usize,
                        output_offset: batch.output_offset as usize,
                        tiled: Some(tiled),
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
    if package.family != ModelFamily::MoSR || package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported MoSR model payload version".into(),
        ));
    }
    let arch = parse_architecture(package.section(1))?;
    let net = Network::build(arch, false, false, false);
    if !package.section(2).is_empty()
        || package.section(3).len() != net.bytes
        || package.section(4).len() != 32
    {
        return Err(InferError::InvalidArgument("Invalid MoSR package".into()));
    }
    let (dim, hidden, k) = (arch.d(), arch.hd(), arch.k());
    if dim > 128
        || !dim.is_multiple_of(16)
        || hidden <= dim
        || !(hidden - dim).is_multiple_of(4)
        || (k != 7 && k != 17)
    {
        return Err(InferError::InvalidArgument(
            "MoSR Metal requires dim <= 128 multiple of 16, plain hidden multiple of 4, and k=7 or 17".into(),
        ));
    }
    let use_tensor_ops = parse_tensor_ops(options)?;
    let precision = MetalPrecision::from_precision(options.precision);
    let (packed, weights) = pack_weights(arch, &net, package.section(3), precision)?;
    let context = MetalContext::open(options.device_id)?;
    check_tensor_ops(&context, use_tensor_ops)?;
    let weights_buf = context.new_private_buffer_with_data(&packed)?;
    Ok(Box::new(MetalMosrSession {
        context,
        arch,
        weights,
        weights_buf,
        precision,
        use_tensor_ops,
        active: None,
        active_pipelines: Vec::new(),
        active_tiled_in: Vec::new(),
        arena: None,
        io_in: None,
        io_out: None,
        tiler: MetalTiler::default(),
        setup_ms: [0.0; 4],
    }))
}
