//! Native Metal runtime for FiGSR (FP32, Mixed, and FP16) using Stockham FFT
//! in FP32 spectral buffers and fused `MetalTiler::run_fused` page I/O.

use std::time::Instant;

use half::f16;
use pemulih_gambar_common::binary::BinaryReader;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelFamily, ModelInfo, ModelPackage, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_metal::{
    Buffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLComputePipelineState,
    MetalContext, MetalError, ProtocolObject, Retained,
};

use super::memory::checked_shape;
use super::network::{Filter, Network};
use super::{CONFIGURATION, FEATURES, FOURIER, GROUP_BLOCKS, HIDDEN, SCALE};
use crate::error::{InferError, Result, narrow};
use crate::kernel::KernelSession;
use crate::kernels::metal::winograd::{
    append_ohwi_winograd_f16, check_tensor_ops, parse_tensor_ops,
};
use crate::kernels::metal::{MetalPrecision, Push, ensure_buffer, ensure_private_buffer};
use crate::metal_tiler::{MetalModelBatch, MetalTiler, TiledIo};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

const OP_PACK_RGB: i32 = 0;
const OP_PACK_BRANCHES: i32 = 1;
const OP_SILU_GATE: i32 = 2;
const OP_CONCAT3: i32 = 3;
const OP_SHUFFLE_RGB: i32 = 4;
const OP_MUL_BRANCHES: i32 = 5;

const NORM_ONLY: i32 = 0;
const NORM_RESIDUAL_PAIR: i32 = 1;
const NORM_RESIDUAL_ONLY: i32 = 2;

const STOCKHAM_DFT_ROWS: i32 = 0;
const STOCKHAM_DFT_COLS: i32 = 1;
const STOCKHAM_IDFT_COLS: i32 = 2;
const STOCKHAM_IDFT_ROWS_NORM: i32 = 3;

const SPATIAL_SQUARE: i32 = 0;
const SPATIAL_ROW: i32 = 1;
const SPATIAL_COLUMN: i32 = 2;

#[derive(Clone, Copy)]
struct BlockOffsets {
    norm: usize,
    spectral_norm: usize,
    inverse_norm: usize,
    expand_w: usize,
    expand_b: usize,
    expand_wino: Option<usize>,
    fpe_w: usize,
    fpe_b: usize,
    fdc_w: usize,
    fdc_b: usize,
    square_w: usize,
    square_b: usize,
    row_w: usize,
    row_b: usize,
    col_w: usize,
    col_b: usize,
    project_w: usize,
    project_b: usize,
    project_wino: Option<usize>,
}

struct PackedWeights {
    rgb: usize,
    head_w: usize,
    head_b: usize,
    blocks: Vec<BlockOffsets>,
    end_w: usize,
    end_b: usize,
    combine_w: usize,
    combine_b: usize,
    tail_w: usize,
    tail_b: usize,
}

fn ceil_div(value: i32, divisor: i32) -> i32 {
    (value - 1) / divisor + 1
}

fn factor_stockham(mut n: i32) -> Option<i32> {
    if n <= 1 || n > 528 {
        return None;
    }
    let mut factors = [1i32; 4];
    let mut count = 0usize;
    for &p in &[8, 4, 2, 3, 5, 7, 11, 13] {
        while n % p == 0 {
            if count == 4 {
                return None;
            }
            factors[count] = p;
            count += 1;
            n /= p;
        }
    }
    if n != 1 {
        return None;
    }
    Some(factors[0] | (factors[1] << 8) | (factors[2] << 16) | (factors[3] << 24))
}

fn validate_package(package: &ModelPackage, expected_bytes: usize) -> Result<()> {
    if package.family != ModelFamily::FiGSR || package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported FiGSR model payload version".into(),
        ));
    }
    let mut arch = BinaryReader::new(package.section(1));
    for expected in CONFIGURATION {
        if arch.read_u32()? != expected {
            return Err(InferError::InvalidArgument(
                "Unsupported FiGSR architecture".into(),
            ));
        }
    }
    if !arch.is_empty()
        || !package.section(2).is_empty()
        || package.section(4).len() != 32
        || package.section(3).len() != expected_bytes
    {
        return Err(InferError::InvalidArgument(
            "Invalid FiGSR metadata or weights".into(),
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
                    "FiGSR weights exceed the finite FP16 range".into(),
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
                    "FiGSR biases exceed the finite FP16 range".into(),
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

fn pack_filter(
    out: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    precision: MetalPrecision,
) -> Result<(usize, usize)> {
    let w_count =
        (f.cout as usize) * ((f.cin / f.groups) as usize) * (f.kh as usize) * (f.kw as usize);
    let w_vals = read_f32_slice(raw, f.weight, w_count);
    let b_vals = read_f32_slice(raw, f.bias, f.cout as usize);
    let w_off = push_conv_weights(out, &w_vals, precision)?;
    let b_off = push_conv_bias(out, &b_vals, precision)?;
    Ok((w_off, b_off))
}

fn pack_fpe(
    out: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    precision: MetalPrecision,
) -> Result<(usize, usize)> {
    // Reorder depthwise [cout=16, kh=3, kw=3, 1] -> [ky=3, kx=3, c=16]
    let c = f.cout as usize;
    let src = read_f32_slice(raw, f.weight, c * 9);
    let mut reordered = vec![0.0f32; c * 9];
    for oc in 0..c {
        for ky in 0..3 {
            for kx in 0..3 {
                reordered[(ky * 3 + kx) * c + oc] = src[(oc * 3 + ky) * 3 + kx];
            }
        }
    }
    let b_vals = read_f32_slice(raw, f.bias, c);
    let w_off = push_conv_weights(out, &reordered, precision)?;
    let b_off = push_f32_slice(out, &b_vals);
    Ok((w_off, b_off))
}

fn pack_spatial(
    out: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    precision: MetalPrecision,
) -> Result<(usize, usize)> {
    // Reorder [oc=8, kh, kw, ic=8] -> [ky, kx, ic=8, oc=8]
    let oc_n = f.cout as usize;
    let ic_n = f.cin as usize;
    let kh = f.kh as usize;
    let kw = f.kw as usize;
    let src = read_f32_slice(raw, f.weight, oc_n * kh * kw * ic_n);
    let mut reordered = vec![0.0f32; oc_n * kh * kw * ic_n];
    for oc in 0..oc_n {
        for ky in 0..kh {
            for kx in 0..kw {
                for ic in 0..ic_n {
                    let s_idx = ((oc * kh + ky) * kw + kx) * ic_n + ic;
                    let d_idx = ((ky * kw + kx) * ic_n + ic) * oc_n + oc;
                    reordered[d_idx] = src[s_idx];
                }
            }
        }
    }
    let b_vals = read_f32_slice(raw, f.bias, oc_n);
    let w_off = push_conv_weights(out, &reordered, precision)?;
    let b_off = push_f32_slice(out, &b_vals);
    Ok((w_off, b_off))
}

fn append_ohwi_winograd_f32_kc(
    src: &[u8],
    base: usize,
    cin: usize,
    cout: usize,
    out: &mut Vec<u8>,
) -> Result<i32> {
    // Store U[uv=16, cin, cout] so outer-product FP32 kernels load float4(cout) uniformly.
    let start = out.len().div_ceil(16) * 16;
    let slice_elems = cin * cout;
    out.resize(start + 16 * slice_elems * 4, 0);
    let read_f32 = |co: usize, ky: usize, kx: usize, ci: usize| {
        let idx = base + (((co * 3 + ky) * 3 + kx) * cin + ci) * 4;
        f32::from_le_bytes([src[idx], src[idx + 1], src[idx + 2], src[idx + 3]])
    };
    for co in 0..cout {
        for ci in 0..cin {
            let mut t = [[0.0f32; 3]; 4];
            for x in 0..3 {
                let (g0, g1, g2) = (
                    read_f32(co, 0, x, ci),
                    read_f32(co, 1, x, ci),
                    read_f32(co, 2, x, ci),
                );
                t[0][x] = g0;
                t[1][x] = 0.5 * (g0 + g1 + g2);
                t[2][x] = 0.5 * (g0 - g1 + g2);
                t[3][x] = g2;
            }
            for (u, tr) in t.iter().enumerate() {
                let (t0, t1, t2) = (tr[0], tr[1], tr[2]);
                let vals = [t0, 0.5 * (t0 + t1 + t2), 0.5 * (t0 - t1 + t2), t2];
                for (v, &val) in vals.iter().enumerate() {
                    let uv = u * 4 + v;
                    let dst = start + (uv * slice_elems + ci * cout + co) * 4;
                    out[dst..dst + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
        }
    }
    narrow(start, "Metal Winograd FP32 weight offset")
}

fn pack_filter_wino(
    out: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    precision: MetalPrecision,
) -> Result<(usize, usize, Option<usize>)> {
    let w_count =
        (f.cout as usize) * ((f.cin / f.groups) as usize) * (f.kh as usize) * (f.kw as usize);
    let w_vals = read_f32_slice(raw, f.weight, w_count);
    let b_vals = read_f32_slice(raw, f.bias, f.cout as usize);
    let wino_off = if precision == MetalPrecision::Fp32 {
        Some(
            append_ohwi_winograd_f32_kc(raw, f.weight, f.cin as usize, f.cout as usize, out)?
                as usize,
        )
    } else {
        let mut f16_bytes = Vec::with_capacity(w_vals.len() * 2);
        let mut ok = true;
        for &v in &w_vals {
            let h = f16::from_f32(v);
            if v.is_finite() && h.is_infinite() {
                ok = false;
                break;
            }
            f16_bytes.extend_from_slice(&h.to_le_bytes());
        }
        if ok {
            append_ohwi_winograd_f16(&f16_bytes, 0, f.cin as usize, f.cout as usize, out)?
                .map(|off| off as usize)
        } else {
            None
        }
    };
    let w_off = if wino_off.is_some() {
        0
    } else {
        push_conv_weights(out, &w_vals, precision)?
    };
    let b_off = push_conv_bias(out, &b_vals, precision)?;
    Ok((w_off, b_off, wino_off))
}

fn pack_weights(
    net: &Network,
    raw: &[u8],
    precision: MetalPrecision,
) -> Result<(Vec<u8>, PackedWeights)> {
    let mut bytes = Vec::with_capacity(net.bytes);
    let rgb = push_f32_slice(&mut bytes, &read_f32_slice(raw, net.rgb, 6));
    let (head_w, head_b) = pack_filter(&mut bytes, raw, net.head, precision)?;

    let mut blocks = Vec::with_capacity(net.blocks.len());
    for b in &net.blocks {
        let norm = push_f32_slice(
            &mut bytes,
            &read_f32_slice(raw, b.norm, (2 * FEATURES + 2) as usize),
        );
        let spectral_norm = push_f32_slice(
            &mut bytes,
            &read_f32_slice(raw, b.spectral_norm, (2 * 2 * FOURIER + 2) as usize),
        );
        let inverse_norm = push_f32_slice(
            &mut bytes,
            &read_f32_slice(raw, b.inverse_norm, (2 * FOURIER + 2) as usize),
        );
        let (expand_w, expand_b, expand_wino) =
            pack_filter_wino(&mut bytes, raw, b.expand, precision)?;
        let (fpe_w, fpe_b) = pack_fpe(&mut bytes, raw, b.fpe, precision)?;
        let fdc_w = push_conv_weights(
            &mut bytes,
            &read_f32_slice(raw, b.fdc.weight, (b.fdc.cout * b.fdc.cin) as usize),
            precision,
        )?;
        let fdc_b = push_f32_slice(
            &mut bytes,
            &read_f32_slice(raw, b.fdc.bias, b.fdc.cout as usize),
        );
        let (square_w, square_b) = pack_spatial(&mut bytes, raw, b.square, precision)?;
        let (row_w, row_b) = pack_spatial(&mut bytes, raw, b.row, precision)?;
        let (col_w, col_b) = pack_spatial(&mut bytes, raw, b.column, precision)?;
        let (project_w, project_b, project_wino) =
            pack_filter_wino(&mut bytes, raw, b.project, precision)?;
        blocks.push(BlockOffsets {
            norm,
            spectral_norm,
            inverse_norm,
            expand_w,
            expand_b,
            expand_wino,
            fpe_w,
            fpe_b,
            fdc_w,
            fdc_b,
            square_w,
            square_b,
            row_w,
            row_b,
            col_w,
            col_b,
            project_w,
            project_b,
            project_wino,
        });
    }

    let (end_w, end_b) = pack_filter(&mut bytes, raw, net.end, precision)?;
    let (combine_w, combine_b) = pack_filter(&mut bytes, raw, net.combine, precision)?;
    let (tail_w, tail_b) = pack_filter(&mut bytes, raw, net.tail, precision)?;

    Ok((
        bytes,
        PackedWeights {
            rgb,
            head_w,
            head_b,
            blocks,
            end_w,
            end_b,
            combine_w,
            combine_b,
            tail_w,
            tail_b,
        },
    ))
}

#[derive(Clone, Copy)]
enum OpMode {
    /// Standard `[arena, weights, input, output]` bindings.
    Standard,
    /// Spectral `[arena, weights, spectral, unused]` bindings.
    Spectral,
    /// `OP_PACK_RGB` (fusable with `MetalTiler::run_fused`).
    PackRgb,
    /// `OP_SHUFFLE_RGB` (fusable with `MetalTiler::run_fused`).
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
    spectral_bytes: usize,
}

fn ops_kernel(p: MetalPrecision) -> &'static str {
    match p {
        MetalPrecision::Fp32 => "figsr_ops_f32",
        MetalPrecision::Mixed | MetalPrecision::Fp16 => "figsr_ops_f16",
    }
}

fn norm_kernel(p: MetalPrecision) -> &'static str {
    match p {
        MetalPrecision::Fp32 => "figsr_norm_f32",
        MetalPrecision::Mixed | MetalPrecision::Fp16 => "figsr_norm_f16",
    }
}

fn fft_kernel(p: MetalPrecision) -> &'static str {
    match p {
        MetalPrecision::Fp32 => "figsr_fft_stockham_f32",
        MetalPrecision::Mixed | MetalPrecision::Fp16 => "figsr_fft_stockham_f16",
    }
}

fn fpe_kernel(p: MetalPrecision) -> &'static str {
    match p {
        MetalPrecision::Fp32 => "figsr_spectral_fpe_f32",
        MetalPrecision::Mixed | MetalPrecision::Fp16 => "figsr_spectral_fpe_f16",
    }
}

fn spatial_kernel(p: MetalPrecision) -> &'static str {
    match p {
        MetalPrecision::Fp32 => "figsr_spatial_conv_f32",
        MetalPrecision::Mixed | MetalPrecision::Fp16 => "figsr_spatial_conv_f16",
    }
}

fn wino_expand_kernel(p: MetalPrecision, use_tensor_ops: bool) -> (&'static str, usize) {
    match (p, use_tensor_ops) {
        (MetalPrecision::Fp32, _) => ("figsr_winograd_expand_f32", 320),
        (MetalPrecision::Mixed, true) => ("figsr_mpp_winograd_expand_mixed", 128),
        (MetalPrecision::Fp16, true) => ("figsr_mpp_winograd_expand_f16", 128),
        (MetalPrecision::Mixed, false) => ("figsr_winograd_expand_mixed", 320),
        (MetalPrecision::Fp16, false) => ("figsr_winograd_expand_f16", 320),
    }
}

fn wino_project_kernel(p: MetalPrecision, use_tensor_ops: bool) -> (&'static str, usize) {
    match (p, use_tensor_ops) {
        (MetalPrecision::Fp32, _) => ("figsr_winograd_project_f32", 128),
        (MetalPrecision::Mixed, true) => ("figsr_mpp_winograd_project_mixed", 128),
        (MetalPrecision::Fp16, true) => ("figsr_mpp_winograd_project_f16", 128),
        (MetalPrecision::Mixed, false) => ("figsr_winograd_project_mixed", 128),
        (MetalPrecision::Fp16, false) => ("figsr_winograd_project_f16", 128),
    }
}

fn build_graph(
    p: &PackedWeights,
    precision: MetalPrecision,
    use_tensor_ops: bool,
    n: i32,
    h: i32,
    w: i32,
) -> Result<CompiledGraph> {
    let ph = h + 8 + h % 2;
    let pw = w + 8 + w % 2;
    let bins = pw / 2 + 1;

    let w_factors = factor_stockham(pw)
        .filter(|_| pw <= 264)
        .ok_or(InferError::Unimplemented(
            "FiGSR Metal requires padded width <= 264 with Stockham factors",
        ))?;
    let h_factors = factor_stockham(ph).ok_or(InferError::Unimplemented(
        "FiGSR Metal requires padded height with Stockham factors",
    ))?;

    let elem_bytes = precision.element_bytes();
    let align_elems = (16 / elem_bytes).max(1);
    let pad_pixels = (n as usize) * (ph as usize) * (pw as usize);
    let mixed = precision.mixed_flag();

    let mut arena_elems = 0usize;
    let mut alloc = |ch: i32| -> Result<i32> {
        let off = arena_elems;
        let elems = pad_pixels
            .checked_mul(ch as usize)
            .ok_or_else(|| InferError::OutOfMemory("FiGSR Metal arena overflow".into()))?;
        arena_elems += elems.div_ceil(align_elems) * align_elems;
        narrow(off, "FiGSR Metal tensor offset")
    };

    // Spatial arena slots (non-overlapping across live lifetimes).
    let pad = alloc(8)?;
    let stem = alloc(FEATURES)?;
    let state_a = alloc(FEATURES)?;
    let state_b = alloc(FEATURES)?;
    let middle = alloc(FEATURES)?;
    let norm_in = alloc(FEATURES)?;
    let all_exp_wino = p.blocks.iter().all(|b| b.expand_wino.is_some());
    let all_proj_wino = p.blocks.iter().all(|b| b.project_wino.is_some());
    let (exp, g_buf, v_buf, b_in, branches, gate) = if all_exp_wino {
        // g_buf(80) and v_buf(48) are contiguous (128ch >= 96ch for Concat3).
        let g = alloc(HIDDEN)?;
        let v = alloc(FEATURES + 16)?; // 48ch
        let bi = alloc(4 * FOURIER)?; // 4 contiguous 8ch branch inputs
        (g, g, v, bi, 0, g)
    } else {
        let e = alloc(2 * HIDDEN)?; // 160ch (also holds 96ch `cat` after blocks finish)
        let br = alloc(4 * FOURIER)?;
        let g = alloc(HIDDEN)?;
        (e, e, e, 0, br, g)
    };
    let inv_norm = alloc(FOURIER)?;
    let sq = alloc(FOURIER)?;
    let row = alloc(FOURIER)?;
    let col = alloc(FOURIER)?;
    let update = if all_proj_wino { 0 } else { alloc(FEATURES)? };
    let tail_buf = sq; // 16ch fits over sq(8) + row(8) once final convs run.
    let br_stride: i32 = narrow(pad_pixels * (FOURIER as usize), "FiGSR branch stride")?;

    // Spectral FP32 ping-pong buffer: two `[N, ph, bins, 16]` float planes.
    let spec_elems = (n as usize) * (ph as usize) * (bins as usize) * (2 * 2 * FOURIER as usize);
    let spec_stride = spec_elems.div_ceil(4) * 4;
    let spec_a = 0i32;
    let spec_b = narrow(spec_stride, "FiGSR Metal spectral offset")?;
    let spectral_bytes = spec_stride * 2 * 4;

    let mut ops = Vec::with_capacity(96);
    let push_conv = |ops: &mut Vec<DispatchOp>,
                     x_off: i32,
                     x_c: i32,
                     out_off: i32,
                     cout: i32,
                     k: i32,
                     w_off: usize,
                     b_off: usize| {
        let mut push = Push {
            output_offset: out_off,
            output_channels: cout,
            h: ph,
            w: pw,
            batch: n,
            input_h: ph,
            input_w: pw,
            kernel_size: k,
            mixed,
            ..Push::default()
        };
        push.offsets[0] = x_off;
        push.channels[0] = x_c;
        push.weights[0] = w_off as i32;
        push.weights[1] = b_off as i32;
        let m = (n * ph * pw) as usize;
        let (kernel, bn, bm, threads) = match (precision, k, cout) {
            (MetalPrecision::Fp32, 3, c) if c <= 32 => ("gaterv3_conv3_sg_f32_n32", 32, 64, 64),
            (MetalPrecision::Fp32, 3, c) if c >= 128 => ("gaterv3_conv3_sg_f32_n128", 128, 64, 256),
            (MetalPrecision::Fp32, 3, _) => ("gaterv3_conv3_sg_f32_n64", 64, 64, 128),
            (MetalPrecision::Fp32, _, _) => {
                let groups = ceil_div(cout, 32) as usize * m.div_ceil(32);
                ops.push(DispatchOp {
                    kernel: "gaterv3_conv_f32",
                    mode: OpMode::Standard,
                    push,
                    groups,
                    threads: [8, 8, 1],
                });
                return;
            }
            (MetalPrecision::Mixed, 1, c) if c <= 32 => ("gaterv3_gemm_sg_n32_mixed", 32, 128, 128),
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
            (MetalPrecision::Mixed, 3, _) => ("gaterv3_conv3_sg_mixed", 64, 64, 128),
            (MetalPrecision::Fp16, 1, c) if c <= 32 => ("gaterv3_gemm_sg_n32_f16", 32, 128, 128),
            (MetalPrecision::Fp16, 1, c) if c >= 128 => ("gaterv3_gemm_sg_n128_f16", 128, 64, 256),
            (MetalPrecision::Fp16, 1, _) => ("gaterv3_gemm_sg_f16", 64, 64, 128),
            (MetalPrecision::Fp16, 3, c) if c <= 32 => ("gaterv3_conv3_sg_n32_f16", 32, 128, 128),
            (MetalPrecision::Fp16, 3, c) if c >= 128 => ("gaterv3_conv3_sg_n128_f16", 128, 64, 256),
            (MetalPrecision::Fp16, 3, _) => ("gaterv3_conv3_sg_f16", 64, 64, 128),
            _ => unreachable!(),
        };
        let groups = (cout as usize).div_ceil(bn) * m.div_ceil(bm);
        ops.push(DispatchOp {
            kernel,
            mode: OpMode::Standard,
            push,
            groups,
            threads: [threads, 1, 1],
        });
    };

    let norm_groups = ceil_div(n * ph * pw, 8) as usize;
    let col_groups = (n * ceil_div(ph, 8) * ceil_div(bins, 16)) as usize;
    let spatial_sq_groups = (n * ceil_div(ph, 16) * ceil_div(pw, 16)) as usize;
    let spatial16_groups = (n * ceil_div(ph, 8) * ceil_div(pw, 16)) as usize;
    let spatial_row_groups = (n * ceil_div(ph, 4) * ceil_div(pw, 32)) as usize;
    let stockham_col_stride = if ph <= 264 { 2 } else { 1 };
    let stockham_col_groups = (n * ceil_div(bins, stockham_col_stride) * 4) as usize;

    // PackRgb
    ops.push(DispatchOp {
        kernel: ops_kernel(precision),
        mode: OpMode::PackRgb,
        push: Push {
            offsets: [0, -1, -1, -1],
            channels: [3, 0, 0, 0],
            weights: [p.rgb as i32, 0, 0, 0],
            output_offset: pad,
            output_channels: 8,
            h: ph,
            w: pw,
            batch: n,
            kind: OP_PACK_RGB,
            input_h: h,
            input_w: w,
            mixed,
            ..Push::default()
        },
        groups: ceil_div(n * ph * pw, 64) as usize,
        threads: [64, 1, 1],
    });

    // head: 8 -> 32 -> stem
    push_conv(&mut ops, pad, 8, stem, FEATURES, 3, p.head_w, p.head_b);

    // norm(stem) -> norm_in
    ops.push(DispatchOp {
        kernel: norm_kernel(precision),
        mode: OpMode::Standard,
        push: Push {
            offsets: [stem, -1, -1, -1],
            channels: [FEATURES, 0, 0, 0],
            weights: [p.blocks[0].norm as i32, 0, 0, 0],
            output_offset: norm_in,
            output_channels: FEATURES,
            h: ph,
            w: pw,
            batch: n,
            kind: NORM_ONLY,
            mixed,
            ..Push::default()
        },
        groups: norm_groups,
        threads: [64, 1, 1],
    });

    let wino_groups = (n * ceil_div(ceil_div(ph, 2), 4) * ceil_div(ceil_div(pw, 2), 4)) as usize;
    let wino_proj_groups = if use_tensor_ops && precision != MetalPrecision::Fp32 {
        (n * ceil_div(ceil_div(ph, 2), 2) * ceil_div(ceil_div(pw, 2), 4)) as usize
    } else {
        wino_groups
    };
    let mut state = stem;
    for (bi, b) in p.blocks.iter().enumerate() {
        // expand: 32 -> 160 (split into g_buf[80]+v_buf[48]+b_in[4x8] with fused SiLU when all blocks use Winograd)
        let (fft_in, fft_ch, fft_off, sp_ch, sq_in, sq_off, row_in, row_off, col_in, col_off) =
            if all_exp_wino {
                (
                    b_in,
                    FOURIER,
                    0,
                    FOURIER,
                    b_in + br_stride,
                    0,
                    b_in + 2 * br_stride,
                    0,
                    b_in + 3 * br_stride,
                    0,
                )
            } else {
                (
                    exp,
                    2 * HIDDEN,
                    128,
                    2 * HIDDEN,
                    exp,
                    136,
                    exp,
                    144,
                    exp,
                    152,
                )
            };
        if let Some(wino_off) = b.expand_wino {
            let (kernel, threads) = wino_expand_kernel(precision, use_tensor_ops);
            ops.push(DispatchOp {
                kernel,
                mode: OpMode::Standard,
                push: Push {
                    offsets: if all_exp_wino {
                        [norm_in, v_buf, b_in, -1]
                    } else {
                        [norm_in, -1, -1, -1]
                    },
                    channels: [FEATURES, 0, 0, 0],
                    weights: [wino_off as i32, b.expand_b as i32, 0, 0],
                    output_offset: if all_exp_wino { g_buf } else { exp },
                    output_channels: 2 * HIDDEN,
                    h: ph,
                    w: pw,
                    batch: n,
                    kernel_size: 3,
                    mixed,
                    scratch: i32::from(all_exp_wino),
                    ..Push::default()
                },
                groups: wino_groups,
                threads: [threads, 1, 1],
            });
        } else {
            push_conv(
                &mut ops,
                norm_in,
                FEATURES,
                exp,
                2 * HIDDEN,
                3,
                b.expand_w,
                b.expand_b,
            );
        }

        // FFT rows: 8 real ch -> spec_a
        ops.push(DispatchOp {
            kernel: fft_kernel(precision),
            mode: OpMode::Spectral,
            push: Push {
                offsets: [fft_in, -1, -1, -1],
                channels: [fft_ch, 0, 0, 0],
                output_offset: spec_a,
                output_channels: 2 * 2 * FOURIER,
                h: ph,
                w: bins,
                batch: n,
                kind: STOCKHAM_DFT_ROWS,
                input_w: pw,
                channel_offset: fft_off,
                mixed,
                scratch: w_factors,
                ..Push::default()
            },
            groups: (n * ph) as usize,
            threads: [128, 1, 1],
        });

        // FFT cols: spec_a -> spec_b
        ops.push(DispatchOp {
            kernel: fft_kernel(precision),
            mode: OpMode::Spectral,
            push: Push {
                offsets: [spec_a, -1, -1, -1],
                channels: [2 * 2 * FOURIER, 0, 0, 0],
                output_offset: spec_b,
                output_channels: 2 * 2 * FOURIER,
                h: ph,
                w: bins,
                batch: n,
                kind: STOCKHAM_DFT_COLS,
                input_w: stockham_col_stride,
                mixed,
                scratch: h_factors,
                ..Push::default()
            },
            groups: stockham_col_groups,
            threads: [128, 1, 1],
        });

        // SpectralNorm: spec_b -> spec_a
        ops.push(DispatchOp {
            kernel: "figsr_spectral_norm",
            mode: OpMode::Spectral,
            push: Push {
                offsets: [spec_b, -1, -1, -1],
                channels: [2 * 2 * FOURIER, 0, 0, 0],
                weights: [b.spectral_norm as i32, 0, 0, 0],
                output_offset: spec_a,
                output_channels: 2 * 2 * FOURIER,
                h: ph,
                w: bins,
                batch: n,
                mixed,
                ..Push::default()
            },
            groups: ceil_div(n * ph * bins, 16) as usize,
            threads: [64, 1, 1],
        });

        // SpectralFpe: spec_a -> spec_b
        ops.push(DispatchOp {
            kernel: fpe_kernel(precision),
            mode: OpMode::Spectral,
            push: Push {
                offsets: [spec_a, -1, -1, -1],
                channels: [2 * 2 * FOURIER, 0, 0, 0],
                weights: [
                    b.fpe_w as i32,
                    b.fpe_b as i32,
                    b.fdc_w as i32,
                    b.fdc_b as i32,
                ],
                output_offset: spec_b,
                output_channels: 2 * 2 * FOURIER,
                h: ph,
                w: bins,
                batch: n,
                mixed,
                ..Push::default()
            },
            groups: col_groups,
            threads: [16, 8, 1],
        });

        // IFFT cols: spec_b -> spec_a
        ops.push(DispatchOp {
            kernel: fft_kernel(precision),
            mode: OpMode::Spectral,
            push: Push {
                offsets: [spec_b, -1, -1, -1],
                channels: [2 * 2 * FOURIER, 0, 0, 0],
                output_offset: spec_a,
                output_channels: 2 * 2 * FOURIER,
                h: ph,
                w: bins,
                batch: n,
                kind: STOCKHAM_IDFT_COLS,
                input_w: stockham_col_stride,
                mixed,
                scratch: h_factors,
                ..Push::default()
            },
            groups: stockham_col_groups,
            threads: [128, 1, 1],
        });

        // IFFT rows + inverse norm: spec_a -> inv_norm (8ch)
        ops.push(DispatchOp {
            kernel: fft_kernel(precision),
            mode: OpMode::Spectral,
            push: Push {
                offsets: [spec_a, -1, -1, -1],
                channels: [2 * 2 * FOURIER, 0, 0, 0],
                weights: [b.inverse_norm as i32, 0, 0, 0],
                output_offset: inv_norm,
                output_channels: FOURIER,
                h: ph,
                w: pw,
                batch: n,
                kind: STOCKHAM_IDFT_ROWS_NORM,
                input_w: bins,
                mixed,
                scratch: w_factors,
                ..Push::default()
            },
            groups: (n * ph) as usize,
            threads: [128, 1, 1],
        });

        // Spatial branches: square (13x13), row (1x17), column (17x1)
        for (kind, in_off, ch_off, w_off, b_off, out_off, groups) in [
            (
                SPATIAL_SQUARE,
                sq_in,
                sq_off,
                b.square_w,
                b.square_b,
                sq,
                spatial_sq_groups,
            ),
            (
                SPATIAL_ROW,
                row_in,
                row_off,
                b.row_w,
                b.row_b,
                row,
                spatial_row_groups,
            ),
            (
                SPATIAL_COLUMN,
                col_in,
                col_off,
                b.col_w,
                b.col_b,
                col,
                spatial16_groups,
            ),
        ] {
            let (skernel, sthreads) = if kind == SPATIAL_SQUARE && precision != MetalPrecision::Fp32 {
                ("figsr_spatial_sq13_sg_f16", [256, 1, 1])
            } else {
                (spatial_kernel(precision), [16, 8, 1])
            };
            ops.push(DispatchOp {
                kernel: skernel,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [in_off, -1, -1, -1],
                    channels: [sp_ch, 0, 0, 0],
                    weights: [w_off as i32, b_off as i32, 0, 0],
                    output_offset: out_off,
                    output_channels: FOURIER,
                    h: ph,
                    w: pw,
                    batch: n,
                    kind,
                    channel_offset: ch_off,
                    mixed,
                    ..Push::default()
                },
                groups,
                threads: sthreads,
            });
        }

        if all_exp_wino {
            // MulBranchesInPlace: g_buf[80] *= [v_buf(48), inv_norm(8), sq(8), row(8), col(8)]
            ops.push(DispatchOp {
                kernel: ops_kernel(precision),
                mode: OpMode::Standard,
                push: Push {
                    offsets: [v_buf, inv_norm, sq, row],
                    channels: [48, FOURIER, FOURIER, FOURIER],
                    output_offset: g_buf,
                    output_channels: HIDDEN,
                    h: ph,
                    w: pw,
                    batch: n,
                    kind: OP_MUL_BRANCHES,
                    mixed,
                    scratch: 1,
                    more: [col, 0, 0, 0, 0, 0, 0, 0],
                    ..Push::default()
                },
                groups: ceil_div(n * ph * pw, 16) as usize,
                threads: [64, 1, 1],
            });
        } else {
            // PackBranches: 4x 8ch -> 32ch
            ops.push(DispatchOp {
                kernel: ops_kernel(precision),
                mode: OpMode::Standard,
                push: Push {
                    offsets: [inv_norm, sq, row, col],
                    channels: [FOURIER; 4],
                    output_offset: branches,
                    output_channels: 4 * FOURIER,
                    h: ph,
                    w: pw,
                    batch: n,
                    kind: OP_PACK_BRANCHES,
                    mixed,
                    ..Push::default()
                },
                groups: ceil_div(n * ph * pw, 32) as usize,
                threads: [64, 1, 1],
            });

            // SiluGate: (exp[160], branches[32]) -> gate[80]
            ops.push(DispatchOp {
                kernel: ops_kernel(precision),
                mode: OpMode::Standard,
                push: Push {
                    offsets: [exp, branches, -1, -1],
                    channels: [2 * HIDDEN, 4 * FOURIER, 0, 0],
                    output_offset: gate,
                    output_channels: HIDDEN,
                    h: ph,
                    w: pw,
                    batch: n,
                    kind: OP_SILU_GATE,
                    mixed,
                    ..Push::default()
                },
                groups: ceil_div(n * ph * pw, 16) as usize,
                threads: [64, 1, 1],
            });
        }

        // project: 80 -> 32 (fused residual add when Winograd is active)
        let next_state = if bi + 1 < p.blocks.len() {
            if bi + 1 == GROUP_BLOCKS as usize {
                middle
            } else if state == state_a {
                state_b
            } else {
                state_a
            }
        } else {
            state_a
        };

        if let Some(wino_off) = b.project_wino {
            let (kernel, threads) = wino_project_kernel(precision, use_tensor_ops);
            ops.push(DispatchOp {
                kernel,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [gate, state, -1, -1],
                    channels: [HIDDEN, FEATURES, 0, 0],
                    weights: [wino_off as i32, b.project_b as i32, 0, 0],
                    output_offset: next_state,
                    output_channels: FEATURES,
                    h: ph,
                    w: pw,
                    batch: n,
                    kernel_size: 3,
                    mixed,
                    ..Push::default()
                },
                groups: wino_proj_groups,
                threads: [threads, 1, 1],
            });
            if bi + 1 < p.blocks.len() {
                ops.push(DispatchOp {
                    kernel: norm_kernel(precision),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [next_state, -1, -1, -1],
                        channels: [FEATURES, 0, 0, 0],
                        weights: [p.blocks[bi + 1].norm as i32, 0, 0, 0],
                        output_offset: norm_in,
                        output_channels: FEATURES,
                        h: ph,
                        w: pw,
                        batch: n,
                        kind: NORM_ONLY,
                        mixed,
                        ..Push::default()
                    },
                    groups: norm_groups,
                    threads: [64, 1, 1],
                });
            }
            state = next_state;
        } else {
            push_conv(
                &mut ops,
                gate,
                HIDDEN,
                update,
                FEATURES,
                3,
                b.project_w,
                b.project_b,
            );
            if bi + 1 < p.blocks.len() {
                ops.push(DispatchOp {
                    kernel: norm_kernel(precision),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [state, update, -1, next_state],
                        channels: [FEATURES, FEATURES, 0, 0],
                        weights: [p.blocks[bi + 1].norm as i32, 0, 0, 0],
                        output_offset: norm_in,
                        output_channels: FEATURES,
                        h: ph,
                        w: pw,
                        batch: n,
                        kind: NORM_RESIDUAL_PAIR,
                        mixed,
                        ..Push::default()
                    },
                    groups: norm_groups,
                    threads: [64, 1, 1],
                });
            } else {
                ops.push(DispatchOp {
                    kernel: norm_kernel(precision),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [state, update, -1, -1],
                        channels: [FEATURES, FEATURES, 0, 0],
                        output_offset: state_a,
                        output_channels: FEATURES,
                        h: ph,
                        w: pw,
                        batch: n,
                        kind: NORM_RESIDUAL_ONLY,
                        mixed,
                        ..Push::default()
                    },
                    groups: norm_groups,
                    threads: [64, 1, 1],
                });
            }
            state = next_state;
        }
    }

    // end: 32 -> 32 -> norm_in
    push_conv(
        &mut ops, state, FEATURES, norm_in, FEATURES, 3, p.end_w, p.end_b,
    );

    // Concat3(end, stem, middle) -> exp (first 96ch of 160ch slot)
    ops.push(DispatchOp {
        kernel: ops_kernel(precision),
        mode: OpMode::Standard,
        push: Push {
            offsets: [norm_in, stem, middle, -1],
            channels: [FEATURES, FEATURES, FEATURES, 0],
            output_offset: exp,
            output_channels: 3 * FEATURES,
            h: ph,
            w: pw,
            batch: n,
            kind: OP_CONCAT3,
            mixed,
            ..Push::default()
        },
        groups: ceil_div(n * ph * pw, 8) as usize,
        threads: [64, 1, 1],
    });

    // combine: 96 -> 32 -> state_b
    push_conv(
        &mut ops,
        exp,
        3 * FEATURES,
        state_b,
        FEATURES,
        1,
        p.combine_w,
        p.combine_b,
    );

    // tail: 32 -> 16 -> tail_buf
    push_conv(
        &mut ops, state_b, FEATURES, tail_buf, 16, 3, p.tail_w, p.tail_b,
    );

    // ShuffleRestoreRgb: [N, ph, pw, 16] -> planar FP32 RGB 2x (or fused uint8 page for ov=0)
    let out_h = h * SCALE;
    let out_w = w * SCALE;
    let out_elems = n * 3 * out_h * out_w;
    ops.push(DispatchOp {
        kernel: ops_kernel(precision),
        mode: OpMode::ShuffleRgb,
        push: Push {
            offsets: [tail_buf, -1, -1, -1],
            channels: [16, 0, 0, 0],
            weights: [p.rgb as i32, 0, 0, 0],
            output_offset: 0,
            output_channels: 3,
            h: out_h,
            w: out_w,
            batch: n,
            kind: OP_SHUFFLE_RGB,
            input_h: ph,
            input_w: pw,
            mixed,
            ..Push::default()
        },
        groups: ceil_div(out_elems, 64) as usize,
        threads: [64, 1, 1],
    });

    Ok(CompiledGraph {
        n,
        h,
        w,
        ops,
        arena_bytes: arena_elems * elem_bytes,
        spectral_bytes,
    })
}

struct GraphBuffers<'a> {
    arena: &'a Buffer,
    weights: &'a Buffer,
    spectral: &'a Buffer,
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
            OpMode::Spectral => unsafe {
                MetalContext::dispatch_with_bytes(
                    encoder,
                    pipeline,
                    &[
                        bufs.arena.raw(),
                        bufs.weights.raw(),
                        bufs.spectral.raw(),
                        bufs.spectral.raw(),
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

pub(in crate::kernels) struct MetalFigsrSession {
    context: MetalContext,
    weights: PackedWeights,
    weights_buf: Buffer,
    precision: MetalPrecision,
    use_tensor_ops: bool,
    active: Option<CompiledGraph>,
    active_pipelines: Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    arena: Option<Buffer>,
    spectral: Option<Buffer>,
    io_in: Option<Buffer>,
    io_out: Option<Buffer>,
    tiler: MetalTiler,
    setup_ms: [f64; 4],
}

impl MetalFigsrSession {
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
        ensure_private_buffer(&self.context, &mut self.spectral, graph.spectral_bytes)?;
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

impl KernelSession for MetalFigsrSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "figsr",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 2,
            minimum: 6,
            internal_border: 8,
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
                graph.spectral_bytes as u64,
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
        let spectral = self.spectral.as_ref().expect("prepared");
        let io_in = self.io_in.as_ref().expect("prepared");
        let io_out = self.io_out.as_ref().expect("prepared");
        let graph = self.active.as_ref().expect("prepared");
        let pipelines = &self.active_pipelines;
        let weights_buf = &self.weights_buf;

        self.context.submit_and_wait(|cmd| {
            let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
                MetalError::Runtime("Failed to create Metal compute encoder for FiGSR".into())
            })?;
            encode_graph(
                &encoder,
                pipelines,
                GraphBuffers {
                    arena,
                    weights: weights_buf,
                    spectral,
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
        let mut graph_pipelines: Vec<Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>> =
            Vec::with_capacity(plan.plan.groups.len());
        let mut model_batches = Vec::with_capacity(plan.plan.groups.len());
        let mut io_buffers = Vec::with_capacity(plan.plan.groups.len());
        let mut max_arena = 0usize;
        let mut max_spectral = 0usize;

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
            max_spectral = max_spectral.max(graph.spectral_bytes);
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
        ensure_private_buffer(&self.context, &mut self.spectral, max_spectral)?;
        let arena = self.arena.as_ref().expect("allocated above");
        let spectral = self.spectral.as_ref().expect("allocated above");
        let weights_buf = &self.weights_buf;
        let io_refs: Vec<&Buffer> = io_buffers.iter().collect();

        let pack_tiled_name = if self.precision == MetalPrecision::Fp32 {
            "figsr_pack_tiled_f32"
        } else {
            "figsr_pack_tiled_f16"
        };
        let shuffle_copy_name = if self.precision == MetalPrecision::Fp32 {
            "figsr_shuffle_copy_tiled_f32"
        } else {
            "figsr_shuffle_copy_tiled_f16"
        };
        let shuffle_planar_name = if self.precision == MetalPrecision::Fp32 {
            "figsr_shuffle_planar_tiled_f32"
        } else {
            "figsr_shuffle_planar_tiled_f16"
        };
        let pack_tiled = Retained::from(self.context.pipeline(pack_tiled_name)?);
        let shuffle_copy_tiled = Retained::from(self.context.pipeline(shuffle_copy_name)?);
        let shuffle_planar_tiled = Retained::from(self.context.pipeline(shuffle_planar_name)?);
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
                                OpMode::Spectral => unsafe {
                                    MetalContext::dispatch_with_bytes(
                                        &enc,
                                        pipeline,
                                        &[
                                            arena.raw(),
                                            weights_buf.raw(),
                                            spectral.raw(),
                                            spectral.raw(),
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
                        let key = if op.kernel.contains("conv3_sg")
                            || op.kernel.contains("gemm_sg")
                            || op.kernel.contains("conv_f32")
                        {
                            format!(
                                "{} {}->{} k={}",
                                op.kernel, op.push.channels[0], op.push.output_channels, op.push.kernel_size
                            )
                        } else if op.kernel.contains("fft_stockham")
                            || op.kernel.contains("spatial_conv")
                            || op.kernel.contains("ops_")
                        {
                            format!("{} kind={}", op.kernel, op.push.kind)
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
                        "=== FiGSR memory ({:?}, ov={}) weights={:.1} MB arena={:.1} MB spectral={:.1} MB io={:.1} MB tiler={:.1} MB allocated={:.1} MB ===",
                        self.precision,
                        options.overlap,
                        mb(weights_buf.len()),
                        mb(arena.len()),
                        mb(spectral.len()),
                        mb(io_total),
                        mb(tiled.arena.len() + tiled.args.len()),
                        mb(ctx.current_allocated_size() as usize),
                    );
                    eprintln!(
                        "=== FiGSR profile ({:?}, {}x{}x{}) total_gpu={total_ms:.2} ms ===",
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
                        spectral,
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
                self.spectral.as_ref().map_or(0, |b| b.len() as u64),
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
    let net = Network::new(4);
    validate_package(package, net.bytes)?;
    let precision = MetalPrecision::from_precision(options.precision);
    let use_tensor_ops = parse_tensor_ops(options)?;
    let (packed, weights) = pack_weights(&net, package.section(3), precision)?;
    let context = MetalContext::open(options.device_id)?;
    check_tensor_ops(&context, use_tensor_ops)?;
    let weights_buf = context.new_private_buffer_with_data(&packed)?;
    Ok(Box::new(MetalFigsrSession {
        context,
        weights,
        weights_buf,
        precision,
        use_tensor_ops,
        active: None,
        active_pipelines: Vec::new(),
        arena: None,
        spectral: None,
        io_in: None,
        io_out: None,
        tiler: MetalTiler::default(),
        setup_ms: [0.0; 4],
    }))
}
