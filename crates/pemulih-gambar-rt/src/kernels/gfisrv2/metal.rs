//! Native Metal runtime for GFISRv2 (FP32, Mixed, and FP16).
//!
//! Uses `shaders/gfisrv2/ops.metal` (reusing Stockham FFT from `shaders/common/fft_stockham.h`),
//! reuses `moesr_winograd_{k32,k16}` for all 3x3 convolutions, keeps FP32 spectral/Fourier
//! buffers in a dedicated private buffer, and uses `MetalTiler::run_fused` for page I/O.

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
use super::network::{Filter, Network};
use super::weights::block_canon;
use super::{BAND, BLOCKS, CHANNELS, CONFIGURATION, FOURIER, HIDDEN, SCALE};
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

const PLAIN_PAIRS: usize = 160;
const FOURIER_INPUT: i32 = (2 * HIDDEN - CHANNELS) as i32; // 208
const SPECTRUM: i32 = 64;
const STOCKHAM_SLOTS: i32 = 528;

const OP_SILU: i32 = 1;
const OP_ADD: i32 = 2;
const NORM_RESIDUAL_PAIR: i32 = 0;
const NORM_RESIDUAL_ONLY: i32 = 1;

const FFT_ROWS: i32 = 0;
const FFT_COLS: i32 = 1;
const FFT_COLS_INVERSE: i32 = 2;
const FFT_ROWS_INVERSE: i32 = 3;
const FFT_ROWS_DIRECT: i32 = 4;
const FFT_COLS_DIRECT: i32 = 5;
const FFT_COLS_INVERSE_DIRECT: i32 = 6;
const FFT_ROWS_INVERSE_DIRECT: i32 = 7;

fn ceil_div(v: i32, d: i32) -> i32 {
    (v - 1) / d + 1
}

fn factor_stockham(mut n: i32) -> Option<i32> {
    if n <= 1 || n > STOCKHAM_SLOTS {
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
    (n == 1).then(|| factors[0] | (factors[1] << 8) | (factors[2] << 16) | (factors[3] << 24))
}

fn packed_inverse(width: i32, rows: i64) -> bool {
    match width {
        128 | 256 => rows >= 4096,
        1024 | 2048 => rows >= 2048,
        _ => false,
    }
}

#[derive(Clone, Copy)]
struct ConvOffsets {
    cin: i32,
    cout: i32,
    wino: i32,
    b: usize,
}

#[derive(Clone, Copy)]
struct BlockOffsets {
    norm_scale: usize,
    norm_offset: usize,
    expand: ConvOffsets,
    pre: usize,
    position: usize,
    project_freq: usize,
    post: usize,
    bands: usize,
    project: ConvOffsets,
    gamma: usize,
}

struct PackedWeights {
    first_w: usize,
    first_b: usize,
    blocks: Vec<BlockOffsets>,
    tail_expand: ConvOffsets,
    tail_project: ConvOffsets,
    last: ConvOffsets,
}

fn validate_package(package: &ModelPackage, expected_bytes: usize) -> Result<()> {
    if package.family != ModelFamily::GFISRv2 || package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported GFISRv2 model payload version".into(),
        ));
    }
    let mut reader = BinaryReader::new(package.section(1));
    for &expected in &CONFIGURATION {
        if reader.read_u32()? != expected {
            return Err(InferError::InvalidArgument(
                "Unsupported GFISRv2 architecture".into(),
            ));
        }
    }
    if reader.remaining_len() != 0
        || !package.section(2).is_empty()
        || package.section(4).len() != 32
        || package.section(3).len() != expected_bytes
    {
        return Err(InferError::InvalidArgument(
            "Invalid GFISRv2 metadata or weights".into(),
        ));
    }
    Ok(())
}

fn read_f32s(data: &[u8], byte_offset: usize, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let s = byte_offset + i * 4;
            f32::from_le_bytes(std::array::from_fn(|k| data[s + k]))
        })
        .collect()
}

fn push_f32s(out: &mut Vec<u8>, values: &[f32]) -> usize {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    start
}

fn push_half(out: &mut Vec<u8>, values: &[f32], what: &str) -> Result<usize> {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    for &v in values {
        let h = f16::from_f32(v);
        if v.is_finite() && h.is_infinite() {
            return Err(InferError::InvalidArgument(format!(
                "GFISRv2 {what} exceed the finite FP16 range"
            )));
        }
        out.extend_from_slice(&h.to_le_bytes());
    }
    Ok(start)
}

fn pack_wino_conv(
    out: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    (cin, cout): (usize, usize),
    out_map: impl Fn(usize) -> usize,
    in_map: impl Fn(usize) -> usize,
    precision: MetalPrecision,
) -> Result<ConvOffsets> {
    let src = read_f32s(raw, f.weight, cout * cin * 9);
    let src_b = read_f32s(raw, f.bias, cout);
    let mut w = vec![0.0f32; cout * 9 * cin];
    let mut b = vec![0.0f32; cout];
    for o in 0..cout {
        b[out_map(o)] = src_b[o];
        for i in 0..cin {
            for t in 0..9 {
                w[(out_map(o) * 9 + t) * cin + in_map(i)] = src[(o * cin + i) * 9 + t];
            }
        }
    }
    let wino = if precision == MetalPrecision::Fp32 {
        let mut r = Vec::with_capacity(w.len() * 4);
        for &v in &w {
            r.extend_from_slice(&v.to_le_bytes());
        }
        append_ohwi_winograd_f32(&r, 0, cin, cout, out)?
    } else {
        let mut r = Vec::with_capacity(w.len() * 2);
        for &v in &w {
            let h = f16::from_f32(v);
            if v.is_finite() && h.is_infinite() {
                return Err(InferError::InvalidArgument(
                    "GFISRv2 weights exceed the finite FP16 range".into(),
                ));
            }
            r.extend_from_slice(&h.to_le_bytes());
        }
        append_ohwi_winograd_f16(&r, 0, cin, cout, out)?.ok_or_else(|| {
            InferError::InvalidArgument("GFISRv2 weights exceed the finite FP16 range".into())
        })?
    };
    let b_off = if precision == MetalPrecision::Fp16 {
        push_half(out, &b, "biases")?
    } else {
        push_f32s(out, &b)
    };
    Ok(ConvOffsets {
        cin: cin as i32,
        cout: cout as i32,
        wino,
        b: b_off,
    })
}

fn spectrum_lane(r: usize, imag: bool) -> usize {
    2 * r + usize::from(imag)
}

fn expand_channel(e: usize) -> usize {
    let plain = HIDDEN - 3 * BAND - FOURIER;
    match e {
        _ if e < plain => 8 * (e / 4) + e % 4,
        _ if e < HIDDEN => e + PLAIN_PAIRS - plain,
        _ if e < HIDDEN + plain => 8 * ((e - HIDDEN) / 4) + 4 + e % 4,
        _ => e,
    }
}

fn pack_weights(
    net: &Network,
    raw: &[u8],
    precision: MetalPrecision,
) -> Result<(Vec<u8>, PackedWeights)> {
    let mut out = Vec::with_capacity(net.bytes);
    let first_w = push_f32s(&mut out, &read_f32s(raw, net.first.weight, CHANNELS * 27));
    let first_b = push_f32s(&mut out, &read_f32s(raw, net.first.bias, CHANNELS));
    let mut blocks = Vec::with_capacity(BLOCKS);
    let freq = 2 * FOURIER;
    let lane = |c: usize| spectrum_lane(c % FOURIER, c >= FOURIER);

    for (index, b) in net.body.iter().enumerate() {
        let canon = block_canon(index);
        let norm_scale = push_f32s(&mut out, &read_f32s(raw, b.norm.scale, CHANNELS));
        let norm_offset = push_f32s(&mut out, &read_f32s(raw, b.norm.offset, CHANNELS));
        let expand = pack_wino_conv(
            &mut out,
            raw,
            b.expand,
            (CHANNELS, 2 * HIDDEN),
            |o| expand_channel(canon[o % HIDDEN] + HIDDEN * (o / HIDDEN)),
            |i| i,
            precision,
        )?;
        let mut pre = vec![0.0f32; 2 * 64];
        let (sc, off) = (
            read_f32s(raw, b.fft.pre.scale, freq),
            read_f32s(raw, b.fft.pre.offset, freq),
        );
        for c in 0..freq {
            pre[lane(c)] = sc[c];
            pre[64 + lane(c)] = off[c];
        }
        let pre = push_f32s(&mut out, &pre);

        let mut position = vec![0.0f32; 10 * 64];
        let (pw, pb) = (
            read_f32s(raw, b.fft.position.weight, freq * 9),
            read_f32s(raw, b.fft.position.bias, freq),
        );
        for c in 0..freq {
            for t in 0..9 {
                position[t * 64 + lane(c)] = pw[c * 9 + t];
            }
            position[9 * 64 + lane(c)] = pb[c];
        }
        let position = push_f32s(&mut out, &position);

        let mut project_freq = vec![0.0f32; 65 * 64];
        let (jw, jb) = (
            read_f32s(raw, b.fft.project.weight, freq * freq),
            read_f32s(raw, b.fft.project.bias, freq),
        );
        for oc in 0..freq {
            let row = 2 * (oc % FOURIER) + oc / FOURIER;
            for ic in 0..freq {
                project_freq[lane(ic) * 64 + lane(oc)] = jw[row * freq + ic];
            }
            project_freq[64 * 64 + lane(oc)] = jb[row];
        }
        let project_freq = push_f32s(&mut out, &project_freq);

        let mut post = vec![0.0f32; 64];
        post[..FOURIER].copy_from_slice(&read_f32s(raw, b.fft.post.scale, FOURIER));
        post[32..32 + FOURIER].copy_from_slice(&read_f32s(raw, b.fft.post.offset, FOURIER));
        let post = push_f32s(&mut out, &post);

        let mut bands = vec![0.0f32; 31 * 8 + 24];
        for (kind, (first_tap, taps, shift)) in
            [(0usize, 9usize, 2usize), (9, 11, 0), (20, 11, 2)]
                .into_iter()
                .enumerate()
        {
            let f = b.bands[kind];
            let w = read_f32s(raw, f.weight, BAND * taps);
            let bias = read_f32s(raw, f.bias, BAND);
            for c in 0..BAND {
                for t in 0..taps {
                    bands[(first_tap + t) * 8 + shift + c] = w[c * taps + t];
                }
                bands[31 * 8 + kind * 8 + shift + c] = bias[c];
            }
        }
        let bands = push_f32s(&mut out, &bands);
        let project = pack_wino_conv(
            &mut out,
            raw,
            b.project,
            (HIDDEN, CHANNELS),
            |o| o,
            |i| canon[i],
            precision,
        )?;
        let gamma = push_f32s(&mut out, &read_f32s(raw, b.gamma, CHANNELS));
        blocks.push(BlockOffsets {
            norm_scale,
            norm_offset,
            expand,
            pre,
            position,
            project_freq,
            post,
            bands,
            project,
            gamma,
        });
    }
    let id = |c: usize| c;
    let tail_expand = pack_wino_conv(
        &mut out,
        raw,
        net.tail_expand,
        (CHANNELS, 2 * CHANNELS),
        id,
        id,
        precision,
    )?;
    let tail_project = pack_wino_conv(
        &mut out,
        raw,
        net.tail_project,
        (2 * CHANNELS, CHANNELS),
        id,
        id,
        precision,
    )?;
    let last = pack_wino_conv(
        &mut out,
        raw,
        net.last,
        (CHANNELS, 3 * (SCALE * SCALE) as usize),
        id,
        id,
        precision,
    )?;
    Ok((
        out,
        PackedWeights {
            first_w,
            first_b,
            blocks,
            tail_expand,
            tail_project,
            last,
        },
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
    let c = CHANNELS as i32;
    let pixels = (n as usize) * (h as usize) * (w as usize);
    let bins = w / 2 + 1;
    let spec_px = (n as usize) * (h as usize) * (bins as usize);
    let is_f32 = precision == MetalPrecision::Fp32;
    let mixed = precision.mixed_flag();

    let mut arena_elems = 0usize;
    let mut alloc = |px: usize, ch: i32| -> Result<i32> {
        let off = arena_elems;
        let elems = px * (ch as usize);
        arena_elems += elems.div_ceil(align_elems) * align_elems;
        narrow(off, "GFISRv2 Metal arena offset")
    };
    let mut fp32_elems = 0usize;
    let mut alloc_f32 = |px: usize, ch: i32| -> Result<i32> {
        let off = fp32_elems;
        fp32_elems += (px * (ch as usize)).div_ceil(4) * 4;
        narrow(off, "GFISRv2 Metal FP32 arena offset")
    };

    let init = alloc(pixels, c)?;
    let state_a = alloc(pixels, c)?;
    let state_b = alloc(pixels, c)?;
    let norm_buf = alloc(pixels, c)?;
    let exp_buf = alloc(pixels, (2 * HIDDEN) as i32)?;
    let gate_buf = alloc(pixels, HIDDEN as i32)?;
    let proj_buf = alloc(pixels, c)?;

    let spec_a = alloc_f32(spec_px, SPECTRUM)?;
    let spec_b = alloc_f32(spec_px, SPECTRUM)?;
    let fourier_buf = alloc_f32(pixels, 32)?;

    let (in_k, norm_k, sa_k, out_k, fft_k, gate_k) = if is_f32 {
        (
            "gfisrv2_input_conv_norm_f32",
            "gfisrv2_norm_f32",
            "gfisrv2_silu_add_f32",
            "gfisrv2_shuffle_out_f32",
            "gfisrv2_fft_f32",
            "gfisrv2_gate_f32",
        )
    } else {
        (
            "gfisrv2_input_conv_norm_f16",
            "gfisrv2_norm_f16",
            "gfisrv2_silu_add_f16",
            "gfisrv2_shuffle_out_f16",
            "gfisrv2_fft_f16",
            "gfisrv2_gate_f16",
        )
    };
    let wino_k = |cin: i32| match (precision, use_tensor_ops) {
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

    let row_cols = if w <= STOCKHAM_SLOTS / 2 { 2 } else { 1 };
    let col_cols = [4, 2, 1]
        .into_iter()
        .find(|&co| h * co <= STOCKHAM_SLOTS)
        .unwrap_or(1);
    let w_factors = factor_stockham(w);
    let h_factors = factor_stockham(h);
    let norm_g = [pixels.div_ceil(16), 1, 1];

    let mut ops = Vec::with_capacity(BLOCKS * 9 + 8);
    let push_wino = |ops: &mut Vec<DispatchOp>, x_off: i32, out_off: i32, cf: ConvOffsets| {
        ops.push(DispatchOp {
            kernel: wino_k(cf.cin),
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

    let mut state = init;
    let mut x = norm_buf;
    ops.push(DispatchOp {
        kernel: in_k,
        mode: OpMode::RgbIn,
        push: Push {
            offsets: [0, -1, -1, init],
            channels: [3, 0, 0, 0],
            weights: [
                p.first_w as i32,
                p.first_b as i32,
                p.blocks[0].norm_scale as i32,
                p.blocks[0].norm_offset as i32,
            ],
            output_offset: x,
            output_channels: c,
            h,
            w,
            batch: n,
            mixed,
            ..Push::default()
        },
        groups: [pixels.div_ceil(64), 1, 1],
        threads: [64, 1, 1],
    });

    for (bi, b) in p.blocks.iter().enumerate() {
        push_wino(&mut ops, x, exp_buf, b.expand);

        // Fourier branch: exp[208..238) -> spec_a -> spec_b -> spec_a -> spec_b -> fourier_buf
        match w_factors {
            Some(f) => ops.push(DispatchOp {
                kernel: fft_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [exp_buf, -1, -1, -1],
                    channels: [(2 * HIDDEN) as i32, 0, 0, 0],
                    output_offset: spec_a,
                    output_channels: SPECTRUM,
                    h,
                    w: bins,
                    batch: n,
                    kind: FFT_ROWS,
                    input_w: w,
                    channel_offset: FOURIER_INPUT,
                    kernel_size: row_cols,
                    scratch: f,
                    ..Push::default()
                },
                groups: [(n * h * (8 / row_cols)) as usize, 1, 1],
                threads: [128, 1, 1],
            }),
            None => ops.push(DispatchOp {
                kernel: fft_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [exp_buf, -1, -1, -1],
                    channels: [(2 * HIDDEN) as i32, 0, 0, 0],
                    output_offset: spec_a,
                    output_channels: SPECTRUM,
                    h,
                    w: bins,
                    batch: n,
                    kind: FFT_ROWS_DIRECT,
                    input_w: w,
                    channel_offset: FOURIER_INPUT,
                    ..Push::default()
                },
                groups: [ceil_div(n * h * bins * 8, 128) as usize, 1, 1],
                threads: [128, 1, 1],
            }),
        }
        let push_cols = |ops: &mut Vec<DispatchOp>, src: i32, dst: i32, inv: bool| match h_factors {
            Some(f) => ops.push(DispatchOp {
                kernel: fft_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [src, -1, -1, -1],
                    output_offset: dst,
                    output_channels: SPECTRUM,
                    h,
                    w: bins,
                    batch: n,
                    kind: if inv { FFT_COLS_INVERSE } else { FFT_COLS },
                    input_w: col_cols,
                    scratch: f,
                    ..Push::default()
                },
                groups: [(n * bins * (16 / col_cols)) as usize, 1, 1],
                threads: [128, 1, 1],
            }),
            None => ops.push(DispatchOp {
                kernel: fft_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [src, -1, -1, -1],
                    output_offset: dst,
                    output_channels: SPECTRUM,
                    h,
                    w: bins,
                    batch: n,
                    kind: if inv {
                        FFT_COLS_INVERSE_DIRECT
                    } else {
                        FFT_COLS_DIRECT
                    },
                    ..Push::default()
                },
                groups: [ceil_div(n * h * bins * 16, 128) as usize, 1, 1],
                threads: [128, 1, 1],
            }),
        };
        push_cols(&mut ops, spec_a, spec_b, false);
        ops.push(DispatchOp {
            kernel: "gfisrv2_spec_norm",
            mode: OpMode::Standard,
            push: Push {
                offsets: [spec_b, -1, -1, -1],
                weights: [b.pre as i32, 0, 0, 0],
                output_offset: spec_a,
                output_channels: SPECTRUM,
                h,
                w: bins,
                batch: n,
                ..Push::default()
            },
            groups: [spec_px.div_ceil(16), 1, 1],
            threads: [64, 1, 1],
        });
        ops.push(DispatchOp {
            kernel: "gfisrv2_spec_dw_gemm",
            mode: OpMode::Standard,
            push: Push {
                offsets: [spec_a, -1, -1, -1],
                weights: [b.pre as i32, b.position as i32, b.project_freq as i32, 0],
                output_offset: spec_b,
                output_channels: SPECTRUM,
                h,
                w: bins,
                batch: n,
                ..Push::default()
            },
            groups: [(n * ceil_div(bins, 16) * ceil_div(h, 4)) as usize, 1, 1],
            threads: [256, 1, 1],
        });
        push_cols(&mut ops, spec_b, spec_a, true);
        let packed_inv = i32::from(packed_inverse(
            w,
            i64::from(n) * FOURIER as i64 * i64::from(h),
        ));
        match w_factors {
            Some(f) => ops.push(DispatchOp {
                kernel: fft_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [spec_a, -1, -1, -1],
                    output_offset: fourier_buf,
                    output_channels: 32,
                    h,
                    w,
                    batch: n,
                    kind: FFT_ROWS_INVERSE,
                    input_w: bins,
                    channel_offset: packed_inv,
                    kernel_size: row_cols,
                    scratch: f,
                    ..Push::default()
                },
                groups: [(n * h * (8 / row_cols)) as usize, 1, 1],
                threads: [128, 1, 1],
            }),
            None => ops.push(DispatchOp {
                kernel: fft_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [spec_a, -1, -1, -1],
                    output_offset: fourier_buf,
                    output_channels: 32,
                    h,
                    w,
                    batch: n,
                    kind: FFT_ROWS_INVERSE_DIRECT,
                    input_w: bins,
                    channel_offset: packed_inv,
                    ..Push::default()
                },
                groups: [ceil_div(n * h * w * 8, 128) as usize, 1, 1],
                threads: [128, 1, 1],
            }),
        }

        ops.push(DispatchOp {
            kernel: gate_k,
            mode: OpMode::Standard,
            push: Push {
                offsets: [exp_buf, fourier_buf, -1, -1],
                channels: [(2 * HIDDEN) as i32, 0, 0, 0],
                weights: [b.bands as i32, b.post as i32, 0, 0],
                output_offset: gate_buf,
                output_channels: HIDDEN as i32,
                h,
                w,
                batch: n,
                kind: 0,
                channel_offset: FOURIER_INPUT + FOURIER as i32,
                mixed,
                scratch: PLAIN_PAIRS as i32,
                ..Push::default()
            },
            groups: [(n * ceil_div(h, 8) * ceil_div(w, 16)) as usize, 1, 1],
            threads: [16, 8, 1],
        });
        push_wino(&mut ops, gate_buf, proj_buf, b.project);
        let next_state = if state == state_a { state_b } else { state_a };
        if let Some(next) = p.blocks.get(bi + 1) {
            ops.push(DispatchOp {
                kernel: norm_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [proj_buf, state, -1, next_state],
                    weights: [
                        b.gamma as i32,
                        next.norm_scale as i32,
                        next.norm_offset as i32,
                        0,
                    ],
                    output_offset: norm_buf,
                    output_channels: c,
                    h,
                    w,
                    batch: n,
                    kind: NORM_RESIDUAL_PAIR,
                    mixed,
                    ..Push::default()
                },
                groups: norm_g,
                threads: [64, 1, 1],
            });
            x = norm_buf;
        } else {
            ops.push(DispatchOp {
                kernel: norm_k,
                mode: OpMode::Standard,
                push: Push {
                    offsets: [proj_buf, state, -1, -1],
                    weights: [b.gamma as i32, 0, 0, 0],
                    output_offset: next_state,
                    output_channels: c,
                    h,
                    w,
                    batch: n,
                    kind: NORM_RESIDUAL_ONLY,
                    mixed,
                    ..Push::default()
                },
                groups: norm_g,
                threads: [64, 1, 1],
            });
        }
        state = next_state;
    }

    // Tail: expand (48->96) -> SiLU -> project (96->48) -> + init -> last (48->48) -> ShuffleOut 4x
    let elem_g = |ch: i32| {
        let total = if is_f32 {
            pixels * (ch as usize)
        } else {
            (pixels * (ch as usize)) >> 2
        };
        [total.div_ceil(64), 1, 1]
    };
    push_wino(&mut ops, state, exp_buf, p.tail_expand);
    ops.push(DispatchOp {
        kernel: sa_k,
        mode: OpMode::Standard,
        push: Push {
            offsets: [exp_buf, -1, -1, -1],
            output_offset: exp_buf,
            output_channels: 2 * c,
            h,
            w,
            batch: n,
            kind: OP_SILU,
            mixed,
            ..Push::default()
        },
        groups: elem_g(2 * c),
        threads: [64, 1, 1],
    });
    push_wino(&mut ops, exp_buf, proj_buf, p.tail_project);
    ops.push(DispatchOp {
        kernel: sa_k,
        mode: OpMode::Standard,
        push: Push {
            offsets: [proj_buf, init, -1, -1],
            output_offset: proj_buf,
            output_channels: c,
            h,
            w,
            batch: n,
            kind: OP_ADD,
            mixed,
            ..Push::default()
        },
        groups: elem_g(c),
        threads: [64, 1, 1],
    });
    push_wino(&mut ops, proj_buf, norm_buf, p.last);
    let h_out = h * SCALE;
    let w_out = w * SCALE;
    let out_px = (n as usize) * (h_out as usize) * (w_out as usize);
    ops.push(DispatchOp {
        kernel: out_k,
        mode: OpMode::RgbOut,
        push: Push {
            offsets: [norm_buf, -1, -1, -1],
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

    Ok(CompiledGraph {
        n,
        h,
        w,
        ops,
        arena_bytes: arena_elems * elem_bytes,
        fp32_bytes: fp32_elems * 4,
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

pub(in crate::kernels) struct MetalGfisrv2Session {
    context: MetalContext,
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

impl MetalGfisrv2Session {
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

impl KernelSession for MetalGfisrv2Session {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "gfisrv2",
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
        let d = checked_shape(shape)?;
        let in_bytes = (d.n as u64) * 3 * (d.h as u64) * (d.w as u64) * 4;
        let s = SCALE as u64;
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
                    d.n as u32,
                    3,
                    (d.h * SCALE) as u32,
                    (d.w * SCALE) as u32,
                ),
                dtype: Dtype::Float32,
                bytes: in_bytes * s * s,
            },
        })
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let d = checked_shape(shape)?;
        let graph = build_graph(
            &self.weights,
            self.precision,
            self.use_tensor_ops,
            d.n,
            d.h,
            d.w,
        )?;
        let in_bytes = (d.n as u64) * 3 * (d.h as u64) * (d.w as u64) * 4;
        let s = SCALE as u64;
        let vram = self.context.vram_info();
        Ok(MemoryInfo {
            buffer_bytes: [
                self.weights_buf.len() as u64,
                (graph.arena_bytes + graph.fp32_bytes) as u64,
                0,
                in_bytes + in_bytes * s * s,
            ],
            device_free: vram.free_bytes,
            device_total: vram.total_bytes,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        let d = checked_shape(shape)?;
        self.prepare_internal(d.n, d.h, d.w)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let d = checked_shape(shape)?;
        self.prepare_internal(d.n, d.h, d.w)?;
        let in_bytes = (d.n as usize) * 3 * (d.h as usize) * (d.w as usize) * 4;
        let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
        self.io_in.as_mut().expect("prepared").contents_mut()[..in_bytes]
            .copy_from_slice(&input[..in_bytes]);

        let arena = self.arena.as_ref().expect("prepared");
        let fp32_arena = self.fp32_arena.as_ref().expect("prepared");
        let io_in = self.io_in.as_ref().expect("prepared");
        let io_out = self.io_out.as_ref().expect("prepared");
        let graph = self.active.as_ref().expect("prepared");
        let pipelines = &self.active_pipelines;
        let weights_buf = &self.weights_buf;

        self.context.submit_and_wait(|cmd| {
            let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
                MetalError::Runtime("Failed to create Metal compute encoder for GFISRv2".into())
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
        let mut max_fp32 = 16usize;

        for group in &plan.plan.groups {
            if model_batches
                .iter()
                .any(|m: &MetalModelBatch| m.shape == group.shape)
            {
                continue;
            }
            let d = checked_shape(group.shape)?;
            let graph = build_graph(
            &self.weights,
            self.precision,
            self.use_tensor_ops,
            d.n,
            d.h,
            d.w,
        )?;
            let mut pipes = Vec::with_capacity(graph.ops.len());
            for op in &graph.ops {
                pipes.push(Retained::from(self.context.pipeline(op.kernel)?));
            }
            let in_bytes = (d.n as usize) * 3 * (d.h as usize) * (d.w as usize) * 4;
            let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
            let output_offset = in_bytes.div_ceil(256) * 256;
            let io_buf = if options.overlap == 0 && !plan.raw && plan.grid.context == 0 {
                self.context.new_private_buffer(16)?
            } else {
                self.context.new_private_buffer(output_offset + out_bytes)?
            };
            max_arena = max_arena.max(graph.arena_bytes);
            max_fp32 = max_fp32.max(graph.fp32_bytes);
            model_batches.push(MetalModelBatch {
                shape: group.shape,
                input_offset: 0,
                output_offset: output_offset as u64,
                tile_h: d.h,
                tile_w: d.w,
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
                "gfisrv2_input_conv_norm_tiled_f32",
                "gfisrv2_shuffle_copy_tiled_f32",
                "gfisrv2_shuffle_planar_tiled_f32",
            )
        } else {
            (
                "gfisrv2_input_conv_norm_tiled_f16",
                "gfisrv2_shuffle_copy_tiled_f16",
                "gfisrv2_shuffle_planar_tiled_f16",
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
                        let key = if op.kernel.contains("fft") {
                            format!("{} k{}", op.kernel, op.push.kind)
                        } else if op.kernel.contains("winograd") {
                            format!(
                                "{} {}->{}",
                                op.kernel, op.push.channels[0], op.push.output_channels
                            )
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
                        "[gfisrv2 profile {}x{} {:?}] tile total={total_ms:.2} ms",
                        batch.tile_h, batch.tile_w, self.precision
                    );
                    for (k, (cnt, ms)) in rows {
                        eprintln!(
                            "  {:44} x{cnt:2}  {ms:7.2} ms  ({:5.1}%)",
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
    let net = Network::host();
    validate_package(package, net.bytes)?;
    let use_tensor_ops = parse_tensor_ops(options)?;
    let precision = MetalPrecision::from_precision(options.precision);
    let (packed, weights) = pack_weights(&net, package.section(3), precision)?;
    let context = MetalContext::open(options.device_id)?;
    check_tensor_ops(&context, use_tensor_ops)?;
    let weights_buf = context.new_private_buffer_with_data(&packed)?;
    Ok(Box::new(MetalGfisrv2Session {
        context,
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
