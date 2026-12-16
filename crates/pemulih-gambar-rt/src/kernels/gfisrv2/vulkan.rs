//! NHWC Vulkan runtime for GFISRv2 (FP16, mixed and FP32).

use std::sync::Arc;

use half::f16;
use pemulih_gambar_common::binary::BinaryReader;
use pemulih_gambar_common::{ModelFamily, ModelInfo, ModelPackage, Shape, TilingConstraints};
use pemulih_gambar_vulkan::shaders;

use super::memory::checked_shape;
use super::network::{Filter, Network};
use super::weights::block_canon;
use super::{BAND, BLOCKS, CHANNELS, CONFIGURATION, FOURIER, HIDDEN, SCALE};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::vulkan::nhwc::{
    ExtraPipeline, Graph, NhwcModel, NhwcSession, Push, Tensor, WeightPrecision, WorkSize,
};
use crate::session::SessionOptions;

const OP_INPUT_CONV_NORM: i32 = 0;
const OP_SILU: i32 = 1;
const OP_ADD: i32 = 2;
const OP_SHUFFLE: i32 = 3;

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

const PIPE_NORM: usize = 0;
const PIPE_FFT: usize = 1;
const PIPE_SPECTRAL: usize = 2;
const PIPE_GATE: usize = 3;
const PIPE_EXPAND: usize = 4;
const PIPE_PROJECT: usize = 5;

const GATE_SPLIT: i32 = 0;
const GATE_IN_PLACE: i32 = 1;

const STAGE_IO: usize = 0;
const STAGE_NORM: usize = 1;
const STAGE_CONV: usize = 2;
const STAGE_FFT: usize = 3;
const STAGE_SPECTRAL: usize = 4;
const STAGE_GATE: usize = 5;
const STAGE_FFT_COLS: usize = 6;

const STAGE_NAMES: [&str; 7] = [
    "gpu_io_ns",
    "gpu_norm_ns",
    "gpu_conv_ns",
    "gpu_fft_rows_ns",
    "gpu_spectral_ns",
    "gpu_gate_ns",
    "gpu_fft_cols_ns",
];

/// Expand output layout (both paths): plain (g, v) quad pairs [0, 160), branch gates
/// [160, 208), branch inputs [208, 256) with the Fourier input first.
const PLAIN_PAIRS: usize = 160;
const FOURIER_INPUT: i32 = 2 * HIDDEN as i32 - CHANNELS as i32;
/// Fused cooperative-matrix block tensor: branch inputs [0, 48), gate [48, 176).
const FUSED_CHANNELS: i32 = (CHANNELS + HIDDEN) as i32;
const TILE: i32 = 16;
/// Spectrum lanes per bin: 32 real + 32 imaginary (30 of each used).
const SPECTRUM: i32 = 64;
/// Shared-memory capacity of one Stockham pass, in vec4 slots.
const STOCKHAM_SLOTS: i32 = 528;

#[derive(Clone, Copy)]
struct BlockOffsets {
    norm_scale: usize,
    norm_offset: usize,
    expand_w: usize,
    expand_b: usize,
    pre: usize,
    position: usize,
    project_freq: usize,
    post: usize,
    bands: usize,
    project_w: usize,
    project_b: usize,
    gamma: usize,
}

struct PackedWeights {
    bytes: Vec<u8>,
    first_w: usize,
    first_b: usize,
    blocks: Vec<BlockOffsets>,
    tail_expand: (usize, usize),
    tail_project: (usize, usize),
    last: (usize, usize),
}

fn ceil_div(value: i32, divisor: i32) -> i32 {
    (value - 1) / divisor + 1
}

/// Radix factors (up to four, packed one per byte) for a Stockham pass of length `n`.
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

// The learned complex projection leaves imaginary DC and Nyquist values.
// shortcut: these are measured cuFFT plan boundaries, recheck when changing the reference GPU or toolkit.
fn packed_inverse(width: i32, rows: i64) -> bool {
    match width {
        128 | 256 => rows >= 4096,
        1024 | 2048 => rows >= 2048,
        _ => false,
    }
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
            let start = byte_offset + i * 4;
            f32::from_le_bytes(std::array::from_fn(|k| data[start + k]))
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

/// Packs a 3x3 OIHW convolution as OHWI with output/input channel remapping.
fn pack_conv(
    out: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    (cin, cout): (usize, usize),
    out_map: impl Fn(usize) -> usize,
    in_map: impl Fn(usize) -> usize,
    precision: WeightPrecision,
) -> Result<(usize, usize)> {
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
    let w_off = if precision == WeightPrecision::Fp32 {
        push_f32s(out, &w)
    } else {
        push_half(out, &w, "weights")?
    };
    let b_off = if precision == WeightPrecision::Fp16 {
        push_half(out, &b, "biases")?
    } else {
        push_f32s(out, &b)
    };
    Ok((w_off, b_off))
}

/// Spectrum lane of real channel `r` (re or im part).
fn spectrum_lane(r: usize, imag: bool) -> usize {
    2 * r + usize::from(imag)
}

/// Expand output channel of canonical `exp` channel `e` (see [`PLAIN_PAIRS`]).
fn expand_channel(e: usize) -> usize {
    let plain = HIDDEN - 3 * BAND - FOURIER;
    match e {
        _ if e < plain => 8 * (e / 4) + e % 4,
        _ if e < HIDDEN => e + PLAIN_PAIRS - plain,
        _ if e < HIDDEN + plain => 8 * ((e - HIDDEN) / 4) + 4 + e % 4,
        _ => e,
    }
}

fn pack_block(
    out: &mut Vec<u8>,
    raw: &[u8],
    index: usize,
    b: &super::network::Block,
    precision: WeightPrecision,
) -> Result<BlockOffsets> {
    let canon = block_canon(index);
    let freq = 2 * FOURIER;
    let lane = |c: usize| spectrum_lane(c % FOURIER, c >= FOURIER);

    let norm_scale = push_f32s(out, &read_f32s(raw, b.norm.scale, CHANNELS));
    let norm_offset = push_f32s(out, &read_f32s(raw, b.norm.offset, CHANNELS));
    let (expand_w, expand_b) = pack_conv(
        out,
        raw,
        b.expand,
        (CHANNELS, 2 * HIDDEN),
        |o| expand_channel(canon[o % HIDDEN] + HIDDEN * (o / HIDDEN)),
        |i| i,
        precision,
    )?;

    // Spectral parameters in spectrum lane order; unused lanes stay zero.
    let mut pre = vec![0.0f32; 2 * 64];
    let (scale, offset) = (
        read_f32s(raw, b.fft.pre.scale, freq),
        read_f32s(raw, b.fft.pre.offset, freq),
    );
    for c in 0..freq {
        pre[lane(c)] = scale[c];
        pre[64 + lane(c)] = offset[c];
    }
    let pre = push_f32s(out, &pre);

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
    let position = push_f32s(out, &position);

    // The projection emits interleaved (re, im) pairs that the GELU reorders to planar;
    // fold that permutation into the rows.
    let mut project = vec![0.0f32; 65 * 64];
    let (jw, jb) = (
        read_f32s(raw, b.fft.project.weight, freq * freq),
        read_f32s(raw, b.fft.project.bias, freq),
    );
    for oc in 0..freq {
        let row = 2 * (oc % FOURIER) + oc / FOURIER;
        for ic in 0..freq {
            project[lane(ic) * 64 + lane(oc)] = jw[row * freq + ic];
        }
        project[64 * 64 + lane(oc)] = jb[row];
    }
    let project_freq = push_f32s(out, &project);

    let mut post = vec![0.0f32; 64];
    post[..FOURIER].copy_from_slice(&read_f32s(raw, b.fft.post.scale, FOURIER));
    post[32..32 + FOURIER].copy_from_slice(&read_f32s(raw, b.fft.post.offset, FOURIER));
    let post = push_f32s(out, &post);

    // Depthwise branches read aligned quad pairs: 3x3 from exp[236..244) (lanes 2..8),
    // 1x11 from exp[244..252) (lanes 0..6) and 11x1 from exp[248..256) (lanes 2..8).
    let mut bands = vec![0.0f32; 31 * 8 + 24];
    for (kind, (first_tap, taps, shift)) in [(0usize, 9usize, 2usize), (9, 11, 0), (20, 11, 2)]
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
    let bands = push_f32s(out, &bands);

    let (project_w, project_b) = pack_conv(
        out,
        raw,
        b.project,
        (HIDDEN, CHANNELS),
        |o| o,
        |i| canon[i],
        precision,
    )?;
    let gamma = push_f32s(out, &read_f32s(raw, b.gamma, CHANNELS));
    Ok(BlockOffsets {
        norm_scale,
        norm_offset,
        expand_w,
        expand_b,
        pre,
        position,
        project_freq,
        post,
        bands,
        project_w,
        project_b,
        gamma,
    })
}

fn pack_weights(net: &Network, raw: &[u8], precision: WeightPrecision) -> Result<PackedWeights> {
    let mut bytes = Vec::with_capacity(net.bytes);
    let first_w = push_f32s(&mut bytes, &read_f32s(raw, net.first.weight, CHANNELS * 27));
    let first_b = push_f32s(&mut bytes, &read_f32s(raw, net.first.bias, CHANNELS));
    let mut blocks = Vec::with_capacity(BLOCKS);
    for (i, b) in net.body.iter().enumerate() {
        blocks.push(pack_block(&mut bytes, raw, i, b, precision)?);
    }
    let id = |c: usize| c;
    let tail_expand = pack_conv(
        &mut bytes,
        raw,
        net.tail_expand,
        (CHANNELS, 2 * CHANNELS),
        id,
        id,
        precision,
    )?;
    let tail_project = pack_conv(
        &mut bytes,
        raw,
        net.tail_project,
        (2 * CHANNELS, CHANNELS),
        id,
        id,
        precision,
    )?;
    let last = pack_conv(
        &mut bytes,
        raw,
        net.last,
        (CHANNELS, 3 * (SCALE * SCALE) as usize),
        id,
        id,
        precision,
    )?;
    Ok(PackedWeights {
        bytes,
        first_w,
        first_b,
        blocks,
        tail_expand,
        tail_project,
        last,
    })
}

/// `irfft2(gelu(project(dw(norm(rfft2(exp[input..input + 30)))))))` as raw FP32 `[N, H, W, 32]`.
fn fourier(g: &mut Graph, b: &BlockOffsets, exp: Tensor, input: i32) -> Tensor {
    let n = g.batch();
    let (h, w) = (exp.h, exp.w);
    let bins = w / 2 + 1;
    let row_cols = if w <= STOCKHAM_SLOTS / 2 { 2 } else { 1 };
    let col_cols = [4, 2, 1]
        .into_iter()
        .find(|&c| h * c <= STOCKHAM_SLOTS)
        .unwrap_or(1);
    let w_factors = factor_stockham(w);
    let h_factors = factor_stockham(h);
    let fft = |g: &mut Graph, kind: i32, x: Tensor, c, ow, groups, f: &dyn Fn(&mut _)| {
        g.dispatch(
            Some(PIPE_FFT),
            kind,
            &[x],
            c,
            h,
            ow,
            true,
            WorkSize::Groups(groups),
            if matches!(kind, FFT_COLS | FFT_COLS_INVERSE) {
                STAGE_FFT_COLS
            } else {
                STAGE_FFT
            },
            f,
        )
    };

    let rows = match w_factors {
        Some(f) => fft(
            g,
            FFT_ROWS,
            exp,
            SPECTRUM,
            bins,
            n * h * (8 / row_cols),
            &|p| {
                p.input_w = w;
                p.channel_offset = input;
                p.kernel_size = row_cols;
                p.scratch = f;
            },
        ),
        None => fft(
            g,
            FFT_ROWS_DIRECT,
            exp,
            SPECTRUM,
            bins,
            ceil_div(n * h * bins * 8, 128),
            &|p| {
                p.input_w = w;
                p.channel_offset = input;
            },
        ),
    };
    let cols = |g: &mut Graph, x: Tensor, inverse: bool| match h_factors {
        Some(f) => fft(
            g,
            if inverse { FFT_COLS_INVERSE } else { FFT_COLS },
            x,
            SPECTRUM,
            bins,
            n * bins * (16 / col_cols),
            &|p| {
                p.input_w = col_cols;
                p.scratch = f;
            },
        ),
        None => fft(
            g,
            if inverse {
                FFT_COLS_INVERSE_DIRECT
            } else {
                FFT_COLS_DIRECT
            },
            x,
            SPECTRUM,
            bins,
            ceil_div(n * h * bins * 16, 128),
            &|_| {},
        ),
    };
    let spectrum = cols(g, rows, false);
    let mixed = g.dispatch(
        Some(PIPE_SPECTRAL),
        0,
        &[spectrum],
        SPECTRUM,
        h,
        bins,
        true,
        WorkSize::Groups(n * ceil_div(bins, 16) * ceil_div(h, 4)),
        STAGE_SPECTRAL,
        |p| {
            p.weights = [b.pre as i32, b.position as i32, b.project_freq as i32, 0];
        },
    );
    let inverse = cols(g, mixed, true);
    let packed = i32::from(packed_inverse(
        w,
        i64::from(n) * FOURIER as i64 * i64::from(h),
    ));
    match w_factors {
        Some(f) => fft(
            g,
            FFT_ROWS_INVERSE,
            inverse,
            32,
            w,
            n * h * (8 / row_cols),
            &|p| {
                p.input_w = bins;
                p.kernel_size = row_cols;
                p.scratch = f;
                p.channel_offset = packed;
            },
        ),
        None => fft(
            g,
            FFT_ROWS_INVERSE_DIRECT,
            inverse,
            32,
            w,
            ceil_div(n * h * w * 8, 128),
            &|p| {
                p.input_w = bins;
                p.channel_offset = packed;
            },
        ),
    }
}

fn build_graph(g: &mut Graph, p: &PackedWeights, input: Tensor) -> Tensor {
    let n = g.batch();
    let (h, w) = (input.h, input.w);
    let c = CHANNELS as i32;
    let norm_groups = WorkSize::Groups(ceil_div(n * h * w, 16));

    let (mut x, init) = g.dispatch_pair(
        None,
        OP_INPUT_CONV_NORM,
        &[input],
        (c, h, w, false),
        (c, h, w, false),
        WorkSize::Pixels,
        STAGE_IO,
        |push| {
            push.weights = [
                p.first_w as i32,
                p.first_b as i32,
                p.blocks[0].norm_scale as i32,
                p.blocks[0].norm_offset as i32,
            ];
        },
    );
    let mut state = init;
    for (i, b) in p.blocks.iter().enumerate() {
        let next = p.blocks.get(i + 1);
        if g.cooperative_matrix() {
            // Expand, plain gate, residual and next norm fused into the convolutions.
            let tiles = n * ceil_div(h, TILE) * ceil_div(w, TILE);
            let block = g.dispatch(
                Some(PIPE_EXPAND),
                0,
                &[x],
                FUSED_CHANNELS,
                h,
                w,
                false,
                WorkSize::Groups(tiles * 2 * HIDDEN as i32 / 32),
                STAGE_CONV,
                |push| push.weights = [b.expand_w as i32, b.expand_b as i32, 0, 0],
            );
            let fourier = fourier(g, b, block, 0);
            let block = g.dispatch_in_place(
                Some(PIPE_GATE),
                GATE_IN_PLACE,
                &[block, fourier],
                block,
                WorkSize::Groups(n * ceil_div(h, 8) * ceil_div(w, 16)),
                STAGE_GATE,
                |push| {
                    push.weights[0] = b.bands as i32;
                    push.weights[1] = b.post as i32;
                    push.channel_offset = FOURIER as i32;
                    push.scratch = c + (HIDDEN - 3 * BAND - FOURIER) as i32;
                },
            );
            let project = |push: &mut Push, next: Option<&BlockOffsets>| {
                push.channel_offset = c;
                push.weights = [
                    b.project_w as i32,
                    b.project_b as i32,
                    b.gamma as i32,
                    next.map_or(0, |n| n.norm_scale as i32),
                ];
                push.scratch = next.map_or(0, |n| n.norm_offset as i32);
            };
            match next {
                Some(next) => {
                    (x, state) = g.dispatch_pair(
                        Some(PIPE_PROJECT),
                        NORM_RESIDUAL_PAIR,
                        &[block, state],
                        (c, h, w, false),
                        (c, h, w, false),
                        WorkSize::Groups(tiles),
                        STAGE_CONV,
                        |push| project(push, Some(next)),
                    );
                }
                None => {
                    state = g.dispatch(
                        Some(PIPE_PROJECT),
                        NORM_RESIDUAL_ONLY,
                        &[block, state],
                        c,
                        h,
                        w,
                        false,
                        WorkSize::Groups(tiles),
                        STAGE_CONV,
                        |push| project(push, None),
                    );
                }
            }
            continue;
        }
        let exp = g.conv(
            x,
            2 * HIDDEN as i32,
            3,
            b.expand_w,
            Some(b.expand_b),
            STAGE_CONV,
        );
        let fourier = fourier(g, b, exp, FOURIER_INPUT);
        let gate = g.dispatch(
            Some(PIPE_GATE),
            GATE_SPLIT,
            &[exp, fourier],
            HIDDEN as i32,
            h,
            w,
            false,
            WorkSize::Groups(n * ceil_div(h, 8) * ceil_div(w, 16)),
            STAGE_GATE,
            |push| {
                push.weights[0] = b.bands as i32;
                push.weights[1] = b.post as i32;
                push.channel_offset = FOURIER_INPUT + FOURIER as i32;
                push.scratch = PLAIN_PAIRS as i32;
            },
        );
        let z = g.conv(gate, c, 3, b.project_w, Some(b.project_b), STAGE_CONV);
        if let Some(next) = next {
            (x, state) = g.dispatch_pair(
                Some(PIPE_NORM),
                NORM_RESIDUAL_PAIR,
                &[z, state],
                (c, h, w, false),
                (c, h, w, false),
                norm_groups,
                STAGE_NORM,
                |push| {
                    push.weights = [
                        b.gamma as i32,
                        next.norm_scale as i32,
                        next.norm_offset as i32,
                        0,
                    ];
                },
            );
        } else {
            state = g.dispatch(
                Some(PIPE_NORM),
                NORM_RESIDUAL_ONLY,
                &[z, state],
                c,
                h,
                w,
                false,
                norm_groups,
                STAGE_NORM,
                |push| push.weights[0] = b.gamma as i32,
            );
        }
    }

    let (tw, tb) = p.tail_expand;
    let z = g.conv(state, 2 * c, 3, tw, Some(tb), STAGE_CONV);
    let z = g.silu(z);
    let (tw, tb) = p.tail_project;
    let z = g.conv(z, c, 3, tw, Some(tb), STAGE_CONV);
    let z = g.custom(
        OP_ADD,
        &[z, init],
        c,
        h,
        w,
        WorkSize::Elements,
        STAGE_IO,
        |_| {},
    );
    let (tw, tb) = p.last;
    let z = g.conv(z, 3 * SCALE * SCALE, 3, tw, Some(tb), STAGE_CONV);
    g.dispatch(
        None,
        OP_SHUFFLE,
        &[z],
        3,
        h * SCALE,
        w * SCALE,
        true,
        WorkSize::PlanarRgbElements,
        STAGE_IO,
        |_| {},
    )
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    let net = Network::host();
    validate_package(package, net.bytes)?;
    let raw = package.section(3);
    let pipe = |fp32, half| ExtraPipeline {
        fp32,
        mixed: half,
        fp16: half,
        coopmat: None,
    };
    let coopmat = |acc32, acc16| ExtraPipeline {
        fp32: acc32,
        mixed: acc32,
        fp16: acc32,
        coopmat: Some(acc16),
    };

    let session = NhwcSession::open(options, |precision, matrix_shared| {
        let weights = Arc::new(pack_weights(&net, raw, precision)?);
        let graph_weights = Arc::clone(&weights);
        Ok(NhwcModel {
            info: ModelInfo {
                kernel: "gfisrv2",
                scale: SCALE as u32,
                context: 0,
            },
            constraints: TilingConstraints {
                alignment: 1,
                minimum: 1,
                internal_border: 0,
                fixed_spatial_through: 0,
            },
            ops_shader: shaders::GFISRV2_OPS,
            ops_shader_half: shaders::GFISRV2_OPS_HALF,
            extra_pipelines: vec![
                pipe(shaders::GFISRV2_NORM, shaders::GFISRV2_NORM_HALF),
                pipe(shaders::GFISRV2_FFT, shaders::GFISRV2_FFT_HALF),
                pipe(shaders::GFISRV2_SPECTRAL, shaders::GFISRV2_SPECTRAL_HALF),
                pipe(shaders::GFISRV2_GATE, shaders::GFISRV2_GATE_HALF),
                coopmat(
                    shaders::GFISRV2_CONV_EXPAND,
                    shaders::GFISRV2_CONV_EXPAND_FULL_HALF,
                ),
                coopmat(
                    shaders::GFISRV2_CONV_PROJECT,
                    shaders::GFISRV2_CONV_PROJECT_FULL_HALF,
                ),
            ],
            needs_fp32_conv_out: false,
            matrix: matrix_shared > 0 && precision == WeightPrecision::Fp16,
            min_workgroup_size: 256,
            silu_kind: Some(OP_SILU),
            silu_stage: STAGE_CONV,
            stage_names: &STAGE_NAMES,
            weights: weights.bytes.clone(),
            check_shape: Box::new(|shape: Shape| checked_shape(shape).map(|_| ())),
            build_graph: Box::new(move |g, input| build_graph(g, &graph_weights, input)),
        })
    })?;
    Ok(Box::new(session))
}

#[test]
fn stockham_factors_cover_tile_sizes() {
    assert_eq!(
        factor_stockham(256),
        Some(8 | (8 << 8) | (4 << 16) | (1 << 24))
    );
    assert!(factor_stockham(65).is_some());
    assert!(factor_stockham(79).is_none());
    assert!(factor_stockham(1024).is_none());
    assert_eq!(spectrum_lane(29, true), 59);
    // Plain g/v interleave in quads; branch gates and inputs keep their order.
    assert_eq!(
        [0, 5, 79, 80, 127, 128, 133, 207, 208, 255].map(expand_channel),
        [0, 9, 155, 160, 207, 4, 13, 159, 208, 255]
    );
}

#[test]
fn inverse_matches_reference_row_boundaries() {
    assert!(!packed_inverse(128, 30 * 128));
    assert!(packed_inverse(256, 30 * 256));
    assert!(!packed_inverse(256, 4095));
    assert!(packed_inverse(256, 4096));
    assert!(!packed_inverse(512, 16384));
    assert!(!packed_inverse(1024, 2047));
    assert!(packed_inverse(1024, 2048));
}
