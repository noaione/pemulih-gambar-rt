use std::sync::Arc;

use half::f16;
use pemulih_gambar_common::binary::BinaryReader;
use pemulih_gambar_common::{ModelFamily, ModelInfo, ModelPackage, Shape, TilingConstraints};
use pemulih_gambar_vulkan::shaders;

use super::memory::checked_shape;
use super::network::{Filter, Network};
use super::{CONFIGURATION, FEATURES, FOURIER, GROUP_BLOCKS, HIDDEN, SCALE};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::vulkan::nhwc::{
    ExtraPipeline, Graph, NhwcModel, NhwcSession, Tensor, WeightPrecision, WorkSize,
};
use crate::session::SessionOptions;

const OP_PACK_RGB: i32 = 0;
const OP_PACK_BRANCHES: i32 = 1;
const OP_SILU_GATE: i32 = 2;
const OP_CONCAT3: i32 = 3;
const OP_SHUFFLE_RGB: i32 = 4;

const NORM_ONLY: i32 = 0;
const NORM_RESIDUAL_PAIR: i32 = 1;
const NORM_RESIDUAL_ONLY: i32 = 2;

const FFT_DFT_ROWS: i32 = 0;
const FFT_IDFT_ROWS_NORM: i32 = 1;
const FFT_DFT_COLS_NORM: i32 = 0;
const FFT_IDFT_COLS: i32 = 1;

const STOCKHAM_DFT_ROWS: i32 = 0;
const STOCKHAM_DFT_COLS: i32 = 1;
const STOCKHAM_IDFT_COLS: i32 = 2;
const STOCKHAM_IDFT_ROWS_NORM: i32 = 3;

const SPATIAL_SQUARE: i32 = 0;
const SPATIAL_ROW: i32 = 1;
const SPATIAL_COLUMN: i32 = 2;

const PIPE_NORM: usize = 0;
const PIPE_FFT_ROWS: usize = 1;
const PIPE_FFT_COLS: usize = 2;
const PIPE_SPATIAL: usize = 3;
const PIPE_FFT_STOCKHAM: usize = 4;
const PIPE_SPECTRAL_NORM: usize = 5;
const PIPE_SPECTRAL_FPE: usize = 6;

const STAGE_IO: usize = 0;
const STAGE_NORM: usize = 1;
const STAGE_CONV: usize = 2;
const STAGE_FFT: usize = 3;
const STAGE_SPATIAL: usize = 4;
const STAGE_GATE: usize = 5;

const STAGE_NAMES: [&str; 6] = [
    "gpu_io_ns",
    "gpu_norm_ns",
    "gpu_conv_ns",
    "gpu_fft_ns",
    "gpu_spatial_ns",
    "gpu_gate_ns",
];

#[derive(Clone, Copy)]
struct BlockOffsets {
    norm: usize,
    spectral_norm: usize,
    inverse_norm: usize,
    expand_w: usize,
    expand_b: usize,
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
}

struct PackedWeights {
    bytes: Vec<u8>,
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
                    "FiGSR weights exceed the finite FP16 range".into(),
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
    precision: WeightPrecision,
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
    precision: WeightPrecision,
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
    precision: WeightPrecision,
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

fn pack_weights(net: &Network, raw: &[u8], precision: WeightPrecision) -> Result<PackedWeights> {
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
        let (expand_w, expand_b) = pack_filter(&mut bytes, raw, b.expand, precision)?;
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
        let (project_w, project_b) = pack_filter(&mut bytes, raw, b.project, precision)?;
        blocks.push(BlockOffsets {
            norm,
            spectral_norm,
            inverse_norm,
            expand_w,
            expand_b,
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
        });
    }

    let (end_w, end_b) = pack_filter(&mut bytes, raw, net.end, precision)?;
    let (combine_w, combine_b) = pack_filter(&mut bytes, raw, net.combine, precision)?;
    let (tail_w, tail_b) = pack_filter(&mut bytes, raw, net.tail, precision)?;

    Ok(PackedWeights {
        bytes,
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
    })
}

fn build_graph(g: &mut Graph, p: &PackedWeights, input: Tensor) -> Tensor {
    let n = g.batch();
    let ph = input.h + 8 + input.h % 2;
    let pw = input.w + 8 + input.w % 2;
    let bins = pw / 2 + 1;

    let norm_groups = ceil_div(n * ph * pw, 8);
    let dft_row_groups = n * ph * ceil_div(bins, 64);
    let idft_row_groups = n * ph * ceil_div(pw, 64);
    let col_groups = n * ceil_div(ph, 8) * ceil_div(bins, 16);
    let spatial_sq_groups = n * ceil_div(ph, 16) * ceil_div(pw, 16);
    let spatial16_groups = n * ceil_div(ph, 8) * ceil_div(pw, 16);
    let spatial_row_groups = n * ceil_div(ph, 4) * ceil_div(pw, 32);

    let w_factors = factor_stockham(pw).filter(|_| pw <= 264);
    let h_factors = factor_stockham(ph);
    let stockham_col_stride = if ph <= 264 { 2 } else { 1 };
    let stockham_col_groups = n * ceil_div(bins, stockham_col_stride) * 4;

    let pad = g.custom(
        OP_PACK_RGB,
        &[input],
        8,
        ph,
        pw,
        WorkSize::Pixels,
        STAGE_IO,
        |push| {
            push.weights[0] = p.rgb as i32;
        },
    );
    let stem = g.conv(pad, FEATURES, 3, p.head_w, Some(p.head_b), STAGE_CONV);
    let mut state = stem;
    let mut middle = stem;

    let mut x = g.dispatch(
        Some(PIPE_NORM),
        NORM_ONLY,
        &[state],
        FEATURES,
        ph,
        pw,
        false,
        WorkSize::Groups(norm_groups),
        STAGE_NORM,
        |push| {
            push.weights[0] = p.blocks[0].norm as i32;
        },
    );

    for (bi, b) in p.blocks.iter().enumerate() {
        let exp = g.conv(x, 2 * HIDDEN, 3, b.expand_w, Some(b.expand_b), STAGE_CONV);

        let dft_rows = if let Some(factors) = w_factors {
            g.dispatch(
                Some(PIPE_FFT_STOCKHAM),
                STOCKHAM_DFT_ROWS,
                &[exp],
                2 * 2 * FOURIER,
                ph,
                bins,
                true,
                WorkSize::Groups(n * ph),
                STAGE_FFT,
                |push| {
                    push.input_w = pw;
                    push.channel_offset = 128;
                    push.scratch = factors;
                },
            )
        } else {
            g.dispatch(
                Some(PIPE_FFT_ROWS),
                FFT_DFT_ROWS,
                &[exp],
                2 * 2 * FOURIER,
                ph,
                bins,
                true,
                WorkSize::Groups(dft_row_groups),
                STAGE_FFT,
                |push| {
                    push.input_w = pw;
                    push.channel_offset = 128;
                },
            )
        };
        let spec = if let Some(factors) = h_factors {
            let raw_spec = g.dispatch(
                Some(PIPE_FFT_STOCKHAM),
                STOCKHAM_DFT_COLS,
                &[dft_rows],
                2 * 2 * FOURIER,
                ph,
                bins,
                true,
                WorkSize::Groups(stockham_col_groups),
                STAGE_FFT,
                |push| {
                    push.input_w = stockham_col_stride;
                    push.scratch = factors;
                },
            );
            g.dispatch(
                Some(PIPE_SPECTRAL_NORM),
                0,
                &[raw_spec],
                2 * 2 * FOURIER,
                ph,
                bins,
                true,
                WorkSize::Groups(ceil_div(n * ph * bins, 16)),
                STAGE_FFT,
                |push| {
                    push.weights[0] = b.spectral_norm as i32;
                },
            )
        } else {
            g.dispatch(
                Some(PIPE_FFT_COLS),
                FFT_DFT_COLS_NORM,
                &[dft_rows],
                2 * 2 * FOURIER,
                ph,
                bins,
                true,
                WorkSize::Groups(col_groups),
                STAGE_FFT,
                |push| {
                    push.weights[0] = b.spectral_norm as i32;
                },
            )
        };
        let gelu = g.dispatch(
            Some(PIPE_SPECTRAL_FPE),
            0,
            &[spec],
            2 * 2 * FOURIER,
            ph,
            bins,
            true,
            WorkSize::Groups(col_groups),
            STAGE_FFT,
            |push| {
                push.weights = [
                    b.fpe_w as i32,
                    b.fpe_b as i32,
                    b.fdc_w as i32,
                    b.fdc_b as i32,
                ];
            },
        );
        let icols = if let Some(factors) = h_factors {
            g.dispatch(
                Some(PIPE_FFT_STOCKHAM),
                STOCKHAM_IDFT_COLS,
                &[gelu],
                2 * 2 * FOURIER,
                ph,
                bins,
                true,
                WorkSize::Groups(stockham_col_groups),
                STAGE_FFT,
                |push| {
                    push.input_w = stockham_col_stride;
                    push.scratch = factors;
                },
            )
        } else {
            g.dispatch(
                Some(PIPE_FFT_COLS),
                FFT_IDFT_COLS,
                &[gelu],
                2 * 2 * FOURIER,
                ph,
                bins,
                true,
                WorkSize::Groups(col_groups),
                STAGE_FFT,
                |_| {},
            )
        };
        let inv_norm = if let Some(factors) = w_factors.filter(|_| pw <= 264) {
            g.dispatch(
                Some(PIPE_FFT_STOCKHAM),
                STOCKHAM_IDFT_ROWS_NORM,
                &[icols],
                FOURIER,
                ph,
                pw,
                false,
                WorkSize::Groups(n * ph),
                STAGE_FFT,
                |push| {
                    push.input_w = bins;
                    push.weights[0] = b.inverse_norm as i32;
                    push.scratch = factors;
                },
            )
        } else {
            g.dispatch(
                Some(PIPE_FFT_ROWS),
                FFT_IDFT_ROWS_NORM,
                &[icols],
                FOURIER,
                ph,
                pw,
                false,
                WorkSize::Groups(idft_row_groups),
                STAGE_FFT,
                |push| {
                    push.input_w = bins;
                    push.weights[0] = b.inverse_norm as i32;
                },
            )
        };

        let sq = g.dispatch(
            Some(PIPE_SPATIAL),
            SPATIAL_SQUARE,
            &[exp],
            FOURIER,
            ph,
            pw,
            false,
            WorkSize::Groups(spatial_sq_groups),
            STAGE_SPATIAL,
            |push| {
                push.channel_offset = 136;
                push.weights[0] = b.square_w as i32;
                push.weights[1] = b.square_b as i32;
            },
        );
        let row = g.dispatch(
            Some(PIPE_SPATIAL),
            SPATIAL_ROW,
            &[exp],
            FOURIER,
            ph,
            pw,
            false,
            WorkSize::Groups(spatial_row_groups),
            STAGE_SPATIAL,
            |push| {
                push.channel_offset = 144;
                push.weights[0] = b.row_w as i32;
                push.weights[1] = b.row_b as i32;
            },
        );
        let col = g.dispatch(
            Some(PIPE_SPATIAL),
            SPATIAL_COLUMN,
            &[exp],
            FOURIER,
            ph,
            pw,
            false,
            WorkSize::Groups(spatial16_groups),
            STAGE_SPATIAL,
            |push| {
                push.channel_offset = 152;
                push.weights[0] = b.col_w as i32;
                push.weights[1] = b.col_b as i32;
            },
        );

        let branches = g.custom(
            OP_PACK_BRANCHES,
            &[inv_norm, sq, row, col],
            4 * FOURIER,
            ph,
            pw,
            WorkSize::Groups(ceil_div(n * ph * pw, 32)),
            STAGE_GATE,
            |_| {},
        );
        let gate = g.custom(
            OP_SILU_GATE,
            &[exp, branches],
            HIDDEN,
            ph,
            pw,
            WorkSize::Groups(ceil_div(n * ph * pw, 16)),
            STAGE_GATE,
            |_| {},
        );
        let update = g.conv(
            gate,
            FEATURES,
            3,
            b.project_w,
            Some(b.project_b),
            STAGE_CONV,
        );

        if bi + 1 < p.blocks.len() {
            let (norm_next, state_next) = g.dispatch_pair(
                Some(PIPE_NORM),
                NORM_RESIDUAL_PAIR,
                &[state, update],
                (FEATURES, ph, pw, false),
                (FEATURES, ph, pw, false),
                WorkSize::Groups(norm_groups),
                STAGE_NORM,
                |push| {
                    push.weights[0] = p.blocks[bi + 1].norm as i32;
                },
            );
            state = state_next;
            x = norm_next;
            if bi + 1 == GROUP_BLOCKS as usize {
                middle = state;
            }
        } else {
            state = g.dispatch(
                Some(PIPE_NORM),
                NORM_RESIDUAL_ONLY,
                &[state, update],
                FEATURES,
                ph,
                pw,
                false,
                WorkSize::Groups(norm_groups),
                STAGE_NORM,
                |_| {},
            );
        }
    }

    let end = g.conv(state, FEATURES, 3, p.end_w, Some(p.end_b), STAGE_CONV);
    let cat = g.custom(
        OP_CONCAT3,
        &[end, stem, middle],
        3 * FEATURES,
        ph,
        pw,
        WorkSize::Groups(ceil_div(n * ph * pw, 8)),
        STAGE_GATE,
        |_| {},
    );
    let combined = g.conv(cat, FEATURES, 1, p.combine_w, Some(p.combine_b), STAGE_CONV);
    let tail = g.conv(combined, 16, 3, p.tail_w, Some(p.tail_b), STAGE_CONV);

    g.dispatch(
        None,
        OP_SHUFFLE_RGB,
        &[tail],
        3,
        SCALE * input.h,
        SCALE * input.w,
        true,
        WorkSize::PlanarRgbElements,
        STAGE_IO,
        |push| {
            push.weights[0] = p.rgb as i32;
        },
    )
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    let net = Network::new(4);
    validate_package(package, net.bytes)?;
    let raw = package.section(3);

    let session = NhwcSession::open(options, |precision, _| {
        let weights = Arc::new(pack_weights(&net, raw, precision)?);
        let graph_weights = Arc::clone(&weights);
        Ok(NhwcModel {
            info: ModelInfo {
                kernel: "figsr",
                scale: SCALE as u32,
                context: 0,
            },
            constraints: TilingConstraints {
                alignment: 2,
                minimum: 6,
                internal_border: 8,
                fixed_spatial_through: 0,
            },
            ops_shader: shaders::FIGSR_OPS,
            ops_shader_half: shaders::FIGSR_OPS_HALF,
            extra_pipelines: vec![
                ExtraPipeline {
                    fp32: shaders::FIGSR_NORM,
                    mixed: shaders::FIGSR_NORM_HALF,
                    fp16: shaders::FIGSR_NORM_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: shaders::FIGSR_FFT_ROWS,
                    mixed: shaders::FIGSR_FFT_ROWS_HALF,
                    fp16: shaders::FIGSR_FFT_ROWS_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: shaders::FIGSR_FFT_COLS,
                    mixed: shaders::FIGSR_FFT_COLS_HALF,
                    fp16: shaders::FIGSR_FFT_COLS_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: shaders::FIGSR_SPATIAL_CONV,
                    mixed: shaders::FIGSR_SPATIAL_CONV_HALF,
                    fp16: shaders::FIGSR_SPATIAL_CONV_HALF_MATH,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: shaders::FIGSR_FFT_STOCKHAM,
                    mixed: shaders::FIGSR_FFT_STOCKHAM_HALF,
                    fp16: shaders::FIGSR_FFT_STOCKHAM_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: shaders::FIGSR_SPECTRAL_NORM,
                    mixed: shaders::FIGSR_SPECTRAL_NORM_HALF,
                    fp16: shaders::FIGSR_SPECTRAL_NORM_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: shaders::FIGSR_SPECTRAL_FPE,
                    mixed: shaders::FIGSR_SPECTRAL_FPE_HALF,
                    fp16: shaders::FIGSR_SPECTRAL_FPE_HALF,
                    coopmat: None,
                },
            ],
            needs_fp32_conv_out: false,
            matrix: false,
            min_workgroup_size: 128,
            silu_kind: None,
            silu_stage: STAGE_CONV,
            stage_names: &STAGE_NAMES,
            weights: weights.bytes.clone(),
            check_shape: Box::new(|shape: Shape| checked_shape(shape).map(|_| ())),
            build_graph: Box::new(move |g, input| build_graph(g, &graph_weights, input)),
        })
    })?;
    Ok(Box::new(session))
}
