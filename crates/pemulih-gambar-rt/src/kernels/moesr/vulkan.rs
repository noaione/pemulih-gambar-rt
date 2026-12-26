use std::sync::Arc;

use half::f16;
use pemulih_gambar_common::binary::BinaryReader;
use pemulih_gambar_common::{ModelFamily, ModelInfo, ModelPackage, Shape, TilingConstraints};
use pemulih_gambar_vulkan::shaders;

use super::memory::checked_shape;
use super::network::{Block, Filter, Network};
use super::{CHANNELS, CONFIGURATION, FULL_HIDDEN, REDUCED_HIDDEN, SCALE};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::vulkan::nhwc::{
    ExtraPipeline, Graph, NhwcModel, NhwcSession, Tensor, WeightPrecision, WorkSize,
};
use crate::session::SessionOptions;

const OP_INPUT_CONV: i32 = 0;
const OP_OUTPUT_SHUFFLE: i32 = 1;

const NORM_MISH_RESIDUAL_PAIR: i32 = 0;
const NORM_MISH_RESIDUAL_ONLY: i32 = 1;
const NORM_REDUCE_PAIR: i32 = 2;
const NORM_SHUFFLE_RESIDUAL_PAIR: i32 = 3;
const NORM_SHUFFLE_RESIDUAL_LAST: i32 = 4;

const PIPE_NORM: usize = 0;
const PIPE_GATE: usize = 1;
const PIPE_GATE_MISH: usize = 2;

const STAGE_IO: usize = 0;
const STAGE_NORM: usize = 1;
const STAGE_CONV: usize = 2;
const STAGE_GATE: usize = 3;

const STAGE_NAMES: [&str; 4] = ["gpu_io_ns", "gpu_norm_ns", "gpu_conv_ns", "gpu_gate_ns"];

const FULL_PLAIN: usize = FULL_HIDDEN - 24;
const FULL_PLAIN_PAD: usize = FULL_PLAIN.div_ceil(8) * 8; // 152
const FULL_GATE_CH: i32 = (FULL_PLAIN_PAD + 24) as i32; // 176
const FULL_EXP_CH: i32 = FULL_GATE_CH * 2; // 352

const REDUCED_PLAIN: usize = REDUCED_HIDDEN - 24; // 72
const REDUCED_GATE_CH: i32 = (REDUCED_PLAIN + 24) as i32; // 96
const REDUCED_EXP_CH: i32 = REDUCED_GATE_CH * 2; // 192

#[derive(Clone, Copy)]
struct BlockOffsets {
    norm_w: usize,
    norm_b: usize,
    expand_w: usize,
    expand_b: usize,
    dw_w: usize,
    dw_b: usize,
    project_w: usize,
    project_b: usize,
    gamma: usize,
}

struct GroupOffsets {
    full: Vec<BlockOffsets>,
    down_w: usize,
    down_b: usize,
    reduced: Vec<BlockOffsets>,
    up_w: usize,
    up_b: usize,
}

struct PackedWeights {
    bytes: Vec<u8>,
    first_w: usize,
    first_b: usize,
    groups: Vec<GroupOffsets>,
    last_w: usize,
    last_b: usize,
}

fn ceil_div(value: i32, divisor: i32) -> i32 {
    (value - 1) / divisor + 1
}

fn validate_package(package: &ModelPackage, expected_bytes: usize) -> Result<()> {
    if package.family != ModelFamily::MoESR
        || (package.schema != 1 && package.schema != ModelFamily::MoESR.expected_schema())
    {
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

fn read_dense_as_f32(data: &[u8], byte_offset: usize, count: usize, src_is_f32: bool) -> Vec<f32> {
    if src_is_f32 {
        read_f32_slice(data, byte_offset, count)
    } else {
        read_f16_as_f32(data, byte_offset, count)
    }
}

fn push_f32_slice(out: &mut Vec<u8>, values: &[f32]) -> usize {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    start
}

fn push_conv_weights(out: &mut Vec<u8>, values: &[f32], precision: WeightPrecision) -> usize {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    if precision == WeightPrecision::Fp32 {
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

fn push_conv_bias(out: &mut Vec<u8>, values: &[f32], precision: WeightPrecision) -> Result<usize> {
    let start = out.len().div_ceil(16) * 16;
    out.resize(start, 0);
    if precision == WeightPrecision::Fp16 {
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

fn pack_dense_filter(
    out: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    cin: usize,
    cout: usize,
    precision: WeightPrecision,
    src_is_f32: bool,
) -> Result<(usize, usize)> {
    let w_vals = read_dense_as_f32(raw, f.weight, cout * 9 * cin, src_is_f32);
    let b_vals = read_f32_slice(raw, f.bias, cout);
    let w_off = push_conv_weights(out, &w_vals, precision);
    let b_off = push_conv_bias(out, &b_vals, precision)?;
    Ok((w_off, b_off))
}

fn pack_block(
    out: &mut Vec<u8>,
    raw: &[u8],
    b: &Block,
    hidden: usize,
    precision: WeightPrecision,
    src_is_f32: bool,
) -> Result<BlockOffsets> {
    let norm_w = push_f32_slice(out, &read_f32_slice(raw, b.norm_weight, CHANNELS));
    let norm_b = push_f32_slice(out, &read_f32_slice(raw, b.norm_bias, CHANNELS));

    let plain = hidden - 24;
    let plain_pad = plain.div_ceil(8) * 8;
    let exp_cout = 2 * (plain_pad + 24);
    let row_elems = 9 * CHANNELS;
    let src_exp_w = read_dense_as_f32(raw, b.expand.weight, 2 * hidden * row_elems, src_is_f32);
    let src_exp_b = read_f32_slice(raw, b.expand.bias, 2 * hidden);
    let mut dst_exp_w = vec![0.0f32; exp_cout * row_elems];
    let mut dst_exp_b = vec![0.0f32; exp_cout];

    for o in 0..(2 * hidden) {
        let is_val = o >= hidden;
        let k = if is_val { o - hidden } else { o };
        let dst_o = if k < plain {
            (k / 4) * 8 + if is_val { 4 } else { 0 } + (k % 4)
        } else {
            let branch = k - plain;
            2 * plain_pad + if is_val { 24 } else { 0 } + branch
        };
        dst_exp_w[dst_o * row_elems..(dst_o + 1) * row_elems]
            .copy_from_slice(&src_exp_w[o * row_elems..(o + 1) * row_elems]);
        dst_exp_b[dst_o] = src_exp_b[o];
    }
    let expand_w = push_conv_weights(out, &dst_exp_w, precision);
    let expand_b = push_conv_bias(out, &dst_exp_b, precision)?;

    // Concatenate depthwise square(9), row(11), column(11) weights transposed [c=8, taps] -> [taps, c=8]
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
    let src_proj_w = read_dense_as_f32(raw, b.project.weight, CHANNELS * 9 * hidden, src_is_f32);
    let mut dst_proj_w = vec![0.0f32; CHANNELS * 9 * gate_cin];
    for oc in 0..CHANNELS {
        for tap in 0..9 {
            for ic in 0..hidden {
                let dst_ic = if ic < plain {
                    ic
                } else {
                    plain_pad + (ic - plain)
                };
                dst_proj_w[(oc * 9 + tap) * gate_cin + dst_ic] =
                    src_proj_w[(oc * 9 + tap) * hidden + ic];
            }
        }
    }
    let project_w = push_conv_weights(out, &dst_proj_w, precision);
    let project_b = push_conv_bias(
        out,
        &read_f32_slice(raw, b.project.bias, CHANNELS),
        precision,
    )?;
    let gamma = push_f32_slice(out, &read_f32_slice(raw, b.gamma, CHANNELS));

    Ok(BlockOffsets {
        norm_w,
        norm_b,
        expand_w,
        expand_b,
        dw_w,
        dw_b,
        project_w,
        project_b,
        gamma,
    })
}

fn pack_weights(
    net: &Network,
    raw: &[u8],
    precision: WeightPrecision,
    src_is_f32: bool,
) -> Result<PackedWeights> {
    let mut bytes = Vec::with_capacity(net.bytes);

    // Reorder first (3 -> 64, 3x3) from [o, tap(ky*3+kx), c] -> [o, c, ky, kx] in FP32
    let first_src = read_dense_as_f32(raw, net.first.weight, CHANNELS * 9 * 3, src_is_f32);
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
            full.push(pack_block(
                &mut bytes,
                raw,
                b,
                FULL_HIDDEN,
                precision,
                src_is_f32,
            )?);
        }
        let (down_w, down_b) = pack_dense_filter(
            &mut bytes,
            raw,
            g.down,
            CHANNELS,
            CHANNELS / 4,
            precision,
            src_is_f32,
        )?;
        let mut reduced = Vec::with_capacity(g.reduced.len());
        for b in &g.reduced {
            reduced.push(pack_block(
                &mut bytes,
                raw,
                b,
                REDUCED_HIDDEN,
                precision,
                src_is_f32,
            )?);
        }
        let (up_w, up_b) = pack_dense_filter(
            &mut bytes,
            raw,
            g.up,
            CHANNELS,
            4 * CHANNELS,
            precision,
            src_is_f32,
        )?;
        groups.push(GroupOffsets {
            full,
            down_w,
            down_b,
            reduced,
            up_w,
            up_b,
        });
    }

    let (last_w, last_b) = pack_dense_filter(
        &mut bytes,
        raw,
        net.last,
        CHANNELS,
        3 * (SCALE as usize) * (SCALE as usize),
        precision,
        src_is_f32,
    )?;

    Ok(PackedWeights {
        bytes,
        first_w,
        first_b,
        groups,
        last_w,
        last_b,
    })
}

fn build_graph(g: &mut Graph, p: &PackedWeights, input: Tensor) -> Tensor {
    let n = g.batch();
    let ph = input.h + input.h % 2;
    let pw = input.w + input.w % 2;
    let c = CHANNELS as i32;

    let full_norm_groups = ceil_div(n * ph * pw, 16);
    let red_norm_groups = ceil_div(n * (ph / 2) * (pw / 2), 16);
    let full_gate_groups = n * ceil_div(ph, 8) * ceil_div(pw, 16);
    let red_gate_groups = n * ceil_div(ph / 2, 8) * ceil_div(pw / 2, 16);

    let (mut norm_x, mut x) = g.dispatch_pair(
        None,
        OP_INPUT_CONV,
        &[input],
        (c, ph, pw, false),
        (c, ph, pw, false),
        WorkSize::Pixels,
        STAGE_IO,
        |push| {
            push.weights = [
                p.first_w as i32,
                p.first_b as i32,
                p.groups[0].full[0].norm_w as i32,
                p.groups[0].full[0].norm_b as i32,
            ];
        },
    );
    let init = x;

    for (gi, grp) in p.groups.iter().enumerate() {
        for (bi, b) in grp.full.iter().enumerate() {
            let exp = g.conv(
                norm_x,
                FULL_EXP_CH,
                3,
                b.expand_w,
                Some(b.expand_b),
                STAGE_CONV,
            );
            let dw = g.dispatch(
                Some(PIPE_GATE),
                0,
                &[exp],
                24,
                ph,
                pw,
                false,
                WorkSize::Groups(full_gate_groups),
                STAGE_GATE,
                |push| {
                    push.channel_offset = (2 * FULL_PLAIN_PAD + 24) as i32;
                    push.weights[0] = b.dw_w as i32;
                    push.weights[1] = b.dw_b as i32;
                },
            );
            let gate = g.dispatch(
                Some(PIPE_GATE_MISH),
                0,
                &[exp, dw],
                FULL_GATE_CH,
                ph,
                pw,
                false,
                WorkSize::Groups(ceil_div(n * ph * pw, 8)),
                STAGE_GATE,
                |_| {},
            );
            let projected = g.conv(gate, c, 3, b.project_w, Some(b.project_b), STAGE_CONV);
            if bi + 1 < grp.full.len() {
                let next_b = &grp.full[bi + 1];
                let (nx, xs) = g.dispatch_pair(
                    Some(PIPE_NORM),
                    NORM_MISH_RESIDUAL_PAIR,
                    &[projected, x],
                    (c, ph, pw, false),
                    (c, ph, pw, false),
                    WorkSize::Groups(full_norm_groups),
                    STAGE_NORM,
                    |push| {
                        push.weights = [
                            b.gamma as i32,
                            next_b.norm_w as i32,
                            next_b.norm_b as i32,
                            0,
                        ];
                    },
                );
                norm_x = nx;
                x = xs;
            } else {
                x = g.dispatch(
                    Some(PIPE_NORM),
                    NORM_MISH_RESIDUAL_ONLY,
                    &[projected, x],
                    c,
                    ph,
                    pw,
                    false,
                    WorkSize::Groups(full_norm_groups),
                    STAGE_NORM,
                    |push| {
                        push.weights[0] = b.gamma as i32;
                    },
                );
            }
        }

        let x_after_full = x;
        let down = g.conv(
            x_after_full,
            c / 4,
            3,
            grp.down_w,
            Some(grp.down_b),
            STAGE_CONV,
        );
        let (mut norm_low, mut low) = g.dispatch_pair(
            Some(PIPE_NORM),
            NORM_REDUCE_PAIR,
            &[down],
            (c, ph / 2, pw / 2, false),
            (c, ph / 2, pw / 2, false),
            WorkSize::Groups(red_norm_groups),
            STAGE_NORM,
            |push| {
                push.weights[1] = grp.reduced[0].norm_w as i32;
                push.weights[2] = grp.reduced[0].norm_b as i32;
            },
        );

        for (bi, b) in grp.reduced.iter().enumerate() {
            let exp = g.conv(
                norm_low,
                REDUCED_EXP_CH,
                3,
                b.expand_w,
                Some(b.expand_b),
                STAGE_CONV,
            );
            let dw = g.dispatch(
                Some(PIPE_GATE),
                0,
                &[exp],
                24,
                ph / 2,
                pw / 2,
                false,
                WorkSize::Groups(red_gate_groups),
                STAGE_GATE,
                |push| {
                    push.channel_offset = (2 * REDUCED_PLAIN + 24) as i32;
                    push.weights[0] = b.dw_w as i32;
                    push.weights[1] = b.dw_b as i32;
                },
            );
            let gate = g.dispatch(
                Some(PIPE_GATE_MISH),
                0,
                &[exp, dw],
                REDUCED_GATE_CH,
                ph / 2,
                pw / 2,
                false,
                WorkSize::Groups(ceil_div(n * (ph / 2) * (pw / 2), 8)),
                STAGE_GATE,
                |_| {},
            );
            let projected = g.conv(gate, c, 3, b.project_w, Some(b.project_b), STAGE_CONV);
            if bi + 1 < grp.reduced.len() {
                let next_b = &grp.reduced[bi + 1];
                let (nl, ls) = g.dispatch_pair(
                    Some(PIPE_NORM),
                    NORM_MISH_RESIDUAL_PAIR,
                    &[projected, low],
                    (c, ph / 2, pw / 2, false),
                    (c, ph / 2, pw / 2, false),
                    WorkSize::Groups(red_norm_groups),
                    STAGE_NORM,
                    |push| {
                        push.weights = [
                            b.gamma as i32,
                            next_b.norm_w as i32,
                            next_b.norm_b as i32,
                            0,
                        ];
                    },
                );
                norm_low = nl;
                low = ls;
            } else {
                low = g.dispatch(
                    Some(PIPE_NORM),
                    NORM_MISH_RESIDUAL_ONLY,
                    &[projected, low],
                    c,
                    ph / 2,
                    pw / 2,
                    false,
                    WorkSize::Groups(red_norm_groups),
                    STAGE_NORM,
                    |push| {
                        push.weights[0] = b.gamma as i32;
                    },
                );
            }
        }

        let up = g.conv(low, 4 * c, 3, grp.up_w, Some(grp.up_b), STAGE_CONV);
        if gi + 1 < p.groups.len() {
            let next_grp = &p.groups[gi + 1];
            let (nx, xs) = g.dispatch_pair(
                Some(PIPE_NORM),
                NORM_SHUFFLE_RESIDUAL_PAIR,
                &[up, x_after_full],
                (c, ph, pw, false),
                (c, ph, pw, false),
                WorkSize::Groups(full_norm_groups),
                STAGE_NORM,
                |push| {
                    push.weights[1] = next_grp.full[0].norm_w as i32;
                    push.weights[2] = next_grp.full[0].norm_b as i32;
                },
            );
            norm_x = nx;
            x = xs;
        } else {
            x = g.dispatch(
                Some(PIPE_NORM),
                NORM_SHUFFLE_RESIDUAL_LAST,
                &[up, x_after_full, init],
                c,
                ph,
                pw,
                false,
                WorkSize::Groups(full_norm_groups),
                STAGE_NORM,
                |_| {},
            );
        }
    }

    let tail = g.conv(
        x,
        3 * SCALE * SCALE,
        3,
        p.last_w,
        Some(p.last_b),
        STAGE_CONV,
    );
    g.dispatch(
        None,
        OP_OUTPUT_SHUFFLE,
        &[tail],
        3,
        input.h * SCALE,
        input.w * SCALE,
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
    let net = Network::source(package.schema);
    validate_package(package, net.bytes)?;
    let raw = package.section(3);
    let src_is_f32 = package.schema >= 2;

    let session = NhwcSession::open(options, |precision, _| {
        let weights = Arc::new(pack_weights(&net, raw, precision, src_is_f32)?);
        let graph_weights = Arc::clone(&weights);
        Ok(NhwcModel {
            info: ModelInfo {
                kernel: "moesr",
                scale: SCALE as u32,
                context: 0,
            },
            constraints: TilingConstraints {
                alignment: 2,
                minimum: 2,
                internal_border: 0,
                fixed_spatial_through: 0,
            },
            ops_shader: shaders::MOESR_OPS,
            ops_shader_half: shaders::MOESR_OPS_HALF,
            extra_pipelines: vec![
                ExtraPipeline {
                    fp32: shaders::MOESR_NORM,
                    mixed: shaders::MOESR_NORM_HALF,
                    fp16: shaders::MOESR_NORM_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: shaders::MOESR_GATE_FUSED,
                    mixed: shaders::MOESR_GATE_FUSED_HALF,
                    fp16: shaders::MOESR_GATE_FUSED_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: shaders::MOESR_GATE_MISH,
                    mixed: shaders::MOESR_GATE_MISH_HALF,
                    fp16: shaders::MOESR_GATE_MISH_HALF,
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
