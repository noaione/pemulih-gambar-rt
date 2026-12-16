use std::sync::Arc;

use half::f16;
use pemulih_gambar_common::{ModelFamily, ModelInfo, ModelPackage, Shape, TilingConstraints};
use pemulih_gambar_vulkan::shaders;

use super::network::{Architecture, Filter, Network, UpsamplerKind, parse_architecture};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::vulkan::nhwc::{
    ExtraPipeline, Graph, NhwcModel, NhwcSession, Tensor, WeightPrecision, WorkSize,
};
use crate::session::SessionOptions;

const OP_INPUT_STEM_NORM: i32 = 0;
const OP_MISH: i32 = 1;
const OP_SC0_MISH: i32 = 2;
const OP_TAIL_MERGE_SC11: i32 = 3;
const OP_ENSEMBLE_SHUFFLE: i32 = 4;
const OP_DYSAMPLE: i32 = 5;
const OP_DYS_END_RGB: i32 = 6;

const NORM_SHIFTED_RESIDUAL_PAIR: i32 = 0;
const NORM_SHIFTED_RESIDUAL_ONLY: i32 = 1;

const PIPE_NORM: usize = 0;
const PIPE_GATE_SPLIT: usize = 1;
const PIPE_DW_CONV: usize = 2;

const STAGE_IO: usize = 0;
const STAGE_NORM: usize = 1;
const STAGE_CONV: usize = 2;
const STAGE_GATE: usize = 3;
const STAGE_DW: usize = 4;

const STAGE_NAMES: [&str; 5] = [
    "gpu_io_ns",
    "gpu_norm_ns",
    "gpu_conv_ns",
    "gpu_gate_ns",
    "gpu_dw_ns",
];

#[derive(Clone, Copy)]
struct BlockOffsets {
    norm_w: usize,
    norm_b: usize,
    fc1_w: usize,
    fc1_b: usize,
    dw_w: usize,
    dw_b: usize,
    fc2_w: usize,
    fc2_b: usize,
}

enum UpsamplerOffsets {
    Gps {
        up_w: usize,
        up_b: usize,
        up_lanes: i32,
        ensemble: i32,
    },
    Dys {
        off_w: usize,
        off_b: usize,
        scope_w: usize,
        off_lanes: i32,
        groups: i32,
        end_w: usize,
        end_b: usize,
    },
}

struct PackedWeights {
    bytes: Vec<u8>,
    arch: Architecture,
    stem_w: usize,
    stem_b: usize,
    blocks: Vec<BlockOffsets>,
    tail0_w: usize,
    tail0_b: usize,
    tail1_w: usize,
    tail1_b: usize,
    tail2_w: usize,
    tail2_b: usize,
    sc0_w: usize,
    sc0_b: usize,
    sc1_w: usize,
    sc1_b: usize,
    sc11_w: usize,
    sc11_b: usize,
    upsampler: UpsamplerOffsets,
}

fn ceil_div(value: i32, divisor: i32) -> i32 {
    (value - 1) / divisor + 1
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

fn push_weight(dst: &mut Vec<u8>, value: f32, half: bool) -> Result<()> {
    if half {
        let bits = f16::from_f32(value).to_bits();
        if (bits & 0x7fff) >= 0x7c00 {
            return Err(InferError::InvalidArgument(
                "MoSR weight exceeds finite FP16 range".into(),
            ));
        }
        dst.extend_from_slice(&bits.to_le_bytes());
    } else {
        dst.extend_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

fn push_bias(
    dst: &mut Vec<u8>,
    raw: &[u8],
    byte_off: usize,
    count: usize,
    cout_pad: usize,
    p: WeightPrecision,
) -> Result<usize> {
    let aligned = align_up(dst.len(), 16);
    dst.resize(aligned, 0);
    let half = p == WeightPrecision::Fp16;
    for i in 0..cout_pad {
        let v = if i < count {
            read_f32(raw, byte_off, i)
        } else {
            0.0
        };
        push_weight(dst, v, half)?;
    }
    Ok(aligned)
}

fn pack_conv_ohwi(
    dst: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    cout_pad: usize,
    p: WeightPrecision,
) -> Result<usize> {
    let aligned = align_up(dst.len(), 16);
    dst.resize(aligned, 0);
    let half = p != WeightPrecision::Fp32;
    let taps = f.k * f.k;
    for oc in 0..cout_pad {
        for tap in 0..taps {
            for ic in 0..f.cin {
                let v = if oc < f.cout {
                    read_f32(raw, f.weight, (oc * f.cin + ic) * taps + tap)
                } else {
                    0.0
                };
                push_weight(dst, v, half)?;
            }
        }
    }
    Ok(aligned)
}

fn pack_conv_ohwi_with_bias(
    dst: &mut Vec<u8>,
    raw: &[u8],
    f: Filter,
    cout_pad: usize,
    p: WeightPrecision,
) -> Result<(usize, usize)> {
    let w = pack_conv_ohwi(dst, raw, f, cout_pad, p)?;
    let b = push_bias(dst, raw, f.bias, f.cout, cout_pad, p)?;
    Ok((w, b))
}

fn pack_dw(dst: &mut Vec<u8>, raw: &[u8], f: Filter, p: WeightPrecision) -> Result<(usize, usize)> {
    let aligned = align_up(dst.len(), 16);
    dst.resize(aligned, 0);
    let half = p != WeightPrecision::Fp32;
    let taps = f.k * f.k;
    let slices = f.cout / 8;
    for slice in 0..slices {
        for tap in 0..taps {
            for c in 0..8 {
                let oc = slice * 8 + c;
                let v = read_f32(raw, f.weight, oc * taps + tap);
                push_weight(dst, v, half)?;
            }
        }
    }
    let b = push_f32_vec(dst, raw, f.bias, f.cout);
    Ok((aligned, b))
}

fn pack_weights(
    arch: Architecture,
    net: &Network,
    raw: &[u8],
    p: WeightPrecision,
) -> Result<PackedWeights> {
    let mut dst = Vec::new();
    let d = arch.d();

    let stem_w = push_f32_vec(&mut dst, raw, net.stem.weight, d * 27);
    let stem_b = push_f32_vec(&mut dst, raw, net.stem.bias, d);

    let mut blocks = Vec::with_capacity(net.blocks.len());
    for b in &net.blocks {
        let norm_w = push_f32_vec(&mut dst, raw, b.norm_weight, d);
        let norm_b = push_f32_vec(&mut dst, raw, b.norm_bias, d);
        let (fc1_w, fc1_b) = pack_conv_ohwi_with_bias(&mut dst, raw, b.fc1, b.fc1.cout, p)?;
        let (dw_w, dw_b) = pack_dw(&mut dst, raw, b.dw, p)?;
        let (fc2_w, fc2_b) = pack_conv_ohwi_with_bias(&mut dst, raw, b.fc2, b.fc2.cout, p)?;
        blocks.push(BlockOffsets {
            norm_w,
            norm_b,
            fc1_w,
            fc1_b,
            dw_w,
            dw_b,
            fc2_w,
            fc2_b,
        });
    }

    let (tail0_w, tail0_b) = pack_conv_ohwi_with_bias(&mut dst, raw, net.tail0, net.tail0.cout, p)?;
    let (tail1_w, tail1_b) = pack_conv_ohwi_with_bias(&mut dst, raw, net.tail1, net.tail1.cout, p)?;
    let (tail2_w, tail2_b) = pack_conv_ohwi_with_bias(&mut dst, raw, net.tail2, net.tail2.cout, p)?;
    let sc0_w = push_f32_vec(&mut dst, raw, net.sc0.weight, d * 27);
    let sc0_b = push_f32_vec(&mut dst, raw, net.sc0.bias, d);
    let (sc1_w, sc1_b) = pack_conv_ohwi_with_bias(&mut dst, raw, net.sc1, net.sc1.cout, p)?;
    let sc11_w = push_f32_vec(&mut dst, raw, net.sc11.weight, d * 3);
    let sc11_b = push_f32_vec(&mut dst, raw, net.sc11.bias, d);

    let upsampler = if arch.upsampler == UpsamplerKind::Dys as u32 {
        let off_lanes = net.dys_offset.cout.next_multiple_of(4);
        let (off_w, off_b) = pack_conv_ohwi_with_bias(&mut dst, raw, net.dys_offset, off_lanes, p)?;
        let scope_w = pack_conv_ohwi(&mut dst, raw, net.dys_scope, off_lanes, p)?;
        let end_w = push_f32_vec(&mut dst, raw, net.dys_end.weight, 3 * d);
        let end_b = push_f32_vec(&mut dst, raw, net.dys_end.bias, 3);
        UpsamplerOffsets::Dys {
            off_w,
            off_b,
            scope_w,
            off_lanes: off_lanes as i32,
            groups: arch.dysample_groups,
            end_w,
            end_b,
        }
    } else {
        let up_lanes = net.upsample_conv.cout.next_multiple_of(4);
        let (up_w, up_b) = pack_conv_ohwi_with_bias(&mut dst, raw, net.upsample_conv, up_lanes, p)?;
        UpsamplerOffsets::Gps {
            up_w,
            up_b,
            up_lanes: up_lanes as i32,
            ensemble: arch.gps_ensemble() as i32,
        }
    };

    Ok(PackedWeights {
        bytes: dst,
        arch,
        stem_w,
        stem_b,
        blocks,
        tail0_w,
        tail0_b,
        tail1_w,
        tail1_b,
        tail2_w,
        tail2_b,
        sc0_w,
        sc0_b,
        sc1_w,
        sc1_b,
        sc11_w,
        sc11_b,
        upsampler,
    })
}

fn checked_mosr_shape(arch: Architecture, req: Shape) -> Result<()> {
    let d = req.dimensions;
    let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
    if req.rank != 4 || c != 3 || n == 0 || h == 0 || w == 0 || n > 4096 || h > 65536 || w > 65536 {
        return Err(InferError::InvalidArgument(
            "MoSR requires positive RGB NCHW dimensions within Vulkan indexing limits".into(),
        ));
    }
    let max_ch = (2 * arch.hd())
        .max(3 * arch.s() * arch.s() * arch.gps_ensemble())
        .max(arch.d() * arch.s() * arch.s());
    let total = u64::from(n) * u64::from(h) * u64::from(w) * (max_ch as u64);
    if total > (i32::MAX as u64 / 4) {
        return Err(InferError::InvalidArgument(
            "MoSR tensor buffer size exceeds Vulkan indexing limit".into(),
        ));
    }
    Ok(())
}

fn build_graph(g: &mut Graph, p: &PackedWeights, half_storage: bool, input: Tensor) -> Tensor {
    let n = g.batch();
    let h = input.h;
    let w = input.w;
    let dim = p.arch.dim;
    let hidden = p.arch.hidden;
    let plain = hidden - dim;
    let k = p.arch.kernel_size;
    let s = p.arch.scale;
    let norm_groups = ceil_div(n * h * w, 16);
    let split_groups = ceil_div(n * h * w, 16);
    let (dw_tw, dw_th) = if half_storage { (32, 16) } else { (16, 8) };
    let dw_groups = (dim / 8) * n * ceil_div(w, dw_tw) * ceil_div(h, dw_th);

    let (mut x, mut norm_opt) = if let Some(b0) = p.blocks.first() {
        let (norm0, x_init) = g.dispatch_pair(
            None,
            OP_INPUT_STEM_NORM,
            &[input],
            (dim, h, w, false),
            (dim, h, w, false),
            WorkSize::Groups(norm_groups),
            STAGE_IO,
            |push| {
                push.weights = [
                    p.stem_w as i32,
                    p.stem_b as i32,
                    b0.norm_w as i32,
                    b0.norm_b as i32,
                ];
            },
        );
        (x_init, Some(norm0))
    } else {
        let x_init = g.custom(
            OP_INPUT_STEM_NORM,
            &[input],
            dim,
            h,
            w,
            WorkSize::Groups(norm_groups),
            STAGE_IO,
            |push| {
                push.weights = [p.stem_w as i32, p.stem_b as i32, -1, -1];
            },
        );
        (x_init, None)
    };

    for (bi, b) in p.blocks.iter().enumerate() {
        let norm = norm_opt.take().expect("block LayerNorm input initialized");
        let fc = g.conv(norm, 2 * hidden, 3, b.fc1_w, Some(b.fc1_b), STAGE_CONV);
        let (plain_gate, dw_pair) = g.dispatch_pair(
            Some(PIPE_GATE_SPLIT),
            0,
            &[fc],
            (plain, h, w, false),
            (2 * dim, h, w, false),
            WorkSize::Groups(split_groups),
            STAGE_GATE,
            |push| {
                push.weights[0] = plain;
                push.weights[1] = dim;
                push.weights[2] = hidden;
            },
        );
        let dw_out = g.dispatch(
            Some(PIPE_DW_CONV),
            0,
            &[dw_pair],
            dim,
            h,
            w,
            false,
            WorkSize::Groups(dw_groups),
            STAGE_DW,
            |push| {
                push.channels[1] = dim;
                push.kernel_size = k;
                push.weights = [b.dw_w as i32, b.dw_b as i32, 0, 0];
            },
        );
        let gate = g.dispatch(
            Some(PIPE_GATE_SPLIT),
            1,
            &[plain_gate, dw_out],
            hidden,
            h,
            w,
            false,
            WorkSize::Groups(split_groups),
            STAGE_GATE,
            |push| {
                push.weights[0] = plain;
                push.weights[1] = dim;
            },
        );
        let update = g.conv(gate, dim, 3, b.fc2_w, Some(b.fc2_b), STAGE_CONV);
        if let Some(next_b) = p.blocks.get(bi + 1) {
            let (next_norm, next_x) = g.dispatch_pair(
                Some(PIPE_NORM),
                NORM_SHIFTED_RESIDUAL_PAIR,
                &[update, x],
                (dim, h, w, false),
                (dim, h, w, false),
                WorkSize::Groups(norm_groups),
                STAGE_NORM,
                |push| {
                    push.weights[0] = next_b.norm_w as i32;
                    push.weights[1] = next_b.norm_b as i32;
                },
            );
            x = next_x;
            norm_opt = Some(next_norm);
        } else {
            x = g.dispatch(
                Some(PIPE_NORM),
                NORM_SHIFTED_RESIDUAL_ONLY,
                &[update, x],
                dim,
                h,
                w,
                false,
                WorkSize::Groups(norm_groups),
                STAGE_NORM,
                |_| {},
            );
        }
    }

    let t0 = g.conv(x, 2 * dim, 3, p.tail0_w, Some(p.tail0_b), STAGE_CONV);
    let t0 = g.custom(
        OP_MISH,
        &[t0],
        2 * dim,
        h,
        w,
        WorkSize::Elements,
        STAGE_CONV,
        |_| {},
    );
    let t1 = g.conv(t0, dim, 3, p.tail1_w, Some(p.tail1_b), STAGE_CONV);
    let t1 = g.custom(
        OP_MISH,
        &[t1],
        dim,
        h,
        w,
        WorkSize::Elements,
        STAGE_CONV,
        |_| {},
    );
    let t2 = g.conv(t1, dim, 1, p.tail2_w, Some(p.tail2_b), STAGE_CONV);

    let sc0 = g.custom(
        OP_SC0_MISH,
        &[input],
        dim,
        h,
        w,
        WorkSize::Groups(norm_groups),
        STAGE_CONV,
        |push| {
            push.weights[0] = p.sc0_w as i32;
            push.weights[1] = p.sc0_b as i32;
        },
    );
    let sc1 = g.conv(sc0, dim, 3, p.sc1_w, Some(p.sc1_b), STAGE_CONV);
    let merged = g.custom(
        OP_TAIL_MERGE_SC11,
        &[t2, sc1, input],
        dim,
        h,
        w,
        WorkSize::Groups(norm_groups),
        STAGE_CONV,
        |push| {
            push.weights[0] = p.sc11_w as i32;
            push.weights[1] = p.sc11_b as i32;
        },
    );

    let h_out = h * s;
    let w_out = w * s;
    match &p.upsampler {
        UpsamplerOffsets::Gps {
            up_w,
            up_b,
            up_lanes,
            ensemble,
        } => {
            let up = g.conv(merged, *up_lanes, 3, *up_w, Some(*up_b), STAGE_CONV);
            g.dispatch(
                None,
                OP_ENSEMBLE_SHUFFLE,
                &[up],
                3,
                h_out,
                w_out,
                true,
                WorkSize::PlanarRgbElements,
                STAGE_IO,
                |push| {
                    push.weights = [s, *ensemble, *up_lanes, 0];
                },
            )
        }
        UpsamplerOffsets::Dys {
            off_w,
            off_b,
            scope_w,
            off_lanes,
            groups,
            end_w,
            end_b,
        } => {
            let off = g.conv(merged, *off_lanes, 1, *off_w, Some(*off_b), STAGE_CONV);
            let scope = g.conv(merged, *off_lanes, 1, *scope_w, None, STAGE_CONV);
            let group_ch = dim / *groups;
            let vec_path = i32::from(group_ch % 4 == 0);
            let dys_groups = if vec_path != 0 {
                ceil_div(n * h_out * w_out * (dim / 4), 64)
            } else {
                ceil_div(n * h_out * w_out * dim, 64)
            };
            let up = g.custom(
                OP_DYSAMPLE,
                &[merged, off, scope],
                dim,
                h_out,
                w_out,
                WorkSize::Groups(dys_groups),
                STAGE_IO,
                |push| {
                    push.weights = [s, *groups, group_ch, vec_path];
                },
            );
            g.dispatch(
                None,
                OP_DYS_END_RGB,
                &[up],
                3,
                h_out,
                w_out,
                true,
                WorkSize::Groups(ceil_div(n * h_out * w_out, 16)),
                STAGE_IO,
                |push| {
                    push.weights[0] = *end_w as i32;
                    push.weights[1] = *end_b as i32;
                },
            )
        }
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
    let dim = arch.d();
    let hidden = arch.hd();
    let k = arch.k();
    if dim > 128
        || !dim.is_multiple_of(8)
        || hidden <= dim
        || !(hidden - dim).is_multiple_of(4)
        || k > 17
        || k.is_multiple_of(2)
    {
        return Err(InferError::InvalidArgument(
            "MoSR Vulkan NHWC requires dim <= 128 divisible by 8, plain hidden divisible by 4, and odd kernel <= 17".into(),
        ));
    }
    if arch.upsampler == UpsamplerKind::Dys as u32
        && (arch.dysample_groups <= 0 || !dim.is_multiple_of(arch.groups()))
    {
        return Err(InferError::InvalidArgument(
            "Invalid MoSR DySample group configuration".into(),
        ));
    }

    let raw = package.section(3);
    let session = NhwcSession::open(options, |precision, _| {
        let half_storage = precision != WeightPrecision::Fp32;
        let weights = Arc::new(pack_weights(arch, &net, raw, precision)?);
        let graph_weights = Arc::clone(&weights);
        let scale = arch.scale_u32();
        Ok(NhwcModel {
            info: ModelInfo {
                kernel: "mosr",
                scale,
                context: 0,
            },
            constraints: TilingConstraints {
                alignment: 1,
                minimum: 1,
                internal_border: 0,
                fixed_spatial_through: 0,
            },
            ops_shader: shaders::MOSR_OPS,
            ops_shader_half: shaders::MOSR_OPS_HALF,
            extra_pipelines: vec![
                ExtraPipeline {
                    fp32: shaders::MOSR_NORM,
                    mixed: shaders::MOSR_NORM_HALF,
                    fp16: shaders::MOSR_NORM_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: shaders::MOSR_GATE_SPLIT,
                    mixed: shaders::MOSR_GATE_SPLIT_HALF,
                    fp16: shaders::MOSR_GATE_SPLIT_HALF,
                    coopmat: None,
                },
                ExtraPipeline {
                    fp32: shaders::MOSR_DW_CONV,
                    mixed: match k {
                        7 => shaders::MOSR_DW_CONV_K7_HALF,
                        17 => shaders::MOSR_DW_CONV_K17_HALF,
                        _ => shaders::MOSR_DW_CONV_HALF,
                    },
                    fp16: match k {
                        7 => shaders::MOSR_DW_CONV_K7_HALF,
                        17 => shaders::MOSR_DW_CONV_K17_HALF,
                        _ => shaders::MOSR_DW_CONV_HALF,
                    },
                    coopmat: None,
                },
            ],
            needs_fp32_conv_out: false,
            matrix: false,
            min_workgroup_size: 256,
            silu_kind: None,
            silu_stage: STAGE_CONV,
            stage_names: &STAGE_NAMES,
            weights: weights.bytes.clone(),
            check_shape: Box::new(move |shape: Shape| checked_mosr_shape(arch, shape)),
            build_graph: Box::new(move |g, input| {
                build_graph(g, &graph_weights, half_storage, input)
            }),
        })
    })?;
    Ok(Box::new(session))
}
