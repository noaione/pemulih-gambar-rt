use half::f16;
use pemulih_gambar_common::binary::BinaryReader;

use super::memory::checked_shape;
use super::network::{Filter, Network};
use super::{CONFIGURATION, CONTEXT_PIXELS, FEATURES, SCALE};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::vulkan::nhwc::{Graph, NhwcModel, NhwcSession, WeightPrecision, WorkSize};
use crate::session::SessionOptions;

const OP_PACK_REFLECT: i32 = 1;
const OP_SILU: i32 = 2;
const OP_TANH_GATE: i32 = 3;
const OP_JOIN: i32 = 4;
const OP_SHUFFLE_CROP: i32 = 5;

const STAGE_PACK: usize = 0;
const STAGE_CONV1: usize = 1;
const STAGE_CONV3: usize = 2;
const STAGE_SILU: usize = 3;
const STAGE_TANH_GATE: usize = 4;
const STAGE_JOIN: usize = 5;
const STAGE_SHUFFLE: usize = 6;

const STAGE_NAMES: [&str; 7] = [
    "gpu_pack_ns",
    "gpu_conv1_ns",
    "gpu_conv3_ns",
    "gpu_silu_ns",
    "gpu_tanh_gate_ns",
    "gpu_join_ns",
    "gpu_shuffle_ns",
];

fn validate_package(package: &pemulih_gambar_common::ModelPackage) -> Result<Network> {
    if package.schema != 1 && package.schema != 2 {
        return Err(InferError::InvalidArgument(
            "Unsupported SMoSR model payload version".into(),
        ));
    }
    let mut arch = BinaryReader::new(package.section(1));
    for expected in CONFIGURATION {
        if arch.read_u32()? != expected {
            return Err(InferError::InvalidArgument(
                "Unsupported SMoSR architecture".into(),
            ));
        }
    }
    let source = Network::new(if package.schema == 1 { 2 } else { 4 });
    if !arch.is_empty()
        || !package.section(2).is_empty()
        || package.section(4).len() != 32
        || package.section(3).len() != source.bytes
    {
        return Err(InferError::InvalidArgument(
            "Invalid SMoSR metadata or weights".into(),
        ));
    }
    Ok(source)
}

fn pack_weights(
    data: &[u8],
    schema: u32,
    source: &Network,
    dst: &Network,
    precision: WeightPrecision,
) -> Result<Vec<u8>> {
    let mut out = vec![0u8; dst.bytes];
    let dst_half_weights = precision != WeightPrecision::Fp32;
    let dst_half_bias = precision == WeightPrecision::Fp16;

    let mut copy_filter = |from: Filter, to: Filter| -> Result<()> {
        let count = to.elements();
        match (schema == 1, dst_half_weights) {
            (true, true) => {
                let bytes = count * 2;
                out[to.weight..to.weight + bytes]
                    .copy_from_slice(&data[from.weight..from.weight + bytes]);
            }
            (false, false) => {
                let bytes = count * 4;
                out[to.weight..to.weight + bytes]
                    .copy_from_slice(&data[from.weight..from.weight + bytes]);
            }
            (false, true) => {
                for i in 0..count {
                    let s = from.weight + i * 4;
                    let v = f32::from_le_bytes(data[s..s + 4].try_into().unwrap());
                    let h = f16::from_f32(v);
                    if v.is_finite() && h.is_infinite() {
                        return Err(InferError::InvalidArgument(
                            "SMoSR weights exceed the finite FP16 range".into(),
                        ));
                    }
                    let d = to.weight + i * 2;
                    out[d..d + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            (true, false) => {
                for i in 0..count {
                    let s = from.weight + i * 2;
                    let v = f16::from_le_bytes([data[s], data[s + 1]]).to_f32();
                    let d = to.weight + i * 4;
                    out[d..d + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        let bias_count = to.cout as usize;
        if dst_half_bias {
            for i in 0..bias_count {
                let s = from.bias + i * 4;
                let v = f32::from_le_bytes(data[s..s + 4].try_into().unwrap());
                let h = f16::from_f32(v);
                if v.is_finite() && h.is_infinite() {
                    return Err(InferError::InvalidArgument(
                        "SMoSR biases exceed the finite FP16 range".into(),
                    ));
                }
                let d = to.bias + i * 2;
                out[d..d + 2].copy_from_slice(&h.to_le_bytes());
            }
        } else {
            let bytes = bias_count * 4;
            out[to.bias..to.bias + bytes].copy_from_slice(&data[from.bias..from.bias + bytes]);
        }
        Ok(())
    };

    copy_filter(source.rgb, dst.rgb)?;
    copy_filter(source.first_skip, dst.first_skip)?;
    for (s_block, d_block) in source.blocks.iter().zip(dst.blocks.iter()) {
        for (&sf, &df) in s_block.iter().zip(d_block.iter()) {
            copy_filter(sf, df)?;
        }
    }
    copy_filter(source.end, dst.end)?;
    copy_filter(source.tail, dst.tail)?;
    Ok(out)
}

pub(in crate::kernels) fn open(
    package: &pemulih_gambar_common::ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    let source = validate_package(package)?;
    let data = package.section(3);
    let schema = package.schema;
    let session = NhwcSession::open(options, |weight_precision, _| {
        let net = Network::new(if weight_precision == WeightPrecision::Fp32 {
            4
        } else {
            2
        });
        let weights = pack_weights(data, schema, &source, &net, weight_precision)?;
        Ok(NhwcModel {
            info: pemulih_gambar_common::ModelInfo {
                kernel: "smosr",
                scale: SCALE as u32,
                context: 0,
            },
            constraints: pemulih_gambar_common::TilingConstraints {
                alignment: 1,
                minimum: 3,
                internal_border: 4,
                fixed_spatial_through: 0,
            },
            ops_shader: pemulih_gambar_vulkan::shaders::SMOSR_OPS,
            ops_shader_half: pemulih_gambar_vulkan::shaders::SMOSR_OPS_HALF,
            extra_pipelines: Vec::new(),
            needs_fp32_conv_out: false,
            matrix: false,
            min_workgroup_size: 128,
            silu_kind: Some(OP_SILU),
            silu_stage: STAGE_SILU,
            stage_names: &STAGE_NAMES,
            weights,
            check_shape: Box::new(|shape| checked_shape(shape).map(|_| ())),
            build_graph: Box::new(move |g: &mut Graph, input| {
                let pad = g.custom(
                    OP_PACK_REFLECT,
                    &[input],
                    8,
                    input.h + 2 * CONTEXT_PIXELS,
                    input.w + 2 * CONTEXT_PIXELS,
                    WorkSize::Pixels,
                    STAGE_PACK,
                    |p| p.kernel_size = CONTEXT_PIXELS,
                );
                let conv = |g: &mut Graph, x, f: Filter| {
                    let stage = if f.k == 1 { STAGE_CONV1 } else { STAGE_CONV3 };
                    g.conv(x, f.cout, f.k, f.weight, Some(f.bias), stage)
                };
                let rgb = conv(g, pad, net.rgb);
                let mut state = pad;
                let mut skip = conv(g, pad, net.first_skip);
                let mut middle = skip;
                for (i, block) in net.blocks.iter().enumerate() {
                    let mut x = state;
                    for &f in &block[..2] {
                        x = conv(g, x, f);
                        x = g.silu(x);
                    }
                    x = conv(g, x, block[2]);
                    if i == 2 {
                        middle = state;
                    }
                    let mut inputs = vec![x, skip];
                    if i == 4 {
                        inputs.push(middle);
                    }
                    state = g.custom(
                        OP_TANH_GATE,
                        &inputs,
                        FEATURES,
                        x.h,
                        x.w,
                        WorkSize::Elements,
                        STAGE_TANH_GATE,
                        |_| {},
                    );
                    skip = state;
                }
                let body = conv(g, state, net.end);
                let joined = g.custom(
                    OP_JOIN,
                    &[rgb, body],
                    64,
                    pad.h,
                    pad.w,
                    WorkSize::Elements,
                    STAGE_JOIN,
                    |_| {},
                );
                let tail = conv(g, joined, net.tail);
                g.custom(
                    OP_SHUFFLE_CROP,
                    &[tail],
                    3,
                    input.h * SCALE,
                    input.w * SCALE,
                    WorkSize::PlanarRgbElements,
                    STAGE_SHUFFLE,
                    |p| p.kernel_size = CONTEXT_PIXELS,
                )
            }),
        })
    })?;
    Ok(Box::new(session))
}
