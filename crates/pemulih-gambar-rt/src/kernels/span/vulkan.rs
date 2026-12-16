//! SPAN on the shared NHWC Vulkan runtime. With cooperative matrices, each 48-channel convolution
//! runs in one kernel with the pointwise work after it.

use std::sync::Arc;

use pemulih_gambar_common::binary::BinaryReader;
use pemulih_gambar_common::schema::SPAN_CONFIG;
use pemulih_gambar_common::{ModelInfo, ModelPackage, TilingConstraints};
use pemulih_gambar_vulkan::shaders;

use super::memory::checked_shape;
use super::network::{CONV_1, CONV_2, CONV_CAT, Network, UPSAMPLER};
use super::{BLOCKS, FEATURES, SCALE};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::vulkan::nhwc::{
    ExtraPipeline, Graph, NhwcModel, NhwcSession, Tensor, WeightPrecision, WorkSize,
};
use crate::kernels::vulkan::pack::{Offsets, Packer, read_f32};
use crate::kernels::vulkan::upscale;
use crate::session::SessionOptions;

const STAGE_IO: usize = 0;
const STAGE_CONV: usize = 1;
const STAGE_GATE: usize = 2;
const STAGE_MIX: usize = 3;
const STAGE_NAMES: [&str; 4] = ["gpu_io_ns", "gpu_conv_ns", "gpu_gate_ns", "gpu_mix_ns"];

const PIPE_SILU: usize = 0;
const PIPE_GATE: usize = 1;
const PIPE_MIX: usize = 2;
const PIPE_TAIL: usize = 3;

/// Shared memory of `span/conv.comp`.
const MATRIX_SHARED: u32 = 18 * 18 * 7 * 16;

struct Weights {
    bytes: Vec<u8>,
    filters: Vec<Offsets>,
}

fn pack_weights(data: &[u8], precision: WeightPrecision, matrix: bool) -> Result<Weights> {
    const C: usize = FEATURES as usize;
    let net = Network::source();
    let mut packer = Packer::new(precision);
    let mut filters = Vec::with_capacity(net.filters.len());
    for (index, filter) in net.filters.into_iter().enumerate() {
        let (cin, cout, taps) = (
            filter.cin as usize,
            filter.cout as usize,
            filter.taps as usize,
        );
        let weight = read_f32(data, filter.weight, filter.elements());
        let bias = read_f32(data, filter.bias, cout);
        filters.push(match index {
            // RGB plus a zero lane.
            CONV_1 => {
                let padded: Vec<f32> = weight
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|&[r, g, b]| [r, g, b, 0.0])
                    .collect();
                packer.conv(&padded, Some(&bias))?
            }
            CONV_2 if matrix => {
                let (weight, bias) = net.merge_conv_cat(data);
                packer.matrix(12, C, C, |o, t, i| weight[(o * 12 + t) * C + i], &bias)?
            }
            CONV_CAT if matrix => Offsets::default(),
            // Padded to 16 outputs.
            UPSAMPLER if matrix => {
                let mut bias = bias;
                bias.resize(16, 0.0);
                let at = |o: usize, t: usize, i: usize| weight.get((o * taps + t) * cin + i);
                let weight = |o, t, i| at(o, t, i).copied().unwrap_or(0.0);
                packer.matrix(taps, cin, 16, weight, &bias)?
            }
            UPSAMPLER | CONV_CAT => packer.conv(&weight, Some(&bias))?,
            _ if matrix => packer.matrix(
                taps,
                cin,
                cout,
                |o, t, i| weight[(o * taps + t) * cin + i],
                &bias,
            )?,
            _ => packer.conv(&weight, Some(&bias))?,
        });
    }
    Ok(Weights {
        bytes: packer.bytes,
        filters,
    })
}

fn build_graph(g: &mut Graph, weights: &Weights, input: Tensor) -> Tensor {
    let matrix = g.cooperative_matrix();
    let groups = g.batch() * upscale::tiles(input.h, 16) * upscale::tiles(input.w, 16);
    let fused = |g: &mut Graph, pipe, inputs: &[Tensor], filter: Offsets, stage| {
        g.dispatch(
            Some(pipe),
            0,
            inputs,
            FEATURES,
            input.h,
            input.w,
            false,
            WorkSize::Groups(groups),
            stage,
            |p| p.weights = upscale::filter(filter),
        )
    };
    let conv = |g: &mut Graph, x: Tensor, index: usize, cout, k| {
        let f = weights.filters[index];
        g.conv(x, cout, k, f.weight, f.bias, STAGE_CONV)
    };
    let conv_silu = |g: &mut Graph, x: Tensor, index: usize| {
        if matrix {
            return fused(g, PIPE_SILU, &[x], weights.filters[index], STAGE_CONV);
        }
        let y = conv(g, x, index, FEATURES, 3);
        g.silu(y)
    };

    let x = upscale::pack(g, input, 4, 1, None, STAGE_IO);
    let first = conv(g, x, CONV_1, FEATURES, 3);
    let (mut state, mut saved, mut hidden) = (first, first, first);
    for block in 0..BLOCKS {
        let at = CONV_1 + 1 + 3 * block;
        hidden = conv_silu(g, state, at);
        let y = conv_silu(g, hidden, at + 1);
        state = if matrix {
            fused(
                g,
                PIPE_GATE,
                &[y, state],
                weights.filters[at + 2],
                STAGE_GATE,
            )
        } else {
            let y = conv(g, y, at + 2, FEATURES, 3);
            upscale::pointwise(g, upscale::SPAN_GATE, &[y, state], FEATURES, STAGE_GATE)
        };
        if block == 0 {
            saved = state;
        }
    }
    // `hidden` is the activated first convolution of the last block.
    let mixed = if matrix {
        let inputs = [state, first, saved, hidden];
        fused(g, PIPE_MIX, &inputs, weights.filters[CONV_2], STAGE_MIX)
    } else {
        let y = conv(g, state, CONV_2, FEATURES, 3);
        let inputs = [first, y, saved, hidden];
        let joined = upscale::pointwise(g, upscale::CONCAT, &inputs, 4 * FEATURES, STAGE_MIX);
        conv(g, joined, CONV_CAT, FEATURES, 1)
    };
    let out = (input.h * SCALE, input.w * SCALE);
    if matrix {
        let filter = weights.filters[UPSAMPLER];
        return upscale::conv_tail(g, PIPE_TAIL, mixed, filter, SCALE, out, STAGE_IO);
    }
    let y = conv(g, mixed, UPSAMPLER, 3 * SCALE * SCALE, 3);
    upscale::unpack(g, y, SCALE, out, None, STAGE_IO)
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    let mut arch = BinaryReader::new(package.section(1));
    let mut supported = package.schema == 1;
    for expected in SPAN_CONFIG {
        supported &= arch.read_u32()? == expected;
    }
    let data = package.section(3);
    if !supported
        || !arch.is_empty()
        || !package.section(2).is_empty()
        || package.section(4).len() != 32
        || data.len() != Network::source().bytes
    {
        return Err(InferError::InvalidArgument(
            "Unsupported SPAN architecture or invalid weights".into(),
        ));
    }
    let matrix_pipe = |acc32, acc16| ExtraPipeline {
        fp32: acc32,
        mixed: acc32,
        fp16: acc32,
        coopmat: Some(acc16),
    };
    let session = NhwcSession::open(options, |precision, matrix_shared| {
        let matrix = matrix_shared >= MATRIX_SHARED;
        let mut weights = pack_weights(data, precision, matrix)?;
        let bytes = std::mem::take(&mut weights.bytes);
        let weights = Arc::new(weights);
        Ok(NhwcModel {
            info: ModelInfo {
                kernel: "span",
                scale: SCALE as u32,
                context: 0,
            },
            constraints: TilingConstraints {
                alignment: 1,
                minimum: 1,
                internal_border: 0,
                fixed_spatial_through: 0,
            },
            ops_shader: shaders::COMMON_UPSCALE_OPS,
            ops_shader_half: shaders::COMMON_UPSCALE_OPS_HALF,
            extra_pipelines: vec![
                matrix_pipe(shaders::SPAN_SILU, shaders::SPAN_SILU_FULL_HALF),
                matrix_pipe(shaders::SPAN_GATE, shaders::SPAN_GATE_FULL_HALF),
                matrix_pipe(shaders::SPAN_MIX, shaders::SPAN_MIX_FULL_HALF),
                matrix_pipe(shaders::SPAN_TAIL, shaders::SPAN_TAIL),
            ],
            needs_fp32_conv_out: false,
            matrix,
            min_workgroup_size: 128,
            silu_kind: Some(upscale::SILU),
            silu_stage: STAGE_CONV,
            stage_names: &STAGE_NAMES,
            weights: bytes,
            check_shape: Box::new(|shape| checked_shape(shape).map(|_| ())),
            build_graph: Box::new(move |g, input| build_graph(g, &weights, input)),
        })
    })?;
    Ok(Box::new(session))
}
