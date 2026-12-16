//! NHWC Vulkan runtime for GateRV3 (FP16, mixed and FP32), driven by the package schedule.

use std::sync::Arc;

use pemulih_gambar_common::{ModelInfo, ModelPackage, Shape, TilingConstraints};
use pemulih_gambar_vulkan::shaders;

use super::network::{GateShape, ModelFile, OpKind, TensorGeom};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::vulkan::nhwc::{
    ExtraPipeline, Graph, NhwcModel, NhwcSession, Push, Tensor, WeightPrecision, WorkSize,
};
use crate::session::SessionOptions;

const PIPE_NORM: usize = 0;
const PIPE_LOCAL: usize = 1;
const PIPE_MEAN: usize = 2;
const PIPE_INCEPTION: usize = 3;
const PIPE_ATTENTION: usize = 4;

const MEAN_PARTIAL: i32 = 0;
const MEAN_PROJECT: i32 = 1;
const MEAN_CHUNK: i32 = 256;
const HEAD_DIM: i32 = 32;

const STAGE_IO: usize = 0;
const STAGE_NORM: usize = 1;
const STAGE_CONV: usize = 2;
const STAGE_LOCAL: usize = 3;
const STAGE_INCEPTION: usize = 4;
const STAGE_ATTENTION: usize = 5;
const STAGE_OPS: usize = 6;
const STAGE_MEAN: usize = 7;

const STAGE_NAMES: [&str; 8] = [
    "gpu_io_ns",
    "gpu_norm_ns",
    "gpu_conv_ns",
    "gpu_local_ns",
    "gpu_inception_ns",
    "gpu_attention_ns",
    "gpu_ops_ns",
    "gpu_mean_ns",
];

/// The schedule's weights for one session precision.
struct PackedWeights {
    bytes: Vec<u8>,
    /// Schedule offsets are FP16-layout byte offsets; FP32 weights sit at twice them.
    scale: i32,
    /// Per-op convolution bias offsets (FP32 copies for mixed sessions).
    conv_bias: Vec<i32>,
}

impl PackedWeights {
    fn offset(&self, schedule: i32) -> i32 {
        if schedule < 0 {
            -1
        } else {
            schedule * self.scale
        }
    }
}

fn pack_weights(
    model: &ModelFile,
    package: &ModelPackage,
    precision: WeightPrecision,
) -> Result<PackedWeights> {
    if precision == WeightPrecision::Fp32 {
        let packed = PackedWeights {
            bytes: model.weights_fp32(package).into_owned(),
            scale: 2,
            conv_bias: Vec::new(),
        };
        let conv_bias = model
            .ops
            .iter()
            .map(|op| packed.offset(op.weight[1]))
            .collect();
        return Ok(PackedWeights {
            conv_bias,
            ..packed
        });
    }
    let mut bytes = model.weights_fp16(package).into_owned();
    let mut conv_bias = Vec::with_capacity(model.ops.len());
    for op in &model.ops {
        let bias = op.weight[1];
        if op.kind != OpKind::Conv || bias < 0 || precision == WeightPrecision::Fp16 {
            conv_bias.push(bias);
            continue;
        }
        // Mixed convolutions read FP32 biases: append FP32 copies of the FP16 values.
        let channels = model.channels(op.out) as usize;
        let start = bytes.len().div_ceil(16) * 16;
        let source = bias as usize;
        let values: Vec<u8> = bytes[source..source + 2 * channels]
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|h| half::f16::from_le_bytes(*h).to_f32().to_le_bytes())
            .collect();
        bytes.resize(start, 0);
        bytes.extend(values);
        conv_bias.push(
            i32::try_from(start)
                .map_err(|_| InferError::InvalidArgument("GateRV3 weights exceed 2 GiB".into()))?,
        );
    }
    Ok(PackedWeights {
        bytes,
        scale: 1,
        conv_bias,
    })
}

fn ceil_div(value: i32, divisor: i32) -> i32 {
    (value - 1) / divisor + 1
}

fn quartet_groups(n: i32, geom: TensorGeom) -> WorkSize {
    WorkSize::Groups(ceil_div(n * geom.pixels() * geom.c / 4, 64))
}

fn build_graph(
    g: &mut Graph,
    model: &ModelFile,
    p: &PackedWeights,
    input: Tensor,
) -> Result<Tensor> {
    let n = g.batch();
    let padded = model.padded(GateShape {
        n,
        h: input.h,
        w: input.w,
    });
    let geoms = model.tensor_shapes(padded)?;
    let ops = &model.ops;
    let mut tensors: Vec<Option<Tensor>> = vec![None; geoms.len()];
    tensors[0] = Some(input);
    let get = |tensors: &[Option<Tensor>], id: i32| tensors[id as usize].expect("schedule order");
    let mut output = None;

    let mut i = 0;
    while i < ops.len() {
        let op = ops[i];
        let out = geoms[op.out as usize];
        let inputs: Vec<Tensor> = op
            .input
            .iter()
            .filter(|&&id| id >= 0)
            .map(|&id| get(&tensors, id))
            .collect();
        let x = inputs[0];
        let weights = |push: &mut Push| {
            for (slot, &w) in op.weight.iter().enumerate() {
                push.weights[slot] = p.offset(w);
            }
        };
        let result = match op.kind {
            OpKind::Pack => g.dispatch(
                None,
                OpKind::Pack as i32,
                &[input],
                out.c,
                out.h,
                out.w,
                false,
                quartet_groups(n, out),
                STAGE_IO,
                |_| {},
            ),
            OpKind::Conv => {
                if op.y != 0 {
                    return Err(InferError::Unimplemented(
                        "GateRV3 convolution channel offsets",
                    ));
                }
                let bias = p.conv_bias[i];
                g.conv(
                    x,
                    out.c,
                    op.x,
                    p.offset(op.weight[0]) as usize,
                    (bias >= 0).then_some(bias as usize),
                    STAGE_CONV,
                )
            }
            OpKind::Silu => g.silu(x),
            OpKind::LocalSkip | OpKind::GlobalSkip
                if ops
                    .get(i + 1)
                    .is_some_and(|next| next.kind == OpKind::Rms && next.input[0] == op.out) =>
            {
                // Residual and the next RMSNorm in one pass: the norm is the primary output.
                let next = ops[i + 1];
                let (norm, state) = g.dispatch_pair(
                    Some(PIPE_NORM),
                    op.kind as i32,
                    &inputs,
                    (out.c, out.h, out.w, false),
                    (out.c, out.h, out.w, false),
                    norm_groups(n, out),
                    STAGE_NORM,
                    |push| {
                        push.weights = [
                            p.offset(op.weight[0]),
                            p.offset(next.weight[0]),
                            p.offset(next.weight[1]),
                            0,
                        ];
                    },
                );
                tensors[op.out as usize] = Some(state);
                tensors[next.out as usize] = Some(norm);
                i += 2;
                continue;
            }
            OpKind::Rms => g.dispatch(
                Some(PIPE_NORM),
                OpKind::Rms as i32,
                &[x],
                out.c,
                out.h,
                out.w,
                false,
                norm_groups(n, out),
                STAGE_NORM,
                weights,
            ),
            OpKind::Local => g.dispatch(
                Some(PIPE_LOCAL),
                0,
                &[x],
                out.c,
                out.h,
                out.w,
                false,
                quartet_groups(n, out),
                STAGE_LOCAL,
                weights,
            ),
            OpKind::MeanProject => {
                let source = geoms[op.input[0] as usize];
                let chunks = ceil_div(source.pixels(), MEAN_CHUNK);
                let partial = g.dispatch(
                    Some(PIPE_MEAN),
                    MEAN_PARTIAL,
                    &[x],
                    out.c,
                    1,
                    chunks,
                    true,
                    WorkSize::Groups(n * (out.c / 8) * chunks),
                    STAGE_MEAN,
                    |_| {},
                );
                g.dispatch(
                    Some(PIPE_MEAN),
                    MEAN_PROJECT,
                    &[partial],
                    out.c,
                    1,
                    1,
                    false,
                    WorkSize::Groups(n * out.c / 4),
                    STAGE_MEAN,
                    |push| {
                        weights(push);
                        push.input_h = source.h;
                        push.input_w = source.w;
                        push.scratch = chunks;
                    },
                )
            }
            OpKind::Inception => {
                let band = out.c / 12;
                let pixels = n * out.pixels();
                let groups = ceil_div(pixels * (out.c - 3 * band) / 4, 64)
                    + 3 * ceil_div(pixels * band / 4, 64);
                g.dispatch(
                    Some(PIPE_INCEPTION),
                    0,
                    &[x],
                    out.c,
                    out.h,
                    out.w,
                    false,
                    WorkSize::Groups(groups),
                    STAGE_INCEPTION,
                    weights,
                )
            }
            OpKind::Attention => g.dispatch(
                Some(PIPE_ATTENTION),
                0,
                &[x],
                out.c,
                out.h,
                out.w,
                false,
                WorkSize::Groups(n * (out.c / HEAD_DIM) * ceil_div(out.pixels(), 64)),
                STAGE_ATTENTION,
                |_| {},
            ),
            OpKind::Rgb => {
                let rgb = g.dispatch(
                    None,
                    OpKind::Rgb as i32,
                    &[x, input],
                    3,
                    input.h,
                    input.w,
                    true,
                    WorkSize::Groups(ceil_div(n * 3 * input.h * input.w, 64)),
                    STAGE_IO,
                    weights,
                );
                output = Some(rgb);
                rgb
            }
            OpKind::LocalSkip
            | OpKind::GlobalSkip
            | OpKind::Shuffle
            | OpKind::Concat
            | OpKind::Span
            | OpKind::Depthwise
            | OpKind::Gate
            | OpKind::Add
            | OpKind::ShuffleConcat => g.dispatch(
                None,
                op.kind as i32,
                &inputs,
                out.c,
                out.h,
                out.w,
                false,
                quartet_groups(n, out),
                STAGE_OPS,
                weights,
            ),
        };
        tensors[op.out as usize] = Some(result);
        i += 1;
    }
    output.ok_or_else(|| InferError::InvalidArgument("GateRV3 schedule has no RGB output".into()))
}

fn norm_groups(n: i32, geom: TensorGeom) -> WorkSize {
    let quartets = geom.c / 4;
    let mut threads = 64;
    while threads > quartets || quartets % threads != 0 {
        threads >>= 1;
    }
    WorkSize::Groups(ceil_div(n * geom.pixels(), 64 / threads))
}

fn checked_shape(model: &ModelFile, shape: Shape) -> Result<()> {
    if shape.rank != 4 || shape.dimensions[1] != 3 {
        return Err(InferError::InvalidArgument(
            "GateRV3 input requires RGB NCHW".into(),
        ));
    }
    let dims = GateShape::checked_dims(
        shape.dimensions[0],
        shape.dimensions[2],
        shape.dimensions[3],
    )?;
    model.check_shape(model.padded(dims))
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    let model = Arc::new(ModelFile::parse(package)?);
    let alignment = model.padded(GateShape { n: 1, h: 1, w: 1 }).h;
    let pipe = |fp32, half| ExtraPipeline {
        fp32,
        mixed: half,
        fp16: half,
        coopmat: None,
    };
    let session = NhwcSession::open(options, |precision, _| {
        let weights = Arc::new(pack_weights(&model, package, precision)?);
        let (graph_model, graph_weights, shape_model) =
            (Arc::clone(&model), Arc::clone(&weights), Arc::clone(&model));
        Ok(NhwcModel {
            info: ModelInfo {
                kernel: "gaterv3",
                scale: 1,
                context: 0,
            },
            constraints: TilingConstraints {
                alignment,
                minimum: 1,
                internal_border: 0,
                fixed_spatial_through: 0,
            },
            ops_shader: shaders::GATERV3_OPS,
            ops_shader_half: shaders::GATERV3_OPS_HALF,
            extra_pipelines: vec![
                pipe(shaders::GATERV3_NORM, shaders::GATERV3_NORM_HALF),
                pipe(shaders::GATERV3_LOCAL, shaders::GATERV3_LOCAL_HALF),
                pipe(shaders::GATERV3_MEAN, shaders::GATERV3_MEAN_HALF),
                pipe(shaders::GATERV3_INCEPTION, shaders::GATERV3_INCEPTION_HALF),
                pipe(shaders::GATERV3_ATTENTION, shaders::GATERV3_ATTENTION_HALF),
            ],
            needs_fp32_conv_out: false,
            matrix: false,
            min_workgroup_size: 64,
            silu_kind: Some(OpKind::Silu as i32),
            silu_stage: STAGE_CONV,
            stage_names: &STAGE_NAMES,
            weights: weights.bytes.clone(),
            check_shape: Box::new(move |shape| checked_shape(&shape_model, shape)),
            build_graph: Box::new(move |g, input| {
                build_graph(g, &graph_model, &graph_weights, input)
                    .expect("GateRV3 schedule validated at open")
            }),
        })
    })?;
    Ok(Box::new(session))
}
