//! `exporter/_gaterv3.py`: build the GateRV3 operation schedule and packed weights.

use candle_core::{DType, Tensor};
use pemulih_gambar_common::{GateRV3Op as Op, ModelFamily};

use crate::archs::gaterv3::{
    Block, GateRV3, GatedCNNBlock, Layer, MetaGated, RMSNorm, Spab, TokenMix,
};
use crate::checkpoint::State;
use crate::pack::Weights;
use crate::torch::Conv2d;
use crate::{Model, Result, unsupported};

/// A tensor's `(height, width, channels)`.
type Shape = [usize; 3];

/// `_loader._ATTENTION_FLAG.fullmatch(name)`: `latent\.\d+\.token_mix\.flash`.
pub fn is_attention_flag(name: &str) -> bool {
    name.strip_prefix("latent.")
        .and_then(|rest| rest.strip_suffix(".token_mix.flash"))
        .is_some_and(|index| !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()))
}

struct Schedule {
    weights: Weights,
    /// The packed section: every weight in FP32 at twice its FP16-layout byte offset.
    wide: Vec<u8>,
    shapes: Vec<Shape>,
    ops: Vec<[i32; 11]>,
}

fn offset(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| unsupported("GateRV3 weights exceed 2 GiB"))
}

impl Schedule {
    fn weight(&mut self, value: Option<&Tensor>, dtype: DType) -> Result<i32> {
        let Some(value) = value else { return Ok(-1) };
        // Round float64 values to float32 first, then to the packed dtype.
        let start = self.weights.put(value, dtype)?;
        let values = value
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let wide = 2 * start;
        // FP16 entries double in size and FP32 ones fit, so mirrored entries never overlap.
        debug_assert!(self.wide.len() <= wide);
        self.wide.resize(wide, 0);
        self.wide
            .extend(values.iter().flat_map(|v| v.to_le_bytes()));
        offset(start)
    }

    fn half(&mut self, value: &Tensor) -> Result<i32> {
        self.weight(Some(value), DType::F16)
    }

    fn op(
        &mut self,
        kind: Op,
        shape: Shape,
        inputs: &[usize],
        weights: &[i32],
        args: [i32; 2],
    ) -> Result<usize> {
        if inputs.len() > 4 || weights.len() > 3 {
            return Err(unsupported("A GateRV3 operation has too many operands"));
        }
        let output = self.shapes.len();
        self.shapes.push(shape);
        let mut op = [-1; 11];
        op[0] = kind as i32;
        op[1] = offset(output)?;
        for (slot, &input) in op[2..6].iter_mut().zip(inputs) {
            *slot = offset(input)?;
        }
        op[6..6 + weights.len()].copy_from_slice(weights);
        op[9..].copy_from_slice(&args);
        self.ops.push(op);
        Ok(output)
    }

    fn conv(&mut self, a: usize, layer: &Conv2d, rgb_in: bool, rgb_out: bool) -> Result<usize> {
        let [h, w, c] = self.shapes[a];
        let k = layer.kernel_size[0];
        let cfg = layer.config();
        if cfg.groups != 1
            || layer.in_channels != if rgb_in { 3 } else { c }
            || layer.kernel_size != [k, k]
            || layer.padding != [k / 2, k / 2]
            || cfg.stride != 1
            || cfg.dilation != 1
        {
            return Err(unsupported(format!(
                "Unsupported GateRV3 convolution: Conv2d({}, {}, kernel_size={:?}, padding={:?}, groups={})",
                layer.in_channels, layer.out_channels, layer.kernel_size, layer.padding, cfg.groups
            )));
        }
        let (mut weight, mut bias) = (layer.weight().clone(), layer.bias().cloned());
        if rgb_in {
            weight = weight.pad_with_zeros(1, 0, 5)?;
        }
        if rgb_out {
            weight = weight.pad_with_zeros(0, 0, 5)?;
            bias = bias.map(|b| b.pad_with_zeros(0, 0, 5)).transpose()?;
        }
        let channels = weight.dim(0)?;
        let packed = self.half(&weight.permute((0, 2, 3, 1))?)?;
        let bias = self.weight(bias.as_ref(), DType::F16)?;
        self.op(
            Op::Conv,
            [h, w, channels],
            &[a],
            &[packed, bias],
            [offset(k)?, 0],
        )
    }

    fn norm(&mut self, a: usize, layer: &RMSNorm) -> Result<usize> {
        // The packed kernel hard-codes this epsilon; reject any other value.
        if layer.eps != 1e-6 {
            return Err(unsupported(format!(
                "Unsupported GateRV3 RMSNorm epsilon: {}",
                layer.eps
            )));
        }
        let previous = self.ops[a - 1];
        // The fused launch reads the residual inputs while producing both
        // logical outputs. Keep them live so the norm output cannot alias them.
        let mut inputs = vec![a];
        if previous[0] == Op::LocalSkip as i32 || previous[0] == Op::GlobalSkip as i32 {
            inputs.extend(
                previous[2..6]
                    .iter()
                    .filter_map(|&input| usize::try_from(input).ok()),
            );
        }
        let shape = self.shapes[a];
        let scale = self.half(&layer.scale)?;
        let offset = self.half(&layer.offset)?;
        self.op(Op::Rms, shape, &inputs, &[scale, offset], [0, 0])
    }

    fn local(&mut self, a: usize, block: &MetaGated) -> Result<usize> {
        let [h, w, c] = self.shapes[a];
        let [
            Layer::RMSNorm(norm),
            Layer::Conv2d(project),
            Layer::Conv2d(spatial),
            _,
        ] = &block.local
        else {
            return Err(unsupported("Unsupported GateRV3 local block"));
        };
        let normalized = self.norm(a, norm)?;
        let projected = self.conv(normalized, project, false, false)?;
        if spatial.config().groups != c || spatial.weight().dims() != [2 * c, 2, 3, 3] {
            return Err(unsupported(format!(
                "Unsupported GateRV3 local convolution: groups={}",
                spatial.config().groups
            )));
        }
        let packed = self.half(&spatial.weight().permute((2, 3, 1, 0))?)?;
        let bias = self.weight(spatial.bias(), DType::F16)?;
        let gated = self.op(Op::Local, [h, w, c], &[projected], &[packed, bias], [0, 0])?;
        let [_, Layer::Conv2d(layer)] = &block.sca else {
            return Err(unsupported("Unsupported GateRV3 channel attention"));
        };
        let weight = self.half(layer.weight())?;
        let bias = self.weight(layer.bias(), DType::F16)?;
        let scale = self.op(
            Op::MeanProject,
            [1, 1, c],
            &[gated],
            &[weight, bias],
            [0, 0],
        )?;
        let gamma = self.half(&block.gamma0)?;
        self.op(
            Op::LocalSkip,
            [h, w, c],
            &[gated, scale, a],
            &[gamma],
            [0, 0],
        )
    }

    fn global_block(
        &mut self,
        a: usize,
        block: &GatedCNNBlock,
        residual: Option<&Tensor>,
    ) -> Result<usize> {
        let [h, w, c] = self.shapes[a];
        let normalized = self.norm(a, &block.norm)?;
        if block.split_indices != [(3 * c / 2) as i64, (c / 2) as i64, c as i64] {
            return Err(unsupported(format!(
                "Unsupported GateRV3 global split widths: {:?}",
                block.split_indices
            )));
        }
        let gated = match &block.token_mix {
            TokenMix::Attention(mixed) => {
                if (h, w, c, mixed.num_heads) != (8, 8, 512, 16) {
                    return Err(unsupported(
                        "GateRV3 spatial attention requires 16 heads and a 512-channel latent stage",
                    ));
                }
                let (Some(fc1_bias), None) = (block.fc1.bias(), mixed.qkv.bias()) else {
                    return Err(unsupported(
                        "GateRV3 spatial attention requires a biased input projection and bias-free QKV",
                    ));
                };
                // The final C channels of fc1 feed only the linear QKV projection.
                // Compose those weights and biases before packing the result.
                let (weight, bias) =
                    compose_qkv(block.fc1.weight(), fc1_bias, mixed.qkv.weight(), c)?;
                let (weight, bias) = (self.half(&weight)?, self.half(&bias)?);
                let projected = self.op(
                    Op::Conv,
                    [h, w, 5 * c],
                    &[normalized],
                    &[weight, bias],
                    [1, 0],
                )?;
                let spatial = &mixed.qkv_dwconv;
                if spatial.config().groups != 3 * c || spatial.weight().dims() != [3 * c, 1, 3, 3] {
                    return Err(unsupported(format!(
                        "Unsupported GateRV3 QKV depthwise convolution: groups={}",
                        spatial.config().groups
                    )));
                }
                let packed = self.half(&spatial.weight().permute((2, 3, 1, 0))?)?;
                let bias = self.weight(spatial.bias(), DType::F16)?;
                let qkv = self.op(
                    Op::Depthwise,
                    [h, w, 3 * c],
                    &[projected],
                    &[packed, bias],
                    [0, 0],
                )?;
                let temperature = self.weight(Some(&mixed.temperature), DType::F32)?;
                let attended = self.op(Op::Attention, [h, w, c], &[qkv], &[temperature], [0, 0])?;
                let attended = self.conv(attended, &mixed.project_out, false, false)?;
                self.op(
                    Op::Gate,
                    [h, w, 3 * c / 2],
                    &[projected, attended],
                    &[],
                    [0, 0],
                )?
            }
            TokenMix::Inception(mixed) => {
                let projected = self.conv(normalized, &block.fc1, false, false)?;
                if mixed.split_indexes != [5 * c / 8, c / 8, c / 8, c / 8] {
                    return Err(unsupported(format!(
                        "Unsupported GateRV3 Inception split widths: {:?}",
                        mixed.split_indexes
                    )));
                }
                let layers = [&mixed.dwconv_hw, &mixed.dwconv_w, &mixed.dwconv_h];
                let weights = layers
                    .iter()
                    .map(|layer| Ok(layer.weight().flatten_from(1)?.t()?.flatten_all()?))
                    .collect::<Result<Vec<Tensor>>>()?;
                let biases = layers
                    .iter()
                    .map(|layer| {
                        layer
                            .bias()
                            .cloned()
                            .ok_or_else(|| unsupported("Inception convolution has no bias"))
                    })
                    .collect::<Result<Vec<Tensor>>>()?;
                let weight = self.half(&Tensor::cat(&weights, 0)?)?;
                let bias = self.half(&Tensor::cat(&biases, 0)?)?;
                self.op(
                    Op::Inception,
                    [h, w, 3 * c / 2],
                    &[projected],
                    &[weight, bias],
                    [0, 0],
                )?
            }
        };
        let out = self.conv(gated, &block.fc2, false, false)?;
        match residual {
            None => self.op(Op::GlobalSkip, [h, w, c], &[out], &[], [0, 0]),
            Some(gamma) => {
                let gamma = self.half(gamma)?;
                self.op(Op::GlobalSkip, [h, w, c], &[out, a], &[gamma], [0, 0])
            }
        }
    }

    fn meta(&mut self, mut a: usize, blocks: &[MetaGated]) -> Result<usize> {
        for block in blocks {
            let local = self.local(a, block)?;
            a = self.global_block(local, &block.glob, Some(&block.gamma1))?;
        }
        Ok(a)
    }

    fn span(&mut self, a: usize, block: &Spab) -> Result<(usize, usize)> {
        let first = self.conv(a, &block.c1_r.eval_conv, false, false)?;
        let [h, w, c] = self.shapes[first];
        let first = self.op(Op::Silu, self.shapes[first], &[first], &[], [0, 0])?;
        let current = self.conv(first, &block.c2_r.eval_conv, false, false)?;
        let current = self.op(Op::Silu, self.shapes[current], &[current], &[], [0, 0])?;
        let current = self.conv(current, &block.c3_r.eval_conv, false, false)?;
        Ok((
            self.op(Op::Span, [h, w, c], &[current, a], &[], [0, 0])?,
            first,
        ))
    }

    fn concat(&mut self, inputs: &[usize]) -> Result<usize> {
        let [h, w, _] = self.shapes[inputs[0]];
        let channels = inputs.iter().map(|&i| self.shapes[i][2]).sum();
        self.op(Op::Concat, [h, w, channels], inputs, &[], [0, 0])
    }

    fn build(&mut self, model: &GateRV3) -> Result<()> {
        let image = self.op(Op::Pack, [128, 128, 8], &[0], &[], [0, 0])?;
        let features = self.conv(image, &model.in_to_dim, true, false)?;
        let (mut span, _) = self.span(features, &model.span_block0)?;
        let shortcut = span;
        for block in &model.span_n_b {
            (span, _) = self.span(span, block)?;
        }
        let (span, first) = self.span(span, &model.span_end)?;
        let span = self.conv(span, &model.sisr_end_conv.eval_conv, false, false)?;
        let cat = self.concat(&[features, span, shortcut, first])?;
        let span = self.conv(cat, &model.sisr_cat_conv, false, false)?;

        let mut current = features;
        let mut shortcuts = Vec::new();
        for block in &model.gater_encode {
            let Block::Down { gated, scale } = block else {
                return Err(unsupported("Unsupported GateRV3 encoder block"));
            };
            current = self.meta(current, gated)?;
            shortcuts.push(current);
            let [Layer::Conv2d(down), _] = scale else {
                return Err(unsupported("Unsupported GateRV3 downsampling"));
            };
            current = self.conv(current, down, false, false)?;
            let [h, w, c] = self.shapes[current];
            current = self.op(Op::Shuffle, [h / 2, w / 2, 4 * c], &[current], &[], [0, 0])?;
        }
        for block in &model.latent {
            current = self.global_block(current, block, None)?;
        }
        if model.decode.len() != shortcuts.len() {
            return Err(unsupported(
                "Incompatible GateRV3 encoder and decoder depths",
            ));
        }
        for (block, shortcut) in model.decode.iter().zip(shortcuts.into_iter().rev()) {
            let Block::Up { scale, gated, shor } = block else {
                return Err(unsupported("Unsupported GateRV3 decoder block"));
            };
            let [Layer::Conv2d(up), _] = scale else {
                return Err(unsupported("Unsupported GateRV3 upsampling"));
            };
            current = self.conv(current, up, false, false)?;
            let [h, w, c] = self.shapes[current];
            if self.shapes[shortcut] != [h * 2, w * 2, c / 4] {
                return Err(unsupported(
                    "Incompatible GateRV3 encoder and decoder feature shapes",
                ));
            }
            let merged = self.op(
                Op::ShuffleConcat,
                [h * 2, w * 2, c / 2],
                &[current, shortcut],
                &[],
                [0, 0],
            )?;
            current = self.conv(merged, shor, false, false)?;
            current = self.meta(current, gated)?;
        }
        current = self.op(Op::Add, self.shapes[span], &[current, span], &[], [0, 0])?;
        current = self.conv(current, &model.dim_to_in, false, true)?;
        let (gamma32, gamma16) = (
            self.weight(Some(&model.gamma), DType::F32)?,
            self.half(&model.gamma)?,
        );
        self.op(
            Op::Rgb,
            [128, 128, 3],
            &[current, 0],
            &[gamma32, gamma16],
            [0, 0],
        )?;
        Ok(())
    }
}

/// Compose the last C channels of `fc1` with the linear QKV projection, in
/// float64, as `global_block` does: `fc1` rows `[..2C]` stay, and
/// `qkv @ fc1[2C..]` replaces the rest, for both weights and biases.
fn compose_qkv(
    fc1_weight: &Tensor,
    fc1_bias: &Tensor,
    qkv_weight: &Tensor,
    c: usize,
) -> Result<(Tensor, Tensor)> {
    let first = fc1_weight.to_dtype(DType::F64)?.flatten_from(1)?;
    let bias = fc1_bias.to_dtype(DType::F64)?;
    let last = qkv_weight.to_dtype(DType::F64)?.flatten_from(1)?;
    let tail = first
        .dim(0)?
        .checked_sub(2 * c)
        .ok_or_else(|| unsupported("GateRV3 input projection is too narrow"))?;
    let weight = Tensor::cat(
        &[
            first.narrow(0, 0, 2 * c)?,
            last.matmul(&first.narrow(0, 2 * c, tail)?)?,
        ],
        0,
    )?;
    let composed = last.matmul(&bias.narrow(0, 2 * c, tail)?.unsqueeze(1)?)?;
    let bias = Tensor::cat(&[bias.narrow(0, 0, 2 * c)?, composed.squeeze(1)?], 0)?;
    Ok((weight, bias))
}

/// `build_schedule`, `Schedule.build` and `Schedule.write_model`.
pub fn export(model: &mut GateRV3, flags: &State) -> Result<Model> {
    let enc: Vec<usize> = model.gater_encode.iter().map(|b| b.gated().len()).collect();
    let dec: Vec<usize> = model.decode.iter().map(|b| b.gated().len()).collect();
    let attention: Vec<bool> = model
        .latent
        .iter()
        .map(|block| matches!(block.token_mix, TokenMix::Attention(_)))
        .collect();
    if model.scale != 1
        || model.in_to_dim.in_channels != 3
        || model.in_to_dim.out_channels != 32
        || model.span_n_b.len() != 4
    {
        return Err(unsupported(
            "GateRV3 export requires scale 1, RGB input, base width 32, and four SPAN blocks",
        ));
    }
    let supported = (enc == [2, 2, 4, 8] && dec == [2, 2, 2, 2] && attention == [true; 12])
        || (enc == [2, 2, 4] && dec == [2, 2, 2] && attention == [false; 8]);
    if !supported {
        return Err(unsupported(format!(
            "Unsupported GateRV3 topology: encoder={enc:?}, decoder={dec:?}, latent attention={attention:?}"
        )));
    }
    if attention.iter().any(|&a| a) {
        for (name, flag) in flags {
            if flag.elem_count() != 1
                || flag.flatten_all()?.to_dtype(DType::F64)?.to_vec1::<f64>()?[0] != 1.0
            {
                return Err(unsupported(format!(
                    "GateRV3 export requires spatial attention. Incompatible checkpoint flag {name:?}"
                )));
            }
        }
    }

    // Fused Conv3XC and composed QKV weights are computed in float64, which
    // keeps the packed values independent of the CPU and BLAS summation order.
    model.eval()?;
    let mut schedule = Schedule {
        weights: Weights::default(),
        wide: Vec::new(),
        shapes: vec![[128, 128, 3]],
        ops: Vec::new(),
    };
    schedule.build(model)?;

    let alignment =
        u32::try_from(model.pad).map_err(|_| unsupported("Invalid GateRV3 alignment"))?;
    let counts = [schedule.shapes.len(), schedule.ops.len()].map(|n| n as u32);
    let architecture = [3, 1, alignment, alignment, 32, 3, counts[0], counts[1]]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut table = Vec::new();
    for &[h, _, c] in &schedule.shapes {
        // Pyramid level of a tensor height: 128 >> level, or -1 for 1x1 tensors.
        let level = match h {
            1 => -1i32,
            _ => (0..5)
                .find(|&level| 128 >> level == h)
                .ok_or_else(|| unsupported(format!("Invalid GateRV3 tensor height {h}")))?,
        };
        table.extend(level.to_le_bytes());
        table.extend(offset(c)?.to_le_bytes());
    }
    for op in &schedule.ops {
        table.extend(op.iter().flat_map(|v| v.to_le_bytes()));
    }
    Ok(Model {
        family: ModelFamily::GateRV3.id(),
        schema: ModelFamily::GateRV3.expected_schema(),
        sections: vec![
            (1, architecture),
            (2, table),
            (3, {
                let mut wide = schedule.wide;
                wide.resize(2 * schedule.weights.bytes.len(), 0);
                wide
            }),
        ],
    })
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    #[test]
    fn composed_projection_matches_the_two_convolutions() {
        // `fc1` has 3C output channels: 2C stay, the last C feed the QKV projection.
        let c = 4;
        let cpu = &Device::Cpu;
        let fc1_weight = Tensor::randn(0f32, 1f32, (3 * c, c, 1, 1), cpu).expect("fc1");
        let fc1_bias = Tensor::randn(0f32, 1f32, 3 * c, cpu).expect("fc1 bias");
        let qkv = Tensor::randn(0f32, 1f32, (3 * c, c, 1, 1), cpu).expect("qkv");
        let (weight, bias) = compose_qkv(&fc1_weight, &fc1_bias, &qkv, c).expect("compose");
        assert_eq!(weight.dims(), [5 * c, c]);

        // y = W x + b, applied to a single pixel with C input channels.
        let x = Tensor::randn(0f64, 1f64, (c, 1), cpu).expect("x");
        let to_f64 = |t: &Tensor| t.to_dtype(DType::F64).expect("f64");
        let y = to_f64(&fc1_weight)
            .flatten_from(1)
            .and_then(|w| w.matmul(&x))
            .and_then(|y| y + to_f64(&fc1_bias).unsqueeze(1).expect("bias"))
            .expect("fc1");
        let head = y.narrow(0, 0, 2 * c).expect("head");
        let tail = y.narrow(0, 2 * c, c).expect("tail");
        let projected = to_f64(&qkv)
            .flatten_from(1)
            .and_then(|w| w.matmul(&tail))
            .expect("qkv");
        let expected = Tensor::cat(&[head, projected], 0).expect("cat");
        let fused = (weight.matmul(&x).expect("fused") + bias.unsqueeze(1).expect("bias"))
            .expect("fused plus bias");
        let difference = (fused - expected)
            .and_then(|t| t.abs())
            .and_then(|t| t.max_all())
            .and_then(|t| t.to_scalar::<f64>())
            .expect("compare");
        assert!(
            difference < 1e-12,
            "composed weights differ by {difference}"
        );
    }

    #[test]
    fn attention_flags_match_the_python_pattern() {
        assert!(is_attention_flag("latent.0.token_mix.flash"));
        assert!(is_attention_flag("latent.11.token_mix.flash"));
        assert!(!is_attention_flag("latent.token_mix.flash"));
        assert!(!is_attention_flag("latent.0.token_mix.flash.x"));
        assert!(!is_attention_flag("latent.a.token_mix.flash"));
    }
}
