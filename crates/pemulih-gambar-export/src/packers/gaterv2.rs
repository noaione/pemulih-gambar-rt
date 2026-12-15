//! `exporter/_gaterv2.py`: pack GateRV2 FP32 parameters in the order the
//! native session executes them.

use candle_core::{DType, Tensor};
use pemulih_gambar_common::ModelFamily;
use pemulih_gambar_common::schema::{GATERV2_MAX_LEVELS as MAX_LEVELS, gaterv2_parameter_counts};

use crate::archs::gaterv2::{Block, GateRV2, GatedCNNBlock, Layer, MetaGated, RMSNorm, TokenMix};
use crate::pack::Weights;
use crate::torch::Conv2d;
use crate::{Model, Result, unsupported};

const RMS_EPS: f64 = 1e-6;

/// `_conv`: the layer is a plain convolution with this kernel, groups and bias.
fn check_conv(layer: &Conv2d, kernel: [usize; 2], groups: usize, bias: bool) -> Result<&Conv2d> {
    let cfg = layer.config();
    // `padding_mode` is always "zeros": no GateRV2 convolution sets another.
    if layer.kernel_size != kernel
        || cfg.groups != groups
        || cfg.stride != 1
        || cfg.dilation != 1
        || layer.padding != [kernel[0] / 2, kernel[1] / 2]
        || layer.bias().is_some() != bias
    {
        return Err(unsupported(format!(
            "Unsupported GateRV2 convolution: {}->{} kernel {:?}",
            layer.in_channels, layer.out_channels, layer.kernel_size
        )));
    }
    Ok(layer)
}

#[derive(Default)]
struct Packer {
    weights: Weights,
}

impl Packer {
    /// `Packer.add`: float32 bytes at the next 256-byte boundary. Like the
    /// Python packer, it does not look at the values.
    fn add(&mut self, value: &Tensor) -> Result<()> {
        self.weights.put(value, DType::F32)?;
        Ok(())
    }

    fn conv(&mut self, layer: &Layer, kernel: usize, groups: usize, bias: bool) -> Result<()> {
        let Layer::Conv2d(layer) = layer else {
            return Err(unsupported(format!(
                "Unsupported GateRV2 convolution: {layer:?}"
            )));
        };
        self.conv2d(layer, kernel, groups, bias)
    }

    fn conv2d(&mut self, layer: &Conv2d, kernel: usize, groups: usize, bias: bool) -> Result<()> {
        let conv = check_conv(layer, [kernel; 2], groups, bias)?;
        self.add(conv.weight())?;
        // `check_conv` guarantees the bias matches `bias`.
        conv.bias().map_or(Ok(()), |bias| self.add(bias))
    }

    fn norm(&mut self, layer: &Layer) -> Result<()> {
        let Layer::RMSNorm(layer) = layer else {
            return Err(unsupported(format!(
                "Unsupported GateRV2 RMSNorm: {layer:?}"
            )));
        };
        self.rms_norm(layer)
    }

    fn rms_norm(&mut self, layer: &RMSNorm) -> Result<()> {
        if layer.eps != RMS_EPS {
            return Err(unsupported(format!(
                "Unsupported GateRV2 RMSNorm: eps {}",
                layer.eps
            )));
        }
        self.add(&layer.scale)?;
        self.add(&layer.offset)
    }

    fn gated(&mut self, block: &GatedCNNBlock, dim: usize, attention: bool) -> Result<()> {
        let hidden = (3 * dim / 2) as i64;
        let dim_i = dim as i64;
        if block.split_indices != [hidden, hidden - dim_i, dim_i]
            || !matches!(block.act, Layer::Mish)
        {
            return Err(unsupported(
                "Unsupported GateRV2 gated block split or activation",
            ));
        }
        self.rms_norm(&block.norm)?;
        self.conv2d(&block.fc1, 1, 1, true)?;
        match (&block.token_mix, attention) {
            (TokenMix::Attention(mix), true) if mix.query_conv.out_channels == dim / 16 => {
                let layers = [&mix.query_conv, &mix.key_conv, &mix.value_conv]
                    .into_iter()
                    .map(|conv| check_conv(conv, [1, 1], 1, true))
                    .collect::<Result<Vec<_>>>()?;
                let weights: Vec<&Tensor> = layers.iter().map(|l| l.weight()).collect();
                let biases: Vec<&Tensor> = layers.iter().filter_map(|l| l.bias()).collect();
                self.add(&Tensor::cat(&weights, 0)?)?;
                self.add(&Tensor::cat(&biases, 0)?)?;
            }
            (_, true) => {
                return Err(unsupported(
                    "GateRV2 latent blocks require linear attention with 16x key reduction",
                ));
            }
            (TokenMix::InceptionDWConv2d(mix), false) => {
                let branch = dim / 8;
                if mix.split_indexes != [dim - 3 * branch, branch, branch, branch] {
                    return Err(unsupported("Unsupported GateRV2 inception token mixer"));
                }
                for (layer, kernel) in [
                    (&mix.dwconv_hw, [3, 3]),
                    (&mix.dwconv_w, [1, 11]),
                    (&mix.dwconv_h, [11, 1]),
                ] {
                    let conv = check_conv(layer, kernel, branch, true)?;
                    self.add(conv.weight())?;
                    conv.bias().map_or(Ok(()), |bias| self.add(bias))?;
                }
            }
            (_, false) => {
                return Err(unsupported("Unsupported GateRV2 inception token mixer"));
            }
        }
        self.conv2d(&block.fc2, 1, 1, true)
    }

    fn meta(&mut self, block: &MetaGated, dim: usize) -> Result<()> {
        // `local` and `sca` are fixed-size arrays, so their lengths hold.
        let (local, sca) = (&block.local, &block.sca);
        if !matches!(sca[0], Layer::AdaptiveAvgPool2d(_)) {
            return Err(unsupported("Unsupported GateRV2 MetaGated layout"));
        }
        self.norm(&local[0])?;
        self.conv(&local[1], 1, 1, true)?;
        self.conv(&local[2], 3, dim, true)?;
        self.conv(&sca[1], 1, 1, true)?;
        self.add(&block.gamma0)?;
        self.gated(&block.glob, dim, false)?;
        self.add(&block.gamma1)
    }

    fn build(&mut self, model: &GateRV2, base: usize) -> Result<()> {
        self.conv2d(&model.in_to_dim, 3, 1, true)?;
        for (level, layer) in model.encode.iter().enumerate() {
            for block in layer.gated() {
                self.meta(block, base << level)?;
            }
            self.conv(&layer.scale()[0], 3, 1, false)?;
        }
        let width = base << model.encode.len();
        for block in &model.latent {
            self.gated(block, width, true)?;
        }
        for (index, layer) in model.decode.iter().enumerate() {
            let Block::Up { shor, .. } = layer else {
                return Err(unsupported("GateRV2 decoder blocks must upsample"));
            };
            self.conv(&layer.scale()[0], 3, 1, false)?;
            self.conv2d(shor, 1, 1, true)?;
            for block in layer.gated() {
                self.meta(block, (width >> index) / 2)?;
            }
        }
        self.conv2d(&model.dim_to_in, 3, 1, true)
    }
}

/// `build_schedule` and `Package.write_model`.
pub fn export(model: &GateRV2) -> Result<Model> {
    let encoder: Vec<u32> = model
        .encode
        .iter()
        .map(|b| u32::try_from(b.gated().len()))
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| unsupported("GateRV2 configuration exceeds 32 bits"))?;
    let decoder: Vec<u32> = model
        .decode
        .iter()
        .map(|b| u32::try_from(b.gated().len()))
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| unsupported("GateRV2 configuration exceeds 32 bits"))?;
    let levels = encoder.len();
    let base = model.in_to_dim.out_channels;
    let mixers: Vec<_> = model
        .latent
        .iter()
        .filter_map(|block| match &block.token_mix {
            TokenMix::Attention(mix) => Some(mix),
            TokenMix::InceptionDWConv2d(_) => None,
        })
        .collect();
    if model.in_to_dim.in_channels != 3
        || model.dim_to_in.out_channels != 3
        || !(1..=MAX_LEVELS).contains(&levels)
        || decoder.len() != levels
        || model.pad != 1 << levels
        || !base.is_multiple_of(16)
        || !(16..=64).contains(&base)
        || model.latent.is_empty()
        || mixers.len() != model.latent.len()
    {
        return Err(unsupported(format!(
            "Unsupported GateRV2 topology: base={base}, encoder={encoder:?}, decoder={decoder:?}"
        )));
    }
    let eps = mixers[0].eps;
    if mixers.iter().any(|mix| mix.eps != eps) {
        return Err(unsupported(
            "GateRV2 latent attention blocks use different epsilons",
        ));
    }
    let too_large = || unsupported("GateRV2 configuration exceeds 32 bits");
    let int = |value: usize| u32::try_from(value).map_err(|_| too_large());
    let depths = |depths: &[u32]| -> Vec<u32> {
        let mut all = depths.to_vec();
        all.resize(MAX_LEVELS, 0);
        all
    };
    let mut architecture = Vec::new();
    let base_u32 = int(base)?;
    let latent_u32 = int(mixers.len())?;
    for value in [3, 3, 1, int(model.pad)?, base_u32, int(levels)?, latent_u32] {
        architecture.extend(value.to_le_bytes());
    }
    architecture.extend((eps as f32).to_le_bytes());
    for depth in depths(&encoder).into_iter().chain(depths(&decoder)) {
        architecture.extend(depth.to_le_bytes());
    }

    let mut packer = Packer::default();
    packer.build(model, base)?;
    let weights = packer.weights;
    // Each size is in bytes of float32 values.
    let counts: Vec<u64> = weights
        .sizes
        .iter()
        .map(|size| (*size / 4) as u64)
        .collect();
    if counts != gaterv2_parameter_counts(base_u32, &encoder, &decoder, latent_u32) {
        return Err(unsupported(
            "GateRV2 parameter layout differs from the native schema",
        ));
    }
    let table = weights
        .offsets
        .iter()
        .zip(&counts)
        .flat_map(|(&offset, &count)| [offset as u64, count])
        .flat_map(u64::to_le_bytes)
        .collect();
    Ok(Model {
        family: ModelFamily::GateRV2.id(),
        schema: ModelFamily::GateRV2.expected_schema(),
        sections: vec![(1, architecture), (2, table), (3, weights.bytes)],
    })
}

#[cfg(test)]
mod tests {
    use pemulih_gambar_common::schema::gaterv2_meta_counts;

    use super::*;

    #[test]
    fn parameter_counts_follow_the_depths() {
        let sum = |counts: Vec<u64>| counts.len();
        let one = sum(gaterv2_parameter_counts(16, &[1, 1], &[1, 1], 1));
        // Each extra MetaGated adds the 22 parameters of `gaterv2_meta_counts`.
        assert_eq!(
            sum(gaterv2_parameter_counts(16, &[2, 1], &[1, 1], 1)),
            one + 22
        );
        assert_eq!(
            sum(gaterv2_parameter_counts(16, &[1, 1], &[1, 1], 2)),
            one + 8
        );
        assert_eq!(gaterv2_meta_counts(16)[2], 2 * 16 * 16);
    }
}
