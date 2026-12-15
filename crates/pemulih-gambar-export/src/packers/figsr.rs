//! `exporter/_figsr.py`: pack the direct-shuffle FiGSR model for the native
//! CUDA session.

use candle_core::Tensor;
use pemulih_gambar_common::ModelFamily;
use pemulih_gambar_common::schema::{
    FIGSR_BLOCK_FILTERS, FIGSR_CONFIG, FIGSR_HEAD, FIGSR_TAIL, figsr_parameter_sizes,
};

use crate::archs::figsr::{Figsr, GatedCNNBlock, Layer, RMSNorm};
use crate::pack::Weights;
use crate::torch::Conv2d;
use crate::{Model, Result, unsupported};

/// Input lanes, output lanes, kernel height and width, groups.
type Filter = [usize; 5];

fn filter_usize(filter: [u64; 5]) -> Filter {
    filter.map(|v| v as usize)
}

struct Packer {
    weights: Weights,
}

impl Packer {
    fn norm(&mut self, norm: &RMSNorm, channels: usize) -> Result<()> {
        let positive = |tensor: &Tensor| -> Result<bool> {
            Ok(tensor
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .all(|v| *v > 0.0))
        };
        if norm.scale.dims() != [channels]
            || norm.offset.dims() != [channels]
            || norm.eps.dims() != [1]
            || norm.rms.dims() != [1]
            || !(positive(&norm.eps)? && positive(&norm.rms)?)
        {
            return Err(unsupported("Unsupported FiGSR RMS normalization"));
        }
        let packed = Tensor::cat(&[&norm.scale, &norm.offset, &norm.eps, &norm.rms], 0)?;
        self.weights.f32(&packed)
    }

    fn convolution(
        &mut self,
        layer: &Conv2d,
        packed: Filter,
        input_channels: Option<usize>,
        output_channels: Option<usize>,
    ) -> Result<()> {
        let [cin, cout, kh, kw, groups] = packed;
        let cfg = layer.config();
        // `padding_mode` is always "zeros": no FiGSR convolution sets another.
        if layer.in_channels != input_channels.unwrap_or(cin)
            || layer.out_channels != output_channels.unwrap_or(cout)
            || cfg.groups != groups
            || layer.kernel_size != [kh, kw]
            || layer.padding != [kh / 2, kw / 2]
            || cfg.stride != 1
            || cfg.dilation != 1
        {
            return Err(unsupported(format!(
                "Unsupported FiGSR convolution for packed shape {packed:?}"
            )));
        }
        let Some(bias) = layer.bias() else {
            return Err(unsupported(format!(
                "Unsupported FiGSR convolution for packed shape {packed:?}"
            )));
        };
        // Zero-pad the missing input lanes (per group) and output lanes.
        let weight = layer
            .weight()
            .pad_with_zeros(1, 0, (cin - layer.in_channels) / groups)?
            .pad_with_zeros(0, 0, cout - layer.out_channels)?;
        self.weights.f32(&weight.permute((0, 2, 3, 1))?)?;
        self.weights
            .f32(&bias.pad_with_zeros(0, 0, cout - layer.out_channels)?)
    }

    fn block(
        &mut self,
        block: &GatedCNNBlock,
        index: usize,
        dim: usize,
        hidden: usize,
        fourier: usize,
    ) -> Result<()> {
        let unit = &block.conv.fu;
        let (hidden, dim, fourier) = (hidden as i64, dim as i64, fourier as i64);
        if !matches!(block.act, Layer::SiLU)
            || block.split_indices != [hidden, hidden - dim, fourier, fourier, fourier, fourier]
            || !matches!(
                unit.gelu,
                Layer::Gelu {
                    approximate: "none"
                }
            )
        {
            return Err(unsupported(format!("Unsupported FiGSR block {index}")));
        }
        self.norm(&block.norm, dim as usize)?;
        self.norm(&unit.rn, 2 * fourier as usize)?;
        self.norm(&unit.post_norm, fourier as usize)?;
        let layers = [
            &block.fc1,
            &unit.fpe,
            &unit.fdc,
            &block.conv.convhw,
            &block.conv.convw,
            &block.conv.convh,
            &block.fc2,
        ];
        for (layer, packed) in layers
            .into_iter()
            .zip(FIGSR_BLOCK_FILTERS.map(filter_usize))
        {
            self.convolution(layer, packed, None, None)?;
        }
        Ok(())
    }

    fn build(&mut self, model: &Figsr) -> Result<()> {
        let [
            cin,
            cout,
            scale,
            _,
            alignment,
            dim,
            blocks,
            hidden,
            fourier,
            _,
            _,
        ] = FIGSR_CONFIG.map(|v| v as usize);
        let (first, second) = (&model.gfisr_body_half, &model.gfisr_body_half_2);
        let scale_norm = model.scale_norm.flatten_all()?.to_vec1::<f32>()?;
        // `second` excludes the closing convolution, which the type holds apart.
        if first.len() != blocks
            || second.len() != blocks
            || model.pad != alignment
            || model.scale != scale
            || model.upscale.len() != 2
            || !matches!(model.upscale[1], Layer::PixelShuffle(factor) if factor == scale)
            || model.shift.dims() != [1, cin, 1, 1]
            || model.scale_norm.dims() != model.shift.dims()
            || scale_norm.contains(&0.0)
        {
            return Err(unsupported("Unsupported FiGSR topology"));
        }
        let affine = Tensor::cat(
            &[
                &model.shift.flatten_all()?,
                &model.scale_norm.flatten_all()?,
            ],
            0,
        )?;
        self.weights.f32(&affine)?;
        self.convolution(&model.in_to_dim, filter_usize(FIGSR_HEAD), Some(cin), None)?;
        for (index, block) in first.iter().chain(second).enumerate() {
            self.block(block, index, dim, hidden, fourier)?;
        }
        let tail = FIGSR_TAIL.map(filter_usize);
        self.convolution(&model.gfisr_body_half_2_conv, tail[0], None, None)?;
        self.convolution(&model.cat_to_dim, tail[1], None, None)?;
        let Layer::Conv2d(shuffle) = &model.upscale[0] else {
            return Err(unsupported(format!(
                "Unsupported FiGSR convolution for packed shape {:?}",
                tail[2]
            )));
        };
        self.convolution(shuffle, tail[2], None, Some(cout * scale * scale))
    }
}

/// `build_schedule` and `Package.write_model`.
pub fn export(model: &Figsr) -> Result<Model> {
    let mut packer = Packer {
        weights: Weights::default(),
    };
    packer.build(model)?;
    let actual: Vec<u64> = packer.weights.sizes.iter().map(|&s| s as u64).collect();
    if actual != figsr_parameter_sizes() {
        return Err(unsupported(
            "FiGSR parameters differ from the native schema",
        ));
    }
    Ok(Model {
        family: ModelFamily::FiGSR.id(),
        schema: ModelFamily::FiGSR.expected_schema(),
        sections: vec![
            (
                1,
                FIGSR_CONFIG.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
            (3, packer.weights.bytes),
        ],
    })
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device};
    use candle_nn::VarBuilder;

    use super::*;
    use crate::torch::{conv2d, padding};

    #[test]
    fn convolution_pads_lanes_and_permutes_to_ohwi() {
        // A 3-channel head into 8 lanes: the weight grows to 32 * 3 * 3 * 8 floats.
        let device = Device::Cpu;
        let tensors = [
            ("weight", Tensor::ones((32, 3, 3, 3), DType::F32, &device)),
            ("bias", Tensor::ones(32, DType::F32, &device)),
        ]
        .into_iter()
        .map(|(name, tensor)| tensor.map(|t| (name.to_string(), t)))
        .collect::<candle_core::Result<_>>()
        .expect("tensors");
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
        let layer = conv2d(3, 32, 3, padding(1), vb).expect("conv");
        let mut packer = Packer {
            weights: Weights::default(),
        };
        packer
            .convolution(&layer, filter_usize(FIGSR_HEAD), Some(3), None)
            .expect("pack");
        assert_eq!(packer.weights.sizes, [32 * 9 * 8 * 4, 32 * 4]);
        let ones = packer.weights.bytes[..32 * 9 * 8 * 4]
            .chunks(4)
            .filter(|v| *v == 1f32.to_le_bytes())
            .count();
        assert_eq!(ones, 32 * 9 * 3);
        assert!(
            packer
                .convolution(&layer, filter_usize(FIGSR_HEAD), None, None)
                .is_err()
        );
    }
}
