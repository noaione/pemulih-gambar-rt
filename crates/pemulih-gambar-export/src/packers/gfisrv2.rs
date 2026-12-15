//! `exporter/_gfisrv2.py`: pack the direct-shuffle GFISRv2 topology without
//! narrowing checkpoint weights.

use candle_core::{DType, Tensor};
use pemulih_gambar_common::ModelFamily;
use pemulih_gambar_common::schema::{GFISRV2_CONFIG, gfisrv2_parameter_sizes};

use crate::archs::gfisrv2::{Branch, GFISRV2, GatedCNNBlock, InToDim, Layer, RMSNorm};
use crate::pack::Weights;
use crate::torch::Conv2d;
use crate::{Model, Result, unsupported};

const NORM_EPS: f64 = 1e-6;

struct Packer {
    weights: Weights,
}

impl Packer {
    fn add(&mut self, tensor: &Tensor) -> Result<()> {
        self.weights.put(tensor, DType::F32)?;
        Ok(())
    }

    fn norm(&mut self, layer: &RMSNorm, channels: usize) -> Result<()> {
        if layer.eps != NORM_EPS
            || layer.scale.dims() != [channels, 1, 1]
            || layer.offset.dims() != layer.scale.dims()
        {
            return Err(unsupported("Unsupported GFISRv2 RMSNorm"));
        }
        self.add(&layer.scale)?;
        self.add(&layer.offset)
    }

    fn conv(
        &mut self,
        layer: &Layer,
        cin: usize,
        cout: usize,
        kernel: [usize; 2],
        groups: usize,
    ) -> Result<()> {
        let Layer::Conv2d(layer) = layer else {
            return Err(unsupported("Unsupported GFISRv2 convolution"));
        };
        self.conv2d(layer, cin, cout, kernel, groups)
    }

    fn conv2d(
        &mut self,
        layer: &Conv2d,
        cin: usize,
        cout: usize,
        kernel: [usize; 2],
        groups: usize,
    ) -> Result<()> {
        let cfg = layer.config();
        // `padding_mode` is always "zeros": no GFISRv2 convolution sets another.
        if (layer.in_channels, layer.out_channels, cfg.groups) != (cin, cout, groups)
            || layer.kernel_size != kernel
            || layer.padding != [kernel[0] / 2, kernel[1] / 2]
            || cfg.stride != 1
            || cfg.dilation != 1
            || layer.bias().is_none()
        {
            return Err(unsupported("Unsupported GFISRv2 convolution"));
        }
        self.add(layer.weight())?;
        if let Some(bias) = layer.bias() {
            self.add(bias)?;
        }
        Ok(())
    }

    /// A branch that must be a depthwise convolution.
    fn branch(
        &mut self,
        branch: &Branch,
        cin: usize,
        cout: usize,
        kernel: [usize; 2],
        groups: usize,
    ) -> Result<()> {
        match branch {
            Branch::Conv2d(layer) => self.conv2d(layer, cin, cout, kernel, groups),
            Branch::FourierUnit(_) => Err(unsupported("Unsupported GFISRv2 convolution")),
        }
    }

    fn block(
        &mut self,
        layer: &Layer,
        index: usize,
        dim: usize,
        hidden: usize,
        fourier: usize,
    ) -> Result<()> {
        let unsupported_block = || unsupported(format!("Unsupported GFISRv2 block {index}"));
        let Layer::GatedCNNBlock(layer) = layer else {
            return Err(unsupported_block());
        };
        let GatedCNNBlock {
            gamma,
            norm,
            fc1,
            act,
            split_indices,
            conv,
            fc2,
        } = layer.as_ref();
        if !matches!(act, Layer::SiLU)
            || *split_indices != [hidden as i64, hidden as i64 - dim as i64, dim as i64]
            || gamma.dims() != [1, dim, 1, 1]
        {
            return Err(unsupported_block());
        }
        let band = (dim - fourier) / 3;
        let mut canonical = [&conv.pconv, &conv.dwconv_hw, &conv.dwconv_w, &conv.dwconv_h];
        let shift = index % 4;
        canonical.rotate_right(shift);
        let [unit, square, row, column] = canonical;
        let mut widths = [fourier, band, band, band];
        widths.rotate_left(shift);
        let Branch::FourierUnit(unit) = unit else {
            return Err(unsupported(format!(
                "Unsupported GFISRv2 inception rotation in block {index}"
            )));
        };
        if conv.split_indexes != widths {
            return Err(unsupported(format!(
                "Unsupported GFISRv2 inception rotation in block {index}"
            )));
        }
        self.norm(norm, dim)?;
        self.conv2d(fc1, dim, 2 * hidden, [3, 3], 1)?;
        let packed = 2 * fourier;
        self.norm(&unit.rn, packed)?;
        self.conv2d(&unit.fpe, packed, packed, [3, 3], packed)?;
        self.conv2d(&unit.fdc, packed, packed, [1, 1], 1)?;
        self.norm(&unit.post_norm, fourier)?;
        self.branch(square, band, band, [3, 3], band)?;
        self.branch(row, band, band, [1, 11], band)?;
        self.branch(column, band, band, [11, 1], band)?;
        self.conv2d(fc2, hidden, dim, [3, 3], 1)?;
        self.add(gamma)
    }

    fn build(&mut self, model: &GFISRV2) -> Result<()> {
        let [cin, cout, scale, dim, blocks, hidden, fourier] = GFISRV2_CONFIG.map(|v| v as usize);
        let body = &model.gfisr_body;
        let layers = &model.upscale.layers;
        if model.scale != scale
            || body.len() != blocks + 3
            || !matches!(body[body.len() - 2], Layer::SiLU)
            || layers.len() != 2
            || !matches!(layers[1], Layer::PixelShuffle(factor) if factor == scale)
        {
            return Err(unsupported("Unsupported GFISRv2 topology"));
        }
        match &model.in_to_dim {
            InToDim::Conv2d(layer) => self.conv2d(layer, cin, dim, [3, 3], 1)?,
            InToDim::Sequential(_) => return Err(unsupported("Unsupported GFISRv2 convolution")),
        }
        for (index, layer) in body[..body.len() - 3].iter().enumerate() {
            self.block(layer, index, dim, hidden, fourier)?;
        }
        self.conv(&body[body.len() - 3], dim, 2 * dim, [3, 3], 1)?;
        self.conv(&body[body.len() - 1], 2 * dim, dim, [3, 3], 1)?;
        self.conv(&layers[0], dim, cout * scale * scale, [3, 3], 1)
    }
}

/// `build_schedule` and `Package.write_model`.
pub fn export(model: &GFISRV2) -> Result<Model> {
    let mut packer = Packer {
        weights: Weights::default(),
    };
    packer.build(model)?;
    let actual: Vec<u64> = packer.weights.sizes.iter().map(|&s| s as u64).collect();
    if actual != gfisrv2_parameter_sizes() {
        return Err(unsupported(
            "GFISRv2 parameters differ from the native schema",
        ));
    }
    Ok(Model {
        family: ModelFamily::GFISRv2.id(),
        schema: ModelFamily::GFISRv2.expected_schema(),
        sections: vec![
            (
                1,
                GFISRV2_CONFIG
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ),
            (3, packer.weights.bytes),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameter_sizes_cover_every_tensor() {
        // Stem, 24 blocks of 21 tensors, two body convolutions and the shuffle convolution.
        assert_eq!(gfisrv2_parameter_sizes().len(), 2 + 24 * 21 + 2 + 2 + 2);
    }
}
