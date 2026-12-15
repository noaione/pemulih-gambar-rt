//! `exporter/_mosr.py`: pack a MoSR model for the native CUDA session.

use pemulih_gambar_common::schema::{MosrLayoutSpec, mosr_parameter_sizes};
use pemulih_gambar_common::{ModelFamily, MosrUpsampler};

use crate::archs::mosr::{GatedCNNBlock, Layer, MoSR, Upsampler};
use crate::pack::Weights;
use crate::torch::Conv2d;
use crate::{Model, Result, unsupported};

const NORM_EPS: f64 = 1e-6;

struct Packer {
    weights: Weights,
}

impl Packer {
    fn conv(
        &mut self,
        layer: &Layer,
        cin: usize,
        cout: usize,
        kernel: [usize; 2],
        groups: usize,
        bias: bool,
    ) -> Result<()> {
        let Layer::Conv2d(layer) = layer else {
            return Err(unsupported(format!(
                "Unsupported MoSR convolution: {layer:?}"
            )));
        };
        self.conv2d(layer, cin, cout, kernel, groups, bias)
    }

    fn conv2d(
        &mut self,
        layer: &Conv2d,
        cin: usize,
        cout: usize,
        kernel: [usize; 2],
        groups: usize,
        bias: bool,
    ) -> Result<()> {
        let cfg = layer.config();
        // `padding_mode` is always "zeros": no MoSR convolution sets another.
        if (layer.in_channels, layer.out_channels, cfg.groups) != (cin, cout, groups)
            || layer.kernel_size != kernel
            || layer.padding != [kernel[0] / 2, kernel[1] / 2]
            || cfg.stride != 1
            || cfg.dilation != 1
            || layer.bias().is_some() != bias
        {
            return Err(unsupported(format!(
                "Unsupported MoSR convolution: {cin}->{cout} expected, got {}->{} kernel {:?}",
                layer.in_channels, layer.out_channels, layer.kernel_size
            )));
        }
        self.weights.f32(layer.weight())?;
        if let Some(bias) = layer.bias() {
            self.weights.f32(bias)?;
        }
        Ok(())
    }

    fn gated(
        &mut self,
        layer: &Layer,
        dim: usize,
        hidden: usize,
        kernel_size: usize,
    ) -> Result<()> {
        let Layer::GatedCNNBlock(layer) = layer else {
            return Err(unsupported("Unsupported MoSR gated block"));
        };
        let GatedCNNBlock {
            norm,
            fc1,
            act,
            split_indices,
            conv,
            fc2,
        } = layer.as_ref();
        if norm.eps != NORM_EPS
            || norm.weight.dims() != [dim]
            || norm.bias.dims() != [dim]
            || !matches!(act, Layer::Mish)
            || *split_indices != [hidden as i64, hidden as i64 - dim as i64, dim as i64]
        {
            return Err(unsupported("Unsupported MoSR gated block"));
        }
        self.weights.f32(&norm.weight)?;
        self.weights.f32(&norm.bias)?;
        self.conv2d(fc1, dim, 2 * hidden, [3, 3], 1, true)?;
        self.conv2d(conv, dim, dim, [kernel_size; 2], dim, true)?;
        self.conv2d(fc2, hidden, dim, [3, 3], 1, true)
    }

    fn build(&mut self, model: &MoSR) -> Result<[u32; 10]> {
        let gblocks = &model.gblocks;
        if gblocks.len() < 7 {
            return Err(unsupported("Unsupported MoSR body length"));
        }
        let Layer::Conv2d(stem) = &gblocks[0] else {
            return Err(unsupported("Unsupported MoSR stem"));
        };
        let (in_ch, dim) = (stem.in_channels, stem.out_channels);
        if in_ch != 3 || !dim.is_multiple_of(8) || !(16..=256).contains(&dim) {
            return Err(unsupported(format!(
                "Unsupported MoSR stem shape: {in_ch} -> {dim}"
            )));
        }
        self.conv(&gblocks[0], in_ch, dim, [3, 3], 1, true)?;

        let body_blocks = &gblocks[1..gblocks.len() - 5];
        let first = match body_blocks.first() {
            Some(Layer::GatedCNNBlock(first)) if body_blocks.len() <= 64 => first,
            _ => return Err(unsupported("Unsupported MoSR gated block sequence")),
        };
        let hidden = first.split_indices[0];
        let kernel_size = first.conv.kernel_size[0];
        if !(dim as i64 <= hidden && hidden <= 4 * dim as i64)
            || kernel_size % 2 != 1
            || !(1..=31).contains(&kernel_size)
        {
            return Err(unsupported(format!(
                "Unsupported MoSR block config: dim={dim}, hidden={hidden}, kernel={kernel_size}"
            )));
        }
        let hidden = hidden as usize;
        for block in body_blocks {
            self.gated(block, dim, hidden, kernel_size)?;
        }

        let tail = &gblocks[gblocks.len() - 5..];
        if !matches!(tail[1], Layer::Mish) || !matches!(tail[3], Layer::Mish) {
            return Err(unsupported("Unsupported MoSR body tail activations"));
        }
        self.conv(&tail[0], dim, 2 * dim, [3, 3], 1, true)?;
        self.conv(&tail[2], 2 * dim, dim, [3, 3], 1, true)?;
        self.conv(&tail[4], dim, dim, [1, 1], 1, true)?;

        let shortcut = &model.shortcut;
        if !matches!(shortcut.block[1], Layer::Mish) || !matches!(shortcut.block[3], Layer::Mish) {
            return Err(unsupported("Unsupported MoSR ConvBlock shortcut"));
        }
        self.conv(&shortcut.block[0], in_ch, dim, [3, 3], 1, true)?;
        self.conv(&shortcut.block[2], dim, dim, [3, 3], 1, true)?;
        self.conv2d(&shortcut.conv11, in_ch, dim, [1, 1], 1, true)?;

        let out_ch = 3;
        let mut dysample_groups = 0;
        let (scale, upsampler_kind) = match &model.upsampler {
            Upsampler::Gps(gps) => {
                let scale = gps.ps;
                self.conv2d(
                    &gps.in_to_k,
                    dim,
                    out_ch * scale * scale * 8,
                    [3, 3],
                    1,
                    true,
                )?;
                (scale, MosrUpsampler::Gps as usize)
            }
            Upsampler::Sequential([conv, shuffle]) => {
                let Layer::PixelShuffle(scale) = *shuffle else {
                    return Err(unsupported("Unsupported MoSR pixel-shuffle upsampler"));
                };
                self.conv(conv, dim, out_ch * scale * scale, [3, 3], 1, true)?;
                (scale, MosrUpsampler::Ps as usize)
            }
            Upsampler::DySample(up) => {
                let Some(end_conv) = up.end_conv.as_ref().filter(|_| up.end_convolution) else {
                    return Err(unsupported("MoSR DySample requires end_convolution=True"));
                };
                let scale = up.scale;
                dysample_groups = up.groups;
                if scale < 2 || dysample_groups == 0 || !dim.is_multiple_of(dysample_groups) {
                    return Err(unsupported("Unsupported MoSR DySample parameters"));
                }
                let offset_ch = 2 * dysample_groups * scale * scale;
                self.conv2d(&up.offset, dim, offset_ch, [1, 1], 1, true)?;
                self.conv2d(&up.scope, dim, offset_ch, [1, 1], 1, false)?;
                self.conv2d(end_conv, dim, out_ch, [1, 1], 1, true)?;
                (scale, MosrUpsampler::Dys as usize)
            }
        };
        let config = [
            in_ch,
            out_ch,
            scale,
            body_blocks.len(),
            dim,
            hidden,
            kernel_size,
            upsampler_kind,
            dysample_groups,
            0,
        ];
        config
            .map(u32::try_from)
            .into_iter()
            .collect::<std::result::Result<Vec<u32>, _>>()
            .ok()
            .and_then(|c| c.try_into().ok())
            .ok_or_else(|| unsupported("MoSR configuration exceeds 32 bits"))
    }
}

/// `build_schedule` and `Package.write_model`.
pub fn export(model: &MoSR) -> Result<Model> {
    let mut packer = Packer {
        weights: Weights::default(),
    };
    let config = packer.build(model)?;
    let expected = mosr_parameter_sizes(&MosrLayoutSpec {
        input_channels: config[0],
        output_channels: config[1],
        scale: config[2],
        blocks: config[3],
        dim: config[4],
        hidden: config[5],
        kernel_size: config[6],
        upsampler: config[7],
        dysample_groups: config[8],
    })
    .ok_or_else(|| unsupported(format!("Unsupported MoSR upsampler kind: {}", config[7])))?;
    let actual: Vec<u64> = packer.weights.sizes.iter().map(|&s| s as u64).collect();
    if actual != expected {
        return Err(unsupported(
            "Packed MoSR parameters differ from the native schema",
        ));
    }
    Ok(Model {
        family: ModelFamily::MoSR.id(),
        schema: ModelFamily::MoSR.expected_schema(),
        sections: vec![
            (1, config.iter().flat_map(|v| v.to_le_bytes()).collect()),
            (3, packer.weights.bytes),
        ],
    })
}
