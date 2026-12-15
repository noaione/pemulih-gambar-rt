//! Pack an ESRGAN (RRDBNet) model for the native CUDA session.

use pemulih_gambar_common::ModelFamily;
use pemulih_gambar_common::schema::EsrganLayoutSpec;

use crate::archs::esrgan::RRDBNet;
use crate::pack::Weights;
use crate::torch::Conv2d;
use crate::{Model, Result, unsupported};

struct Packer {
    weights: Weights,
}

impl Packer {
    fn conv2d(&mut self, layer: &Conv2d, cin: usize, cout: usize) -> Result<()> {
        let cfg = layer.config();
        if (layer.in_channels, layer.out_channels, cfg.groups) != (cin, cout, 1)
            || layer.kernel_size != [3, 3]
            || layer.padding != [1, 1]
            || cfg.stride != 1
            || cfg.dilation != 1
        {
            return Err(unsupported(format!(
                "Unsupported ESRGAN convolution: expected {cin}->{cout} 3x3 pad=1, got {}->{} {:?} pad={:?}",
                layer.in_channels, layer.out_channels, layer.kernel_size, layer.padding
            )));
        }
        let Some(bias) = layer.bias() else {
            return Err(unsupported("ESRGAN convolution is missing bias"));
        };
        self.weights.f32(layer.weight())?;
        self.weights.f32(bias)?;
        Ok(())
    }

    fn build(&mut self, model: &RRDBNet) -> Result<EsrganLayoutSpec> {
        let a = model.args;
        if (a.in_nc, a.out_nc) != (3, 3)
            || !matches!(a.shuffle_factor, 1 | 2 | 4)
            || !(0..=3).contains(&a.upsample_stages)
            || !(1..=64).contains(&a.num_blocks)
            || !(16..=256).contains(&a.num_filters)
            || !a.num_filters.is_multiple_of(8)
            || !(8..=128).contains(&a.growth_channels)
            || !a.growth_channels.is_multiple_of(8)
        {
            return Err(unsupported(format!(
                "Unsupported ESRGAN configuration: {a:?}"
            )));
        }
        let in_nc_internal = a.in_nc * a.shuffle_factor * a.shuffle_factor;
        let nf = a.num_filters;
        let gc = a.growth_channels;

        self.conv2d(&model.conv_first, in_nc_internal, nf)?;
        for rrdb in &model.blocks {
            for rdb in &rrdb.rdbs {
                for (i, conv) in rdb.convs.iter().take(4).enumerate() {
                    self.conv2d(conv, nf + i * gc, gc)?;
                }
                self.conv2d(&rdb.convs[4], nf + 4 * gc, nf)?;
            }
        }
        self.conv2d(&model.conv_body, nf, nf)?;
        for upconv in &model.upconvs {
            self.conv2d(upconv, nf, nf)?;
        }
        self.conv2d(&model.hr_conv0, nf, nf)?;
        self.conv2d(&model.hr_conv1, nf, a.out_nc)?;

        Ok(EsrganLayoutSpec {
            input_channels: a.in_nc as u32,
            output_channels: a.out_nc as u32,
            scale: a.net_scale as u32,
            shuffle_factor: a.shuffle_factor as u32,
            num_blocks: a.num_blocks as u32,
            num_filters: nf as u32,
            growth_channels: gc as u32,
            upsample_stages: a.upsample_stages as u32,
        })
    }
}

pub fn export(model: &RRDBNet) -> Result<Model> {
    let mut packer = Packer {
        weights: Weights::default(),
    };
    let spec = packer.build(model)?;
    let arch = [
        spec.input_channels,
        spec.output_channels,
        spec.scale,
        spec.shuffle_factor,
        spec.num_blocks,
        spec.num_filters,
        spec.growth_channels,
        spec.upsample_stages,
        0,
    ];
    Ok(Model {
        family: ModelFamily::ESRGAN.id(),
        schema: ModelFamily::ESRGAN.expected_schema(),
        sections: vec![
            (1, arch.iter().flat_map(|v| v.to_le_bytes()).collect()),
            (3, packer.weights.bytes),
        ],
    })
}
