//! `exporter/_smosr.py`: pack the eval-mode convolutions of the
//! direct-shuffle 2x SMoSR model.

use pemulih_gambar_common::ModelFamily;
use pemulih_gambar_common::schema::{SMOSR_CONFIG, SMOSR_FILTERS};

use crate::archs::smosr::{Layer, SMoSR};
use crate::pack::Weights;
use crate::torch::Conv2d;
use crate::{Model, Result, unsupported};

/// `convolution`: the layer, checked against the kernel's expectations.
fn convolution(layer: Option<&Conv2d>, cin: usize, cout: usize, size: usize) -> Result<&Conv2d> {
    // `padding_mode` is always "zeros": no SMoSR convolution sets another.
    layer
        .filter(|layer| {
            let cfg = layer.config();
            (layer.in_channels, layer.out_channels, cfg.groups) == (cin, cout, 1)
                && layer.kernel_size == [size; 2]
                && layer.padding == [size / 2; 2]
                && cfg.stride == 1
                && cfg.dilation == 1
                && layer.bias().is_some()
        })
        .ok_or_else(|| {
            unsupported(format!(
                "Unsupported SMoSR convolution. Expected {cin} to {cout}, {size}x{size}"
            ))
        })
}

/// The filters in the order the native kernel runs them.
fn filters(model: &SMoSR) -> Result<Vec<&Conv2d>> {
    let [cin, cout, scale, context, dim, _, middle, _] = SMOSR_CONFIG.map(|v| v as usize);
    // The block counts of `blocks_1` and `end_block` are fixed by their types.
    let [conv, Layer::PixelShuffle(factor)] = model.upsampler.layers.as_slice() else {
        return Err(unsupported("Unsupported SMoSR topology"));
    };
    if model.scale != context * scale || model.blocks_2.len() != middle || *factor != scale {
        return Err(unsupported("Unsupported SMoSR topology"));
    }
    let rgb_skip = cin * scale.pow(2);
    let blocks = (model.blocks_1.iter())
        .chain(&model.blocks_2)
        .chain([&model.end_block.0]);
    let mut filters = vec![convolution(Some(&model.short), cin, rgb_skip, 1)?];
    for (index, block) in blocks.enumerate() {
        let body = &block.body;
        if !matches!(body[1], Layer::SiLU) || !matches!(body[3], Layer::SiLU) {
            return Err(unsupported(format!("Unsupported SMoSR block {index}")));
        }
        if index == 0 {
            filters.push(convolution(block.short.as_ref(), cin, dim, 1)?);
        } else if block.short.is_some() {
            return Err(unsupported(format!(
                "Unsupported SMoSR shortcut in block {index}"
            )));
        }
        filters.extend([
            convolution(body[0].conv(), if index == 0 { cin } else { dim }, dim, 3)?,
            convolution(body[2].conv(), dim, dim, 3)?,
            convolution(body[4].conv(), dim, 2 * dim, 3)?,
        ]);
    }
    filters.push(convolution(
        Some(model.end_block.1.eval_conv()),
        dim,
        dim,
        3,
    )?);
    filters.push(convolution(
        conv.conv(),
        rgb_skip + dim,
        cout * scale.pow(2),
        3,
    )?);
    Ok(filters)
}

/// `build_schedule` and `Package.write_model`. Fuses the model's
/// re-parameterized convolutions in place, as `model.eval()` does.
pub fn export(model: &mut SMoSR) -> Result<Model> {
    filters(model)?;
    // Fused ConvNXC and DOConv2d weights are computed in float64, which keeps
    // the packed values independent of the CPU and BLAS summation order.
    model.eval()?;
    let filters = filters(model)?;
    if filters.len() != SMOSR_FILTERS.len() {
        return Err(unsupported("Unsupported SMoSR topology"));
    }
    let mut weights = Weights::default();
    for (layer, (inputs, outputs, _)) in filters.into_iter().zip(SMOSR_FILTERS) {
        let bias = layer
            .bias()
            .ok_or_else(|| unsupported("Missing SMoSR bias"))?;
        let lanes = (outputs as usize) - bias.elem_count();
        let weight = layer
            .weight()
            .pad_with_zeros(1, 0, (inputs as usize) - layer.in_channels)?
            .pad_with_zeros(0, 0, lanes)?;
        // OIHW to OHWI, rounded from float64 to the packed float32.
        weights.f32(&weight.permute((0, 2, 3, 1))?)?;
        weights.f32(&bias.pad_with_zeros(0, 0, lanes)?)?;
    }
    Ok(Model {
        family: ModelFamily::SMoSR.id(),
        schema: ModelFamily::SMoSR.expected_schema(),
        sections: vec![
            (
                1,
                SMOSR_CONFIG.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
            (3, weights.bytes),
        ],
    })
}
