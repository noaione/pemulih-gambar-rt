//! Resselt's SPAN: `archs/span/__init__.py` (detection) and `archs/span/arch.py`
//! (the module tree, including the `Conv3XC` merge that every forward repeats).

use candle_core::{DType, Tensor};
use candle_nn::{Conv2dConfig, VarBuilder};
use pemulih_gambar_common::schema::{SPAN_CONFIG, SPAN_FILTERS};

use super::smosr::fuse;
use crate::archs::has_all;
use crate::checkpoint::State;
use crate::torch::{Conv2d, StateDict, conv2d, padding};
use crate::{Result, unsupported};

pub fn detect(state: &State) -> bool {
    has_all(
        state,
        &[
            "conv_1.sk.weight",
            "block_1.c1_r.sk.weight",
            "block_1.c1_r.eval_conv.weight",
            "block_1.c3_r.eval_conv.weight",
            "conv_cat.weight",
            "conv_2.sk.weight",
            "conv_2.eval_conv.weight",
            "upsampler.0.weight",
        ],
    )
}

/// `Conv3XC(c_in, c_out, gain1=2)` after `update_params`. The stored `eval_conv` is stale: Resselt
/// overwrites it, so it is only checked for its shape.
fn conv3xc(c_in: usize, c_out: usize, vb: VarBuilder) -> Result<(Tensor, Tensor)> {
    let cfg = Conv2dConfig::default();
    conv2d(c_in, c_out, 3, padding(1), vb.pp("eval_conv"))?;
    let wide = |conv: Conv2d| -> Result<Conv2d> {
        let bias = conv.bias().map(|b| b.to_dtype(DType::F64)).transpose()?;
        let weight = conv.weight().to_dtype(DType::F64)?;
        Ok(Conv2d {
            conv: candle_nn::Conv2d::new(weight, bias, *conv.config()),
            ..conv
        })
    };
    let conv = vb.pp("conv");
    let layers = [
        wide(conv2d(c_in, 2 * c_in, 1, cfg, conv.pp(0))?)?,
        wide(conv2d(2 * c_in, 2 * c_out, 3, cfg, conv.pp(1))?)?,
        wide(conv2d(2 * c_out, c_out, 1, cfg, conv.pp(2))?)?,
    ];
    let sk = wide(conv2d(c_in, c_out, 1, cfg, vb.pp("sk"))?)?;
    fuse(layers.each_ref(), &sk)
}

/// The weight and bias of every merged convolution, in `SPAN_FILTERS` order.
pub fn load(sd: &StateDict) -> Result<Vec<(Tensor, Tensor)>> {
    // Without `no_norm`, SPAN computes `(x - mean) * img_range`, and neither value is in the checkpoint.
    if !sd.contains("no_norm") {
        return Err(unsupported(
            "SPAN checkpoints without `no_norm` are not supported",
        ));
    }
    sd.take("no_norm")?;
    let vb = sd.vb();
    let mut names = vec!["conv_1".to_string()];
    for block in 1..=SPAN_CONFIG[4] {
        names.extend((1..=3).map(|conv| format!("block_{block}.c{conv}_r")));
    }
    names.extend(["conv_2", "conv_cat", "upsampler.0"].map(String::from));
    names
        .iter()
        .zip(SPAN_FILTERS)
        .map(|(name, (cin, cout, k))| {
            if name != "conv_cat" && name != "upsampler.0" {
                return conv3xc(cin, cout, vb.pp(name));
            }
            let conv = conv2d(cin, cout, k, padding(k / 2), vb.pp(name))?;
            let bias = conv
                .bias()
                .ok_or_else(|| unsupported("Missing SPAN bias"))?;
            Ok((conv.weight().clone(), bias.clone()))
        })
        .collect()
}
