//! Ports of the Resselt architectures (`resselt/archs/<family>`) that the
//! native kernels run: each family's detection, its config read from tensor shapes, and its module tree.

use candle_core::{DType, Tensor};
use candle_nn::{Conv2dConfig, VarBuilder};

use crate::checkpoint::State;
use crate::torch::{Conv2d, conv2d, conv2d_no_bias};
use crate::{Result, unsupported};

pub mod dat2;
pub mod esrgan;
pub mod fdat;
pub mod figsr;
pub mod gaterv2;
pub mod gaterv3;
pub mod gfisrv2;
pub mod moesr;
pub mod mosr;
pub mod smosr;
pub mod span;

/// `KeyCondition.has_all`.
pub fn has_all(state: &State, keys: &[&str]) -> bool {
    keys.iter().all(|key| state.contains_key(*key))
}

/// `[i.item() for i in state['upscale.MetaUpsample']]`, unpacked into seven
/// names, for the loaders that then index a list with them.
pub fn meta_items(meta: &Tensor) -> Result<[i64; 7]> {
    if meta.rank() == 0 || meta.dims()[0] != 7 || meta.elem_count() != 7 {
        return Err(unsupported(
            "upscale.MetaUpsample does not hold seven values",
        ));
    }
    // Resselt indexes a list with these values, so floating-point metadata fails there.
    if matches!(
        meta.dtype(),
        DType::F16 | DType::BF16 | DType::F32 | DType::F64
    ) {
        return Err(unsupported("list indices must be integers, not float"));
    }
    meta.flatten_all()?
        .to_dtype(DType::I64)?
        .to_vec1::<i64>()?
        .try_into()
        .map_err(|_| unsupported("upscale.MetaUpsample does not hold seven values"))
}

/// The `UniUpsample` variants store their arguments with
/// `torch.tensor([...], dtype=torch.uint8)`, which fails above 255.
pub fn uint8_buffer(values: &[usize]) -> Result<()> {
    if values.iter().any(|&value| value > 255) {
        return Err(unsupported(
            "MetaUpsample value cannot be converted to type uint8 without overflow",
        ));
    }
    Ok(())
}

/// `resselt.utilities.DySample`.
#[derive(Debug)]
pub struct DySample {
    pub scale: usize,
    pub groups: usize,
    pub end_convolution: bool,
    pub end_conv: Option<Conv2d>,
    pub offset: Conv2d,
    pub scope: Conv2d,
    pub init_pos: Tensor,
}

impl DySample {
    pub fn new(
        in_channels: usize,
        out_ch: usize,
        scale: usize,
        groups: usize,
        end_convolution: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        if in_channels < groups || !in_channels.is_multiple_of(groups) {
            return Err(unsupported("Incorrect in_channels and groups values."));
        }
        let out_channels = 2 * groups * scale * scale;
        let cfg = Conv2dConfig::default();
        let end_conv = if end_convolution {
            Some(conv2d(in_channels, out_ch, 1, cfg, vb.pp("end_conv"))?)
        } else {
            None
        };
        Ok(Self {
            scale,
            groups,
            end_convolution,
            end_conv,
            offset: conv2d(in_channels, out_channels, 1, cfg, vb.pp("offset"))?,
            scope: conv2d_no_bias(in_channels, out_channels, 1, cfg, vb.pp("scope"))?,
            init_pos: vb.get((1, out_channels, 1, 1), "init_pos")?,
        })
    }
}
