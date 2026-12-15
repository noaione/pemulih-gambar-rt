//! Resselt's MoESR: `archs/moesr/__init__.py` (detection and the config read
//! from tensor shapes and the `MetaUpsample` buffer) and `archs/moesr/arch.py`
//! (the module tree).

use candle_core::{DType, Tensor};
use candle_nn::{Conv2dConfig, VarBuilder};

use crate::Result;
use crate::archs::{DySample, has_all, uint8_buffer};
use crate::checkpoint::State;
use crate::torch::{Conv2d, StateDict, conv2d, padding, truediv};
use crate::unsupported;

pub fn detect(state: &State) -> bool {
    has_all(
        state,
        &[
            "in_to_dim.weight",
            "in_to_dim.bias",
            "blocks.0.blocks.0.gamma",
            "blocks.0.blocks.0.norm.weight",
            "blocks.0.blocks.0.norm.bias",
            "blocks.0.blocks.0.fc1.weight",
            "blocks.0.blocks.0.fc1.bias",
            "blocks.0.blocks.0.conv.dwconv_hw.weight",
            "blocks.0.blocks.0.conv.dwconv_hw.bias",
            "blocks.0.blocks.0.conv.dwconv_w.weight",
            "blocks.0.blocks.0.conv.dwconv_w.bias",
            "blocks.0.blocks.0.conv.dwconv_h.weight",
            "blocks.0.blocks.0.conv.dwconv_h.bias",
            "blocks.0.blocks.0.fc2.weight",
            "blocks.0.blocks.0.fc2.bias",
            "upscale.MetaUpsample",
        ],
    )
}

/// `SampleMods`, in the order that indexes `MetaUpsample`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleMods {
    Conv,
    PixelShuffleDirect,
    PixelShuffle,
    NearestConv,
    DySample,
}

impl SampleMods {
    const ALL: [Self; 5] = [
        Self::Conv,
        Self::PixelShuffleDirect,
        Self::PixelShuffle,
        Self::NearestConv,
        Self::DySample,
    ];

    /// `upsample[index]`, with Python's negative indexing.
    fn at(index: i64) -> Result<Self> {
        let wrapped = if index < 0 { index + 5 } else { index };
        usize::try_from(wrapped)
            .ok()
            .and_then(|i| Self::ALL.get(i).copied())
            .ok_or_else(|| unsupported(format!("MetaUpsample method index {index} is invalid")))
    }
}

/// Python's `int(value)` of a number read from a tensor.
fn py_int(value: f64) -> Result<i64> {
    if !value.is_finite() {
        return Err(unsupported(format!("MetaUpsample holds {value}")));
    }
    Ok(value.trunc() as i64)
}

/// A `MetaUpsample` size. Anything above `u16::MAX` cannot match a checkpoint
/// tensor either, so it is rejected before it can overflow a shape.
fn size(value: f64) -> Result<usize> {
    usize::try_from(py_int(value)?)
        .ok()
        .filter(|v| *v <= u16::MAX as usize)
        .ok_or_else(|| unsupported(format!("MetaUpsample holds the invalid size {value}")))
}

/// `MoESRArch.load`: read the constructor arguments from tensor shapes and
/// the `MetaUpsample` buffer, and build the model from the checkpoint.
pub fn load(sd: &StateDict) -> Result<MoESR> {
    let (dim, in_ch) = (
        sd.dim("in_to_dim.weight", 0)?,
        sd.dim("in_to_dim.weight", 1)?,
    );
    let n_blocks = sd.seq_len("blocks");
    let n_block = sd.seq_len("blocks.0.blocks");
    let fc1 = "blocks.0.blocks.0.fc1.weight";
    let expansion_factor = truediv(sd.dim(fc1, 0)?, sd.dim(fc1, 1)?)? / 2.0;
    let msg = "blocks.0.msg.gated.0.fc1.weight";
    let expansion_msg = truediv(sd.dim(msg, 0)?, sd.dim(msg, 1)?)? / 2.0;
    // `_, index, scale, _, out_ch, upsample_dim, _ = state[...]`
    let meta = sd.tensor("upscale.MetaUpsample")?;
    if meta.dims() != [7] {
        return Err(unsupported(
            "MetaUpsample does not unpack into seven values",
        ));
    }
    let meta = meta.to_dtype(DType::F64)?.to_vec1::<f64>()?;
    let args = Args {
        in_ch,
        out_ch: size(meta[4])?,
        scale: size(meta[2])?,
        dim,
        n_blocks,
        n_block,
        expansion_factor,
        expansion_msg,
        upsampler: SampleMods::at(py_int(meta[1])?)?,
        upsample_dim: size(meta[5])?,
    };
    MoESR::new(args, sd.vb())
}

/// The arguments of `MoESR.__init__`.
#[derive(Debug, Clone, Copy)]
pub struct Args {
    pub in_ch: usize,
    pub out_ch: usize,
    pub scale: usize,
    pub dim: usize,
    pub n_blocks: usize,
    pub n_block: usize,
    pub expansion_factor: f64,
    pub expansion_msg: f64,
    pub upsampler: SampleMods,
    pub upsample_dim: usize,
}

/// A child of an `nn.Sequential` other than a gated block.
#[derive(Debug)]
pub enum Layer {
    Conv2d(Conv2d),
    Mish,
    LeakyReLU(f64),
    PixelShuffle(usize),
    PixelUnshuffle(usize),
    /// `nn.Upsample(scale_factor=..)`, nearest.
    Upsample(usize),
    DySample(Box<DySample>),
}

fn conv3(layers: &mut Vec<Layer>, in_dim: usize, out_dim: usize, vb: &VarBuilder) -> Result<()> {
    let conv = conv2d(in_dim, out_dim, 3, padding(1), vb.pp(layers.len()))?;
    layers.push(Layer::Conv2d(conv));
    Ok(())
}

/// `UniUpsample`: a `Sequential` that also holds the `MetaUpsample` buffer.
#[derive(Debug)]
pub struct UniUpsample {
    pub layers: Vec<Layer>,
    pub meta_upsample: Tensor,
}

impl UniUpsample {
    pub fn new(
        upsample: SampleMods,
        scale: usize,
        in_dim: usize,
        out_dim: usize,
        mid_dim: usize,
        group: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let mut m = Vec::new();
        let pow2 = scale & scale.wrapping_sub(1) == 0;
        // `int(math.log2(scale))` for a power of two.
        let log2 = || {
            if scale == 0 {
                Err(unsupported("math domain error"))
            } else {
                Ok(scale.trailing_zeros())
            }
        };
        let bad_scale = || {
            unsupported(format!(
                "scale {scale} is not supported. Supported scales: 2^n and 3."
            ))
        };
        if scale == 1 || upsample == SampleMods::Conv {
            conv3(&mut m, in_dim, out_dim, &vb)?;
        } else {
            match upsample {
                SampleMods::Conv => unreachable!("handled above"),
                SampleMods::PixelShuffleDirect => {
                    conv3(&mut m, in_dim, out_dim * scale * scale, &vb)?;
                    m.push(Layer::PixelShuffle(scale));
                }
                SampleMods::PixelShuffle => {
                    conv3(&mut m, in_dim, mid_dim, &vb)?;
                    m.push(Layer::LeakyReLU(0.01));
                    if pow2 {
                        for _ in 0..log2()? {
                            conv3(&mut m, mid_dim, 4 * mid_dim, &vb)?;
                            m.push(Layer::PixelShuffle(2));
                        }
                    } else if scale == 3 {
                        conv3(&mut m, mid_dim, 9 * mid_dim, &vb)?;
                        m.push(Layer::PixelShuffle(3));
                    } else {
                        return Err(bad_scale());
                    }
                    conv3(&mut m, mid_dim, out_dim, &vb)?;
                }
                SampleMods::NearestConv => {
                    if pow2 {
                        for _ in 0..log2()? {
                            conv3(&mut m, in_dim, in_dim, &vb)?;
                            m.extend([Layer::Upsample(2), Layer::LeakyReLU(0.2)]);
                        }
                        conv3(&mut m, in_dim, in_dim, &vb)?;
                        m.push(Layer::LeakyReLU(0.2));
                    } else if scale == 3 {
                        conv3(&mut m, in_dim, in_dim, &vb)?;
                        m.extend([Layer::Upsample(3), Layer::LeakyReLU(0.2)]);
                        conv3(&mut m, in_dim, in_dim, &vb)?;
                        m.push(Layer::LeakyReLU(0.2));
                    } else {
                        return Err(bad_scale());
                    }
                    conv3(&mut m, in_dim, out_dim, &vb)?;
                }
                SampleMods::DySample => {
                    let dysample =
                        DySample::new(in_dim, out_dim, scale, group, true, vb.pp(m.len()))?;
                    m.push(Layer::DySample(Box::new(dysample)));
                }
            }
        }
        let index = SampleMods::ALL
            .iter()
            .position(|u| *u == upsample)
            .unwrap_or_default();
        uint8_buffer(&[1, index, scale, in_dim, out_dim, mid_dim, group])?;
        Ok(Self {
            layers: m,
            meta_upsample: vb.get(7, "MetaUpsample")?,
        })
    }
}

/// The channels-first `LayerNorm` of `arch.py` (not `nn.LayerNorm`).
#[derive(Debug)]
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f64,
}

impl LayerNorm {
    fn new(dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(dim, "weight")?,
            bias: vb.get(dim, "bias")?,
            eps: 1e-6,
        })
    }
}

/// `InceptionDWConv2d`, with its default kernels (3 and 11) and branch ratio.
#[derive(Debug)]
pub struct InceptionDWConv2d {
    pub dwconv_hw: Conv2d,
    pub dwconv_w: Conv2d,
    pub dwconv_h: Conv2d,
    pub split_indexes: [usize; 4],
}

impl InceptionDWConv2d {
    fn new(in_channels: usize, vb: VarBuilder) -> Result<Self> {
        let (square, band) = (3, 11);
        // int() of a float truncates.
        let gc = (in_channels as f64 * 0.125) as usize;
        let depthwise = Conv2dConfig {
            groups: gc,
            ..Default::default()
        };
        let conv = |kernel: [usize; 2], name: &str| {
            let pad = [kernel[0] / 2, kernel[1] / 2];
            Conv2d::new(gc, gc, kernel, pad, depthwise, true, vb.pp(name))
        };
        Ok(Self {
            dwconv_hw: conv([square; 2], "dwconv_hw")?,
            dwconv_w: conv([1, band], "dwconv_w")?,
            dwconv_h: conv([band, 1], "dwconv_h")?,
            split_indexes: [in_channels - 3 * gc, gc, gc, gc],
        })
    }
}

#[derive(Debug)]
pub struct GatedCNNBlock {
    pub norm: LayerNorm,
    pub fc1: Conv2d,
    pub act: Layer,
    /// Python ints; the middle one is negative when `hidden` is below `dim`.
    pub split_indices: [i64; 3],
    pub conv: InceptionDWConv2d,
    pub fc2: Conv2d,
    pub gamma: Tensor,
}

impl GatedCNNBlock {
    fn new(dim: usize, expansion_ratio: f64, vb: VarBuilder) -> Result<Self> {
        // int() of a float truncates; `conv_ratio` is 1.0.
        let hidden = (expansion_ratio * dim as f64) as usize;
        Ok(Self {
            norm: LayerNorm::new(dim, vb.pp("norm"))?,
            fc1: conv2d(dim, hidden * 2, 3, padding(1), vb.pp("fc1"))?,
            act: Layer::Mish,
            split_indices: [hidden as i64, hidden as i64 - dim as i64, dim as i64],
            conv: InceptionDWConv2d::new(dim, vb.pp("conv"))?,
            fc2: conv2d(hidden, dim, 3, padding(1), vb.pp("fc2"))?,
            gamma: vb.get((1, dim, 1, 1), "gamma")?,
        })
    }
}

/// `MSG`: the multiscale branch. `down` and `up` are `Sequential`s of three.
#[derive(Debug)]
pub struct Msg {
    pub down: [Layer; 3],
    pub gated: Vec<GatedCNNBlock>,
    pub up: [Layer; 3],
}

impl Msg {
    fn new(dim: usize, expansion_msg: f64, vb: VarBuilder) -> Result<Self> {
        let (down, gated, up) = (vb.pp("down"), vb.pp("gated"), vb.pp("up"));
        Ok(Self {
            down: [
                Layer::Conv2d(conv2d(dim, dim / 4, 3, padding(1), down.pp(0))?),
                Layer::PixelUnshuffle(2),
                Layer::LeakyReLU(0.1),
            ],
            gated: (0..3)
                .map(|i| GatedCNNBlock::new(dim, expansion_msg, gated.pp(i)))
                .collect::<Result<_>>()?,
            up: [
                Layer::Conv2d(conv2d(dim, dim * 4, 3, padding(1), up.pp(0))?),
                Layer::PixelShuffle(2),
                Layer::LeakyReLU(0.1),
            ],
        })
    }
}

#[derive(Debug)]
pub struct Blocks {
    pub blocks: Vec<GatedCNNBlock>,
    pub msg: Msg,
}

impl Blocks {
    fn new(
        dim: usize,
        blocks: usize,
        expansion_factor: f64,
        expansion_msg: f64,
        vb: VarBuilder,
    ) -> Result<Self> {
        let list = vb.pp("blocks");
        Ok(Self {
            blocks: (0..blocks)
                .map(|i| GatedCNNBlock::new(dim, expansion_factor, list.pp(i)))
                .collect::<Result<_>>()?,
            msg: Msg::new(dim, expansion_msg, vb.pp("msg"))?,
        })
    }
}

/// `MoESR`: Mamba out Excitation Super-Resolution.
#[derive(Debug)]
pub struct MoESR {
    pub scale: usize,
    pub in_to_dim: Conv2d,
    pub blocks: Vec<Blocks>,
    pub upscale: UniUpsample,
}

impl MoESR {
    pub fn new(a: Args, vb: VarBuilder) -> Result<Self> {
        let scale = if a.upsampler == SampleMods::Conv {
            1
        } else {
            a.scale
        };
        let dim = a.dim;
        let list = vb.pp("blocks");
        Ok(Self {
            scale,
            in_to_dim: conv2d(a.in_ch, dim, 3, padding(1), vb.pp("in_to_dim"))?,
            blocks: (0..a.n_blocks)
                .map(|i| {
                    let (factor, msg) = (a.expansion_factor, a.expansion_msg);
                    Blocks::new(dim, a.n_block, factor, msg, list.pp(i))
                })
                .collect::<Result<_>>()?,
            upscale: UniUpsample::new(
                a.upsampler,
                scale,
                dim,
                a.out_ch,
                a.upsample_dim,
                4,
                vb.pp("upscale"),
            )?,
        })
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device};

    use super::*;

    fn layers(upsample: SampleMods, scale: usize) -> Result<usize> {
        let vb = VarBuilder::zeros(DType::F32, &Device::Cpu);
        Ok(UniUpsample::new(upsample, scale, 8, 3, 8, 4, vb)?
            .layers
            .len())
    }

    #[test]
    fn uni_upsample_layer_counts() {
        assert_eq!(layers(SampleMods::Conv, 4).ok(), Some(1));
        assert_eq!(layers(SampleMods::PixelShuffleDirect, 4).ok(), Some(2));
        assert_eq!(layers(SampleMods::PixelShuffle, 4).ok(), Some(7));
        assert_eq!(layers(SampleMods::NearestConv, 4).ok(), Some(9));
        assert_eq!(layers(SampleMods::DySample, 4).ok(), Some(1));
        // `scale == 1` is a plain convolution whatever the method.
        assert_eq!(layers(SampleMods::NearestConv, 1).ok(), Some(1));
        assert!(layers(SampleMods::PixelShuffle, 6).is_err());
        assert!(layers(SampleMods::NearestConv, 0).is_err());
    }

    #[test]
    fn meta_upsample_index_wraps_like_python() {
        assert_eq!(SampleMods::at(1).ok(), Some(SampleMods::PixelShuffleDirect));
        assert_eq!(SampleMods::at(-1).ok(), Some(SampleMods::DySample));
        assert!(SampleMods::at(5).is_err());
        assert!(SampleMods::at(-6).is_err());
        assert_eq!(py_int(1.9).ok(), Some(1));
        assert!(py_int(f64::NAN).is_err());
    }
}
