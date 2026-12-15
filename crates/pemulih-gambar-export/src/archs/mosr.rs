//! Resselt's MoSR: `archs/mosr/__init__.py` (detection and the config read
//! from tensor shapes) and `archs/mosr/arch.py` (the module tree).

use candle_core::Tensor;
use candle_nn::{Conv2dConfig, VarBuilder};

use crate::Result;
use crate::archs::{DySample, has_all};
use crate::checkpoint::State;
use crate::torch::{
    Conv2d, StateDict, conv2d, dysample_scale, floordiv, padding, pixelshuffle_scale, truediv,
};

pub fn detect(state: &State) -> bool {
    has_all(
        state,
        &[
            "gblocks.0.weight",
            "gblocks.0.bias",
            "gblocks.1.norm.weight",
            "gblocks.1.norm.bias",
            "gblocks.1.fc1.weight",
            "gblocks.1.fc1.bias",
            "gblocks.1.conv.weight",
            "gblocks.1.conv.bias",
            "gblocks.1.fc2.weight",
            "gblocks.1.fc2.bias",
        ],
    )
}

/// `MoSRArch.load`: read the constructor arguments from tensor shapes and
/// build the model from the checkpoint.
pub fn load(sd: &StateDict) -> Result<MoSR> {
    let n_block = sd.seq_len("gblocks") as isize - 6;
    let in_ch = sd.dim("gblocks.0.weight", 1)?;
    let dim = sd.dim("gblocks.0.weight", 0)?;
    let fc1 = "gblocks.1.fc1.weight";
    let expansion_ratio = truediv(sd.dim(fc1, 0)?, sd.dim(fc1, 1)?)? / 2.0;
    let conv_ratio = truediv(sd.dim("gblocks.1.conv.weight", 0)?, dim)?;
    let kernel_size = sd.dim("gblocks.1.conv.weight", 2)?;
    let (upsampler, out_ch, upscale) = if sd.contains("upsampler.init_pos") {
        let out_ch = sd.dim("upsampler.end_conv.weight", 0)?;
        let upscale = dysample_scale(sd.dim("upsampler.offset.weight", 0)?);
        (Upsampling::Dys, out_ch, upscale)
    } else if sd.contains("upsampler.in_to_k.weight") {
        let upscale = floordiv(sd.dim("upsampler.in_to_k.weight", 0)? / 8, in_ch)?.isqrt();
        (Upsampling::Gps, in_ch, upscale)
    } else {
        let upscale = pixelshuffle_scale(sd.dim("upsampler.0.weight", 0)?, in_ch)?;
        (Upsampling::Ps, in_ch, upscale)
    };
    let args = Args {
        in_ch,
        out_ch,
        upscale,
        // `range(n_block)` of a negative count is empty.
        n_block: n_block.max(0) as usize,
        dim,
        upsampler,
        kernel_size,
        expansion_ratio,
        conv_ratio,
    };
    MoSR::new(args, sd.vb())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Upsampling {
    Ps,
    Dys,
    Gps,
}

/// The arguments of `mosr.__init__`.
#[derive(Debug, Clone, Copy)]
pub struct Args {
    pub in_ch: usize,
    pub out_ch: usize,
    pub upscale: usize,
    pub n_block: usize,
    pub dim: usize,
    pub upsampler: Upsampling,
    pub kernel_size: usize,
    pub expansion_ratio: f64,
    pub conv_ratio: f64,
}

/// `GPS`: geo-ensemble pixel shuffle.
#[derive(Debug)]
pub struct Gps {
    pub in_to_k: Conv2d,
    pub ps: usize,
}

impl Gps {
    fn new(dim: usize, scale: usize, out_ch: usize, vb: VarBuilder) -> Result<Self> {
        let kernel_size = 3;
        let out = scale * scale * out_ch * 8;
        Ok(Self {
            in_to_k: conv2d(
                dim,
                out,
                kernel_size,
                padding(kernel_size / 2),
                vb.pp("in_to_k"),
            )?,
            ps: scale,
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

/// `ConvBlock`: `block` is `Sequential(conv, Mish, conv, Mish)`.
#[derive(Debug)]
pub struct ConvBlock {
    pub block: [Layer; 4],
    pub conv11: Conv2d,
}

impl ConvBlock {
    fn new(in_channel: usize, out_channel: usize, vb: VarBuilder) -> Result<Self> {
        let block = vb.pp("block");
        Ok(Self {
            block: [
                Layer::Conv2d(conv2d(in_channel, out_channel, 3, padding(1), block.pp(0))?),
                Layer::Mish,
                Layer::Conv2d(conv2d(
                    out_channel,
                    out_channel,
                    3,
                    padding(1),
                    block.pp(2),
                )?),
                Layer::Mish,
            ],
            conv11: conv2d(in_channel, out_channel, 1, padding(0), vb.pp("conv11"))?,
        })
    }
}

#[derive(Debug)]
pub struct GatedCNNBlock {
    pub norm: LayerNorm,
    pub fc1: Conv2d,
    pub act: Layer,
    /// Python ints; the middle one is negative when `conv_ratio` exceeds the expansion.
    pub split_indices: [i64; 3],
    pub conv: Conv2d,
    pub fc2: Conv2d,
}

impl GatedCNNBlock {
    fn new(
        dim: usize,
        expansion_ratio: f64,
        conv_ratio: f64,
        kernel_size: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        // Python's int() truncates toward zero.
        let hidden = (expansion_ratio * dim as f64) as usize;
        let conv_channels = (conv_ratio * dim as f64) as usize;
        let depthwise = Conv2dConfig {
            padding: kernel_size / 2,
            groups: conv_channels,
            ..Default::default()
        };
        Ok(Self {
            norm: LayerNorm::new(dim, vb.pp("norm"))?,
            fc1: conv2d(dim, hidden * 2, 3, padding(1), vb.pp("fc1"))?,
            act: Layer::Mish,
            split_indices: [
                hidden as i64,
                hidden as i64 - conv_channels as i64,
                conv_channels as i64,
            ],
            conv: conv2d(
                conv_channels,
                conv_channels,
                kernel_size,
                depthwise,
                vb.pp("conv"),
            )?,
            fc2: conv2d(hidden, dim, 3, padding(1), vb.pp("fc2"))?,
        })
    }
}

/// A child of an `nn.Sequential`.
#[derive(Debug)]
pub enum Layer {
    Conv2d(Conv2d),
    Mish,
    PixelShuffle(usize),
    GatedCNNBlock(Box<GatedCNNBlock>),
}

#[derive(Debug)]
pub enum Upsampler {
    /// `Sequential(conv, PixelShuffle)`.
    Sequential([Layer; 2]),
    DySample(DySample),
    Gps(Gps),
}

/// `mosr`: Mamba Out Super-Resolution.
#[derive(Debug)]
pub struct MoSR {
    pub gblocks: Vec<Layer>,
    pub shortcut: ConvBlock,
    pub upsampler: Upsampler,
}

impl MoSR {
    pub fn new(a: Args, vb: VarBuilder) -> Result<Self> {
        let out_ch = if a.upsampler == Upsampling::Ps {
            a.in_ch
        } else {
            a.out_ch
        };
        let dim = a.dim;
        let g = vb.pp("gblocks");
        let mut gblocks = vec![Layer::Conv2d(conv2d(a.in_ch, dim, 3, padding(1), g.pp(0))?)];
        for i in 1..=a.n_block {
            let block =
                GatedCNNBlock::new(dim, a.expansion_ratio, a.conv_ratio, a.kernel_size, g.pp(i))?;
            gblocks.push(Layer::GatedCNNBlock(Box::new(block)));
        }
        let tail = a.n_block + 1;
        gblocks.extend([
            Layer::Conv2d(conv2d(dim, dim * 2, 3, padding(1), g.pp(tail))?),
            Layer::Mish,
            Layer::Conv2d(conv2d(dim * 2, dim, 3, padding(1), g.pp(tail + 2))?),
            Layer::Mish,
            Layer::Conv2d(conv2d(dim, dim, 1, padding(0), g.pp(tail + 4))?),
        ]);

        let shortcut = ConvBlock::new(a.in_ch, dim, vb.pp("shortcut"))?;
        let up = vb.pp("upsampler");
        let upsampler = match a.upsampler {
            Upsampling::Ps => {
                let out = out_ch * a.upscale * a.upscale;
                Upsampler::Sequential([
                    Layer::Conv2d(conv2d(dim, out, 3, padding(1), up.pp(0))?),
                    Layer::PixelShuffle(a.upscale),
                ])
            }
            Upsampling::Dys => {
                Upsampler::DySample(DySample::new(dim, out_ch, a.upscale, 4, true, up)?)
            }
            Upsampling::Gps => Upsampler::Gps(Gps::new(dim, a.upscale, out_ch, up)?),
        };
        Ok(Self {
            gblocks,
            shortcut,
            upsampler,
        })
    }
}
