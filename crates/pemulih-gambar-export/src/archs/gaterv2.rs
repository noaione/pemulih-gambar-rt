//! Resselt's GateRV2: `archs/gaterv2/__init__.py` (detection and the config
//! read from tensor shapes) and `archs/gaterv2/arch.py` (the module tree).

use candle_core::Tensor;
use candle_nn::{Conv2dConfig, VarBuilder};

use crate::archs::has_all;
use crate::checkpoint::State;
use crate::torch::{Conv2d, StateDict, conv2d, conv2d_no_bias, padding};
use crate::{Result, unsupported};

pub fn detect(state: &State) -> bool {
    has_all(
        state,
        &[
            "in_to_dim.weight",
            "in_to_dim.bias",
            "encode.0.gated.0.gamma0",
            "encode.0.gated.0.gamma1",
            "encode.0.gated.0.local.0.scale",
            "encode.0.gated.0.local.0.offset",
            "encode.0.gated.0.local.1.weight",
            "encode.0.gated.0.local.1.bias",
            "encode.0.gated.0.local.2.weight",
            "encode.0.gated.0.local.2.bias",
            "encode.0.gated.0.sca.1.weight",
            "encode.0.gated.0.sca.1.bias",
            "encode.0.gated.0.glob.norm.scale",
            "encode.0.gated.0.glob.norm.offset",
            "encode.0.gated.0.glob.fc1.weight",
            "encode.0.gated.0.glob.fc1.bias",
            "encode.0.gated.0.glob.token_mix.dwconv_hw.weight",
            "encode.0.gated.0.glob.token_mix.dwconv_hw.bias",
            "encode.0.gated.0.glob.token_mix.dwconv_w.weight",
            "encode.0.gated.0.glob.token_mix.dwconv_w.bias",
            "encode.0.gated.0.glob.token_mix.dwconv_h.weight",
            "encode.0.gated.0.glob.token_mix.dwconv_h.bias",
            "encode.0.gated.0.glob.fc2.weight",
            "encode.0.gated.0.glob.fc2.bias",
            "encode.0.scale.0.weight",
            "encode.1.gated.0.gamma0",
            "encode.1.gated.0.gamma1",
            "encode.1.gated.0.local.0.scale",
            "encode.1.gated.0.local.0.offset",
            "encode.1.gated.0.local.1.weight",
            "encode.1.gated.0.local.1.bias",
            "encode.1.gated.0.local.2.weight",
            "encode.1.gated.0.local.2.bias",
            "encode.1.gated.0.sca.1.weight",
            "encode.1.gated.0.sca.1.bias",
            "encode.1.gated.0.glob.norm.scale",
            "encode.1.gated.0.glob.norm.offset",
            "encode.1.gated.0.glob.fc1.weight",
            "encode.1.gated.0.glob.fc1.bias",
            "encode.1.gated.0.glob.token_mix.dwconv_hw.weight",
            "encode.1.gated.0.glob.token_mix.dwconv_hw.bias",
            "encode.1.gated.0.glob.token_mix.dwconv_w.weight",
            "encode.1.gated.0.glob.token_mix.dwconv_w.bias",
            "encode.1.gated.0.glob.token_mix.dwconv_h.weight",
            "encode.1.gated.0.glob.token_mix.dwconv_h.bias",
            "encode.1.gated.0.glob.fc2.weight",
            "encode.1.gated.0.glob.fc2.bias",
            "encode.1.scale.0.weight",
            "latent.0.norm.scale",
            "latent.0.norm.offset",
            "latent.0.fc1.weight",
            "latent.0.fc1.bias",
            "latent.0.token_mix.query_conv.weight",
            "latent.0.token_mix.query_conv.bias",
            "latent.0.token_mix.key_conv.weight",
            "latent.0.token_mix.key_conv.bias",
            "latent.0.token_mix.value_conv.weight",
            "latent.0.token_mix.value_conv.bias",
            "latent.0.fc2.weight",
            "latent.0.fc2.bias",
            "decode.0.scale.0.weight",
            "decode.0.gated.0.gamma0",
            "decode.0.gated.0.gamma1",
            "decode.0.gated.0.local.0.scale",
            "decode.0.gated.0.local.0.offset",
            "decode.0.gated.0.local.1.weight",
            "decode.0.gated.0.local.1.bias",
            "decode.0.gated.0.local.2.weight",
            "decode.0.gated.0.local.2.bias",
            "decode.0.gated.0.sca.1.weight",
            "decode.0.gated.0.sca.1.bias",
            "decode.0.gated.0.glob.norm.scale",
            "decode.0.gated.0.glob.norm.offset",
            "decode.0.gated.0.glob.fc1.weight",
            "decode.0.gated.0.glob.fc1.bias",
            "decode.0.gated.0.glob.token_mix.dwconv_hw.weight",
            "decode.0.gated.0.glob.token_mix.dwconv_hw.bias",
            "decode.0.gated.0.glob.token_mix.dwconv_w.weight",
            "decode.0.gated.0.glob.token_mix.dwconv_w.bias",
            "decode.0.gated.0.glob.token_mix.dwconv_h.weight",
            "decode.0.gated.0.glob.token_mix.dwconv_h.bias",
            "decode.0.gated.0.glob.fc2.weight",
            "decode.0.gated.0.glob.fc2.bias",
            "decode.0.shor.weight",
            "decode.0.shor.bias",
            "decode.1.scale.0.weight",
            "decode.1.gated.0.gamma0",
            "decode.1.gated.0.gamma1",
            "decode.1.gated.0.local.0.scale",
            "decode.1.gated.0.local.0.offset",
            "decode.1.gated.0.local.1.weight",
            "decode.1.gated.0.local.1.bias",
            "decode.1.gated.0.local.2.weight",
            "decode.1.gated.0.local.2.bias",
            "decode.1.gated.0.sca.1.weight",
            "decode.1.gated.0.sca.1.bias",
            "decode.1.gated.0.glob.norm.scale",
            "decode.1.gated.0.glob.norm.offset",
            "decode.1.gated.0.glob.fc1.weight",
            "decode.1.gated.0.glob.fc1.bias",
            "decode.1.gated.0.glob.token_mix.dwconv_hw.weight",
            "decode.1.gated.0.glob.token_mix.dwconv_hw.bias",
            "decode.1.gated.0.glob.token_mix.dwconv_w.weight",
            "decode.1.gated.0.glob.token_mix.dwconv_w.bias",
            "decode.1.gated.0.glob.token_mix.dwconv_h.weight",
            "decode.1.gated.0.glob.token_mix.dwconv_h.bias",
            "decode.1.gated.0.glob.fc2.weight",
            "decode.1.gated.0.glob.fc2.bias",
            "decode.1.shor.weight",
            "decode.1.shor.bias",
        ],
    )
}

/// `GateRV2Arch.load`: read the constructor arguments from tensor shapes and
/// build the model from the checkpoint.
pub fn load(sd: &StateDict) -> Result<GateRV2> {
    let &[dim, in_ch, ..] = sd.shape("in_to_dim.weight")? else {
        return Err(unsupported("Unexpected in_to_dim.weight shape"));
    };
    let enc_blocks: Vec<usize> = (0..sd.seq_len("encode"))
        .map(|i| sd.seq_len(&format!("encode.{i}.gated")))
        .collect();
    let latent = sd.seq_len("latent");
    let dec_blocks: Vec<usize> = (0..sd.seq_len("decode"))
        .map(|i| sd.seq_len(&format!("decode.{i}.gated")))
        .collect();
    // Resselt reads `to_img.MetaUpsample`, which no model has, and builds a
    // `scale != 1` model whose `dim_to_in` is not a convolution; either way
    // there is no model for the native kernel.
    if sd.contains("upsample.MetaUpsample") {
        return Err(unsupported("GateRV2 with an upsampler is not supported"));
    }
    GateRV2::new(in_ch, dim, &enc_blocks, &dec_blocks, latent, sd.vb())
}

/// `dim * 2**power`.
fn scaled(dim: usize, power: usize) -> Result<usize> {
    u32::try_from(power)
        .ok()
        .and_then(|power| 2usize.checked_pow(power))
        .and_then(|factor| dim.checked_mul(factor))
        .ok_or_else(|| unsupported("GateRV2 has too many levels"))
}

/// A child of an `nn.Sequential`.
#[derive(Debug)]
pub enum Layer {
    Conv2d(Conv2d),
    RMSNorm(RMSNorm),
    Mish,
    SimpleGate,
    AdaptiveAvgPool2d(usize),
    PixelShuffle(usize),
    PixelUnshuffle(usize),
}

/// `RMSNorm`: channels-first, with a scale and an offset.
#[derive(Debug)]
pub struct RMSNorm {
    pub eps: f64,
    pub scale: Tensor,
    pub offset: Tensor,
}

impl RMSNorm {
    fn new(dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            eps: 1e-6,
            scale: vb.get(dim, "scale")?,
            offset: vb.get(dim, "offset")?,
        })
    }
}

/// `InceptionDWConv2d`: depthwise convolutions over three channel branches.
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
        // `int(in_channels * 0.125)`
        let gc = in_channels / 8;
        let depthwise = Conv2dConfig {
            groups: gc,
            ..Default::default()
        };
        Ok(Self {
            dwconv_hw: Conv2d::new(
                gc,
                gc,
                [square; 2],
                [square / 2; 2],
                depthwise,
                true,
                vb.pp("dwconv_hw"),
            )?,
            dwconv_w: Conv2d::new(
                gc,
                gc,
                [1, band],
                [0, band / 2],
                depthwise,
                true,
                vb.pp("dwconv_w"),
            )?,
            dwconv_h: Conv2d::new(
                gc,
                gc,
                [band, 1],
                [band / 2, 0],
                depthwise,
                true,
                vb.pp("dwconv_h"),
            )?,
            split_indexes: [in_channels - 3 * gc, gc, gc, gc],
        })
    }
}

/// `Attention`: linear attention with query and key channels reduced by `scale`.
#[derive(Debug)]
pub struct Attention {
    pub eps: f64,
    pub query_conv: Conv2d,
    pub key_conv: Conv2d,
    pub value_conv: Conv2d,
}

impl Attention {
    fn new(in_places: usize, scale: usize, vb: VarBuilder) -> Result<Self> {
        let cfg = Conv2dConfig::default();
        let reduced = crate::torch::floordiv(in_places, scale)?;
        Ok(Self {
            eps: 1e-6,
            query_conv: conv2d(in_places, reduced, 1, cfg, vb.pp("query_conv"))?,
            key_conv: conv2d(in_places, reduced, 1, cfg, vb.pp("key_conv"))?,
            value_conv: conv2d(in_places, in_places, 1, cfg, vb.pp("value_conv"))?,
        })
    }
}

#[derive(Debug)]
pub enum TokenMix {
    Attention(Attention),
    InceptionDWConv2d(InceptionDWConv2d),
}

/// `GatedCNNBlock`: the modernized MambaOut unit.
#[derive(Debug)]
pub struct GatedCNNBlock {
    pub norm: RMSNorm,
    pub fc1: Conv2d,
    pub act: Layer,
    /// Python ints; the middle one is negative when `conv_ratio` exceeds the expansion.
    pub split_indices: [i64; 3],
    pub token_mix: TokenMix,
    pub fc2: Conv2d,
}

impl GatedCNNBlock {
    fn new(
        dim: usize,
        expansion_ratio: f64,
        conv_ratio: f64,
        att: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let cfg = Conv2dConfig::default();
        // Python's int() truncates toward zero.
        let hidden = (expansion_ratio * dim as f64) as usize;
        let conv_channels = (conv_ratio * dim as f64) as usize;
        Ok(Self {
            norm: RMSNorm::new(dim, vb.pp("norm"))?,
            fc1: conv2d(dim, hidden * 2, 1, cfg, vb.pp("fc1"))?,
            act: Layer::Mish,
            split_indices: [
                hidden as i64,
                hidden as i64 - conv_channels as i64,
                conv_channels as i64,
            ],
            token_mix: if att {
                TokenMix::Attention(Attention::new(conv_channels, 16, vb.pp("token_mix"))?)
            } else {
                TokenMix::InceptionDWConv2d(InceptionDWConv2d::new(dim, vb.pp("token_mix"))?)
            },
            fc2: conv2d(hidden, dim, 1, cfg, vb.pp("fc2"))?,
        })
    }
}

/// `MetaGated`: local gating, simplified channel attention, and a global block.
#[derive(Debug)]
pub struct MetaGated {
    /// `Sequential(RMSNorm, Conv2d, Conv2d, SimpleGate)`.
    pub local: [Layer; 4],
    /// `Sequential(AdaptiveAvgPool2d, Conv2d)`.
    pub sca: [Layer; 2],
    pub glob: GatedCNNBlock,
    pub gamma0: Tensor,
    pub gamma1: Tensor,
}

impl MetaGated {
    fn new(dim: usize, vb: VarBuilder) -> Result<Self> {
        let hidden = dim * 2;
        let (local, sca) = (vb.pp("local"), vb.pp("sca"));
        let grouped = Conv2dConfig {
            groups: dim,
            ..padding(1)
        };
        Ok(Self {
            local: [
                Layer::RMSNorm(RMSNorm::new(dim, local.pp(0))?),
                Layer::Conv2d(conv2d(
                    dim,
                    hidden,
                    1,
                    Conv2dConfig::default(),
                    local.pp(1),
                )?),
                Layer::Conv2d(conv2d(hidden, hidden, 3, grouped, local.pp(2))?),
                Layer::SimpleGate,
            ],
            sca: [
                Layer::AdaptiveAvgPool2d(1),
                Layer::Conv2d(conv2d(dim, dim, 1, Conv2dConfig::default(), sca.pp(1))?),
            ],
            glob: GatedCNNBlock::new(dim, 1.5, 1.0, false, vb.pp("glob"))?,
            gamma0: vb.get((1, dim, 1, 1), "gamma0")?,
            gamma1: vb.get((1, dim, 1, 1), "gamma1")?,
        })
    }
}

/// `Block`: a stage of `MetaGated` blocks with a `Down` or `Upsample` scaler.
#[derive(Debug)]
pub enum Block {
    Down {
        gated: Vec<MetaGated>,
        /// `Down`: `Sequential(Conv2d, PixelUnshuffle)`.
        scale: [Layer; 2],
    },
    Up {
        /// `Upsample`: `Sequential(Conv2d, PixelShuffle)`.
        scale: [Layer; 2],
        gated: Vec<MetaGated>,
        shor: Conv2d,
    },
}

impl Block {
    fn down(dim: usize, num_gated: usize, vb: VarBuilder) -> Result<Self> {
        let gated = vb.pp("gated");
        let scale = vb.pp("scale");
        Ok(Self::Down {
            gated: (0..num_gated)
                .map(|i| MetaGated::new(dim, gated.pp(i)))
                .collect::<Result<_>>()?,
            scale: [
                Layer::Conv2d(conv2d_no_bias(dim, dim / 2, 3, padding(1), scale.pp(0))?),
                Layer::PixelUnshuffle(2),
            ],
        })
    }

    fn up(dim: usize, num_gated: usize, vb: VarBuilder) -> Result<Self> {
        let gated = vb.pp("gated");
        let scale = vb.pp("scale");
        Ok(Self::Up {
            scale: [
                Layer::Conv2d(conv2d_no_bias(dim, dim * 2, 3, padding(1), scale.pp(0))?),
                Layer::PixelShuffle(2),
            ],
            gated: (0..num_gated)
                .map(|i| MetaGated::new(dim / 2, gated.pp(i)))
                .collect::<Result<_>>()?,
            shor: conv2d(dim, dim / 2, 1, Conv2dConfig::default(), vb.pp("shor"))?,
        })
    }

    pub fn gated(&self) -> &[MetaGated] {
        match self {
            Self::Down { gated, .. } | Self::Up { gated, .. } => gated,
        }
    }

    pub fn scale(&self) -> &[Layer; 2] {
        match self {
            Self::Down { scale, .. } | Self::Up { scale, .. } => scale,
        }
    }
}

/// `GateRV2` with `scale == 1`: the only model whose `dim_to_in` is a convolution.
#[derive(Debug)]
pub struct GateRV2 {
    pub in_to_dim: Conv2d,
    pub encode: Vec<Block>,
    pub latent: Vec<GatedCNNBlock>,
    pub decode: Vec<Block>,
    pub pad: usize,
    pub dim_to_in: Conv2d,
}

impl GateRV2 {
    pub fn new(
        in_ch: usize,
        dim: usize,
        enc_blocks: &[usize],
        dec_blocks: &[usize],
        num_latent: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let encode = vb.pp("encode");
        let latent = vb.pp("latent");
        let decode = vb.pp("decode");
        let latent_dim = scaled(dim, enc_blocks.len())?;
        Ok(Self {
            in_to_dim: conv2d(in_ch, dim, 3, padding(1), vb.pp("in_to_dim"))?,
            encode: enc_blocks
                .iter()
                .enumerate()
                .map(|(i, &blocks)| Block::down(scaled(dim, i)?, blocks, encode.pp(i)))
                .collect::<Result<_>>()?,
            latent: (0..num_latent)
                .map(|i| GatedCNNBlock::new(latent_dim, 1.5, 1.0, true, latent.pp(i)))
                .collect::<Result<_>>()?,
            decode: dec_blocks
                .iter()
                .enumerate()
                .map(|(i, &blocks)| {
                    let up = scaled(dim, dec_blocks.len() - i)?;
                    Block::up(up, blocks, decode.pp(i))
                })
                .collect::<Result<_>>()?,
            pad: scaled(1, enc_blocks.len())?,
            dim_to_in: conv2d(dim, in_ch, 3, padding(1), vb.pp("dim_to_in"))?,
        })
    }
}
