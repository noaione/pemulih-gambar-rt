//! Resselt's GateRV3: `archs/gaterv3/__init__.py` (detection and the config
//! read from tensor shapes) and `archs/gaterv3/arch.py` (the module tree).
//!
//! Only `scale == 1` is ported. A checkpoint with `dim_to_in.MetaUpsample`
//! (the `UniUpsampleV3` head) never exports: the Python packer rejects every
//! scale other than 1, and Resselt itself fails to load such a checkpoint at
//! scale 1, where `dim_to_in` has no `MetaUpsample` buffer to restore.

use candle_core::{DType, Device, Tensor};
use candle_nn::{Conv2dConfig, VarBuilder};

use crate::archs::has_all;
use crate::checkpoint::State;
use crate::torch::{Conv2d, StateDict, conv2d, conv2d_no_bias, padding};
use crate::{Result, unsupported};

/// The keys of a `MetaGated` block, below `gater_encode.0.gated.0` and `decode.0.gated.0`.
const GATED: [&str; 22] = [
    "gamma0",
    "gamma1",
    "local.0.scale",
    "local.0.offset",
    "local.1.weight",
    "local.1.bias",
    "local.2.weight",
    "local.2.bias",
    "sca.1.weight",
    "sca.1.bias",
    "glob.norm.scale",
    "glob.norm.offset",
    "glob.fc1.weight",
    "glob.fc1.bias",
    "glob.token_mix.dwconv_hw.weight",
    "glob.token_mix.dwconv_hw.bias",
    "glob.token_mix.dwconv_w.weight",
    "glob.token_mix.dwconv_w.bias",
    "glob.token_mix.dwconv_h.weight",
    "glob.token_mix.dwconv_h.bias",
    "glob.fc2.weight",
    "glob.fc2.bias",
];

const CONV3XC_WEIGHTS: [&str; 5] = [
    "sk.weight",
    "conv.0.weight",
    "conv.1.weight",
    "conv.2.weight",
    "eval_conv.weight",
];

pub fn detect(state: &State) -> bool {
    let mut keys: Vec<String> = [
        "in_to_dim.weight",
        "in_to_dim.bias",
        "gater_encode.0.scale.0.weight",
        "decode.0.scale.0.weight",
        "decode.0.shor.weight",
        "decode.0.shor.bias",
        "sisr_end_conv.sk.bias",
        "sisr_end_conv.conv.0.bias",
        "sisr_end_conv.conv.1.bias",
        "sisr_end_conv.conv.2.bias",
        "sisr_end_conv.eval_conv.bias",
        "sisr_cat_conv.weight",
        "sisr_cat_conv.bias",
    ]
    .map(String::from)
    .to_vec();
    for prefix in ["gater_encode.0.gated.0", "decode.0.gated.0"] {
        keys.extend(GATED.map(|suffix| format!("{prefix}.{suffix}")));
    }
    for prefix in ["span_block0", "span_n_b.0", "span_end"] {
        for conv in ["c1_r", "c2_r", "c3_r"] {
            keys.extend(CONV3XC_WEIGHTS.map(|suffix| format!("{prefix}.{conv}.{suffix}")));
        }
    }
    keys.extend(CONV3XC_WEIGHTS.map(|suffix| format!("sisr_end_conv.{suffix}")));
    has_all(
        state,
        &keys.iter().map(String::as_str).collect::<Vec<&str>>(),
    )
}

/// `GateRV3Arch.load`: read the constructor arguments from tensor shapes and
/// build the model from the checkpoint.
pub fn load(sd: &StateDict) -> Result<GateRV3> {
    let &[dim, in_ch, ..] = sd.shape("in_to_dim.weight")? else {
        return Err(unsupported("Invalid GateRV3 input convolution shape"));
    };
    let enc_blocks = (0..sd.seq_len("gater_encode"))
        .map(|i| sd.seq_len(&format!("gater_encode.{i}.gated")))
        .collect();
    let latent = sd.seq_len("latent");
    let dec_blocks = (0..sd.seq_len("decode"))
        .map(|i| sd.seq_len(&format!("decode.{i}.gated")))
        .collect();
    if sd.contains("dim_to_in.MetaUpsample") {
        return Err(unsupported(
            "GateRV3 export requires scale 1 without an upsampling head",
        ));
    }
    let args = Args {
        in_ch,
        dim,
        enc_blocks,
        dec_blocks,
        num_latent: latent,
        attention: sd.contains("latent.0.token_mix.qkv_dwconv.weight"),
        span_blocks: sd.seq_len("span_n_b"),
    };
    GateRV3::new(args, sd.vb())
}

/// `dim * 2**power`, failing instead of wrapping.
fn scaled(dim: usize, power: usize) -> Result<usize> {
    u32::try_from(power)
        .ok()
        .and_then(|power| 2usize.checked_pow(power))
        .and_then(|factor| dim.checked_mul(factor))
        .ok_or_else(|| unsupported("GateRV3 channel count is too large"))
}

/// The arguments of `GateRV3.__init__` that `load` reads from the checkpoint;
/// the rest are the constructor defaults at `scale=1`.
#[derive(Debug, Clone)]
pub struct Args {
    pub in_ch: usize,
    pub dim: usize,
    pub enc_blocks: Vec<usize>,
    pub dec_blocks: Vec<usize>,
    pub num_latent: usize,
    pub attention: bool,
    pub span_blocks: usize,
}

/// A child of an `nn.Sequential`.
#[derive(Debug)]
pub enum Layer {
    RMSNorm(RMSNorm),
    Conv2d(Conv2d),
    SimpleGate,
    AdaptiveAvgPool2d,
    PixelUnshuffle(usize),
    PixelShuffle(usize),
}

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

#[derive(Debug)]
pub struct Conv3XC {
    pub bias: bool,
    pub sk: Conv2d,
    pub conv: [Conv2d; 3],
    pub eval_conv: Conv2d,
}

impl Conv3XC {
    fn new(c_in: usize, c_out: usize, gain: usize, bias: bool, vb: VarBuilder) -> Result<Self> {
        let conv = vb.pp("conv");
        let one = |i: usize, o: usize, vb: VarBuilder| {
            Conv2d::new(i, o, [1, 1], [0, 0], Conv2dConfig::default(), bias, vb)
        };
        Ok(Self {
            bias,
            sk: one(c_in, c_out, vb.pp("sk"))?,
            conv: [
                one(c_in, c_in * gain, conv.pp(0))?,
                Conv2d::new(
                    c_in * gain,
                    c_out * gain,
                    [3, 3],
                    [0, 0],
                    Conv2dConfig::default(),
                    bias,
                    conv.pp(1),
                )?,
                one(c_out * gain, c_out, conv.pp(2))?,
            ],
            eval_conv: Conv2d::new(
                c_in,
                c_out,
                [3, 3],
                [1, 1],
                padding(1),
                bias,
                vb.pp("eval_conv"),
            )?,
        })
    }

    /// `update_params`, which `Module.eval()` runs: fuse the three
    /// convolutions and the skip into `eval_conv`, in float64.
    fn update_params(&mut self) -> Result<()> {
        let f64 = |tensor: &Tensor| tensor.to_dtype(DType::F64);
        let [w1, w2, w3] = [0, 1, 2].map(|i| f64(self.conv[i].weight()));
        let (w1, w2, w3) = (w1?, w2?, w3?);
        let (m, i) = (w1.dim(0)?, w1.dim(1)?);
        let (n, o) = (w2.dim(0)?, w3.dim(0)?);
        // The 1x1, 3x3 and 1x1 convolutions compose by matrix products:
        // w[n, i, y, x] = sum_m w2[n, m, y, x] * w1[m, i], then
        // weight[o, i, y, x] = sum_n w3[o, n] * w[n, i, y, x].
        let w = w2
            .permute((0, 2, 3, 1))?
            .reshape((n * 9, m))?
            .matmul(&w1.reshape((m, i))?)?
            .reshape((n, 3, 3, i))?
            .permute((0, 3, 1, 2))?;
        let sk = f64(self.sk.weight())?
            .pad_with_zeros(2, 1, 1)?
            .pad_with_zeros(3, 1, 1)?;
        let weight = (w3
            .reshape((o, n))?
            .matmul(&w.reshape((n, i * 9))?)?
            .reshape((o, i, 3, 3))?
            + sk)?;
        let bias = if self.bias {
            let bias = |conv: &Conv2d| {
                let bias = conv
                    .bias()
                    .ok_or_else(|| unsupported("Conv3XC is missing a bias"))?;
                Ok::<_, crate::ExportError>(f64(bias)?)
            };
            let (b1, b2, b3, sk) = (
                bias(&self.conv[0])?,
                bias(&self.conv[1])?,
                bias(&self.conv[2])?,
                bias(&self.sk)?,
            );
            let b = (w2
                .broadcast_mul(&b1.reshape((1, m, 1, 1))?)?
                .sum((1, 2, 3))?
                + b2)?;
            let b = (w3
                .broadcast_mul(&b.reshape((1, n, 1, 1))?)?
                .sum((1, 2, 3))?
                + b3)?;
            Some((b + sk)?)
        } else {
            None
        };
        let cfg = *self.eval_conv.config();
        self.eval_conv.conv = candle_nn::Conv2d::new(weight, bias, cfg);
        Ok(())
    }
}

#[derive(Debug)]
pub struct Spab {
    pub c1_r: Conv3XC,
    pub c2_r: Conv3XC,
    pub c3_r: Conv3XC,
    pub end: bool,
}

impl Spab {
    fn new(in_channels: usize, bias: bool, end: bool, vb: VarBuilder) -> Result<Self> {
        let (mid_dim, out_dim) = (in_channels, in_channels);
        Ok(Self {
            c1_r: Conv3XC::new(in_channels, mid_dim, 2, bias, vb.pp("c1_r"))?,
            c2_r: Conv3XC::new(mid_dim, mid_dim, 2, bias, vb.pp("c2_r"))?,
            c3_r: Conv3XC::new(mid_dim, out_dim, 2, bias, vb.pp("c3_r"))?,
            end,
        })
    }
}

/// `InceptionDWConv2d`: depthwise convolutions on three channel groups.
#[derive(Debug)]
pub struct InceptionDWConv2d {
    pub dwconv_hw: Conv2d,
    pub dwconv_w: Conv2d,
    pub dwconv_h: Conv2d,
    pub split_indexes: [usize; 4],
}

impl InceptionDWConv2d {
    fn new(in_channels: usize, vb: VarBuilder) -> Result<Self> {
        let (square_kernel_size, band_kernel_size) = (3, 11);
        // Python's int() truncates.
        let gc = (in_channels as f64 * 0.125) as usize;
        let depthwise = |kernel: [usize; 2], padding: [usize; 2], vb: VarBuilder| {
            let cfg = Conv2dConfig {
                groups: gc,
                ..Default::default()
            };
            Conv2d::new(gc, gc, kernel, padding, cfg, true, vb)
        };
        Ok(Self {
            dwconv_hw: depthwise(
                [square_kernel_size; 2],
                [square_kernel_size / 2; 2],
                vb.pp("dwconv_hw"),
            )?,
            dwconv_w: depthwise(
                [1, band_kernel_size],
                [0, band_kernel_size / 2],
                vb.pp("dwconv_w"),
            )?,
            dwconv_h: depthwise(
                [band_kernel_size, 1],
                [band_kernel_size / 2, 0],
                vb.pp("dwconv_h"),
            )?,
            split_indexes: [in_channels - 3 * gc, gc, gc, gc],
        })
    }
}

/// Channel attention over `num_heads` heads.
#[derive(Debug)]
pub struct Attention {
    pub num_heads: usize,
    pub temperature: Tensor,
    pub qkv: Conv2d,
    pub qkv_dwconv: Conv2d,
    pub project_out: Conv2d,
}

impl Attention {
    fn new(dim: usize, num_heads: usize, vb: VarBuilder) -> Result<Self> {
        if !dim.is_multiple_of(num_heads) {
            return Err(unsupported("dim must be divisible by num_heads"));
        }
        let cfg = Conv2dConfig {
            padding: 1,
            groups: dim * 3,
            ..Default::default()
        };
        Ok(Self {
            num_heads,
            temperature: vb.get((num_heads, 1, 1), "temperature")?,
            qkv: conv2d_no_bias(dim, dim * 3, 1, Conv2dConfig::default(), vb.pp("qkv"))?,
            qkv_dwconv: conv2d(dim * 3, dim * 3, 3, cfg, vb.pp("qkv_dwconv"))?,
            project_out: conv2d_no_bias(
                dim,
                dim,
                1,
                Conv2dConfig::default(),
                vb.pp("project_out"),
            )?,
        })
    }
}

/// The `token_mix` of a [`GatedCNNBlock`].
#[derive(Debug)]
pub enum TokenMix {
    Attention(Attention),
    Inception(InceptionDWConv2d),
}

/// `GatedCNNBlock`: modernized MambaOut main unit.
#[derive(Debug)]
pub struct GatedCNNBlock {
    pub norm: RMSNorm,
    pub fc1: Conv2d,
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
        let hidden = (expansion_ratio * dim as f64) as usize;
        let conv_channels = (conv_ratio * dim as f64) as usize;
        Ok(Self {
            norm: RMSNorm::new(dim, vb.pp("norm"))?,
            fc1: conv2d(dim, hidden * 2, 1, padding(0), vb.pp("fc1"))?,
            split_indices: [
                hidden as i64,
                hidden as i64 - conv_channels as i64,
                conv_channels as i64,
            ],
            token_mix: if att {
                TokenMix::Attention(Attention::new(conv_channels, 16, vb.pp("token_mix"))?)
            } else {
                TokenMix::Inception(InceptionDWConv2d::new(dim, vb.pp("token_mix"))?)
            },
            fc2: conv2d(hidden, dim, 1, padding(0), vb.pp("fc2"))?,
        })
    }
}

/// `MetaGated`: local gated convolution and a global [`GatedCNNBlock`].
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
        let spatial = Conv2dConfig {
            padding: 1,
            groups: dim,
            ..Default::default()
        };
        Ok(Self {
            local: [
                Layer::RMSNorm(RMSNorm::new(dim, local.pp(0))?),
                Layer::Conv2d(conv2d(dim, hidden, 1, padding(0), local.pp(1))?),
                Layer::Conv2d(conv2d(hidden, hidden, 3, spatial, local.pp(2))?),
                Layer::SimpleGate,
            ],
            sca: [
                Layer::AdaptiveAvgPool2d,
                Layer::Conv2d(conv2d(dim, dim, 1, padding(0), sca.pp(1))?),
            ],
            glob: GatedCNNBlock::new(dim, 1.5, 1.0, false, vb.pp("glob"))?,
            gamma0: vb.get((1, dim, 1, 1), "gamma0")?,
            gamma1: vb.get((1, dim, 1, 1), "gamma1")?,
        })
    }
}

/// `Block`: an encoder stage (`down`) or a decoder stage.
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
    fn new(dim: usize, num_gated: usize, down: bool, vb: VarBuilder) -> Result<Self> {
        let stages = |dim: usize| {
            (0..num_gated)
                .map(|i| MetaGated::new(dim, vb.pp("gated").pp(i)))
                .collect::<Result<Vec<_>>>()
        };
        let scale = vb.pp("scale");
        Ok(if down {
            Self::Down {
                gated: stages(dim)?,
                scale: [
                    Layer::Conv2d(conv2d_no_bias(dim, dim / 2, 3, padding(1), scale.pp(0))?),
                    Layer::PixelUnshuffle(2),
                ],
            }
        } else {
            Self::Up {
                scale: [
                    Layer::Conv2d(conv2d_no_bias(dim, dim * 2, 3, padding(1), scale.pp(0))?),
                    Layer::PixelShuffle(2),
                ],
                gated: stages(dim / 2)?,
                shor: conv2d(dim, dim / 2, 1, padding(0), vb.pp("shor"))?,
            }
        })
    }

    pub fn gated(&self) -> &[MetaGated] {
        match self {
            Self::Down { gated, .. } | Self::Up { gated, .. } => gated,
        }
    }
}

/// `GateRV3` at `scale == 1`.
#[derive(Debug)]
pub struct GateRV3 {
    pub scale: usize,
    pub in_to_dim: Conv2d,
    pub gater_encode: Vec<Block>,
    pub span_block0: Spab,
    pub span_n_b: Vec<Spab>,
    pub span_end: Spab,
    pub sisr_end_conv: Conv3XC,
    pub sisr_cat_conv: Conv2d,
    pub latent: Vec<GatedCNNBlock>,
    pub decode: Vec<Block>,
    pub pad: usize,
    pub gamma: Tensor,
    pub dim_to_in: Conv2d,
}

impl GateRV3 {
    pub fn new(a: Args, vb: VarBuilder) -> Result<Self> {
        let (dim, in_ch) = (a.dim, a.in_ch);
        let encode = vb.pp("gater_encode");
        let gater_encode = a
            .enc_blocks
            .iter()
            .enumerate()
            .map(|(i, &blocks)| Block::new(scaled(dim, i)?, blocks, true, encode.pp(i)))
            .collect::<Result<Vec<_>>>()?;
        let spans = vb.pp("span_n_b");
        let latent = vb.pp("latent");
        let latent_dim = scaled(dim, a.enc_blocks.len())?;
        let decode = vb.pp("decode");
        // `load_state_dict` adds the default `gamma` when the checkpoint has none.
        let gamma = if vb.contains_tensor("gamma") {
            vb.get((1, in_ch, 1, 1), "gamma")?
        } else {
            Tensor::ones((1, in_ch, 1, 1), crate::torch::DTYPE, &Device::Cpu)?
        };
        Ok(Self {
            scale: 1,
            in_to_dim: conv2d(in_ch, dim, 3, padding(1), vb.pp("in_to_dim"))?,
            gater_encode,
            span_block0: Spab::new(dim, false, false, vb.pp("span_block0"))?,
            span_n_b: (0..a.span_blocks)
                .map(|i| Spab::new(dim, false, false, spans.pp(i)))
                .collect::<Result<_>>()?,
            span_end: Spab::new(dim, false, true, vb.pp("span_end"))?,
            sisr_end_conv: Conv3XC::new(dim, dim, 1, true, vb.pp("sisr_end_conv"))?,
            sisr_cat_conv: conv2d(dim * 4, dim, 1, padding(0), vb.pp("sisr_cat_conv"))?,
            latent: (0..a.num_latent)
                .map(|i| GatedCNNBlock::new(latent_dim, 1.5, 1.0, a.attention, latent.pp(i)))
                .collect::<Result<_>>()?,
            decode: a
                .dec_blocks
                .iter()
                .enumerate()
                .map(|(i, &blocks)| {
                    let dim = scaled(dim, a.dec_blocks.len() - i)?;
                    Block::new(dim, blocks, false, decode.pp(i))
                })
                .collect::<Result<_>>()?,
            pad: scaled(1, a.enc_blocks.len())?,
            gamma,
            dim_to_in: conv2d(dim, in_ch, 3, padding(1), vb.pp("dim_to_in"))?,
        })
    }

    /// `Module.eval()`: the only modules that change are the `Conv3XC`s,
    /// which fuse into their `eval_conv`.
    pub fn eval(&mut self) -> Result<()> {
        for span in std::iter::once(&mut self.span_block0)
            .chain(&mut self.span_n_b)
            .chain([&mut self.span_end])
        {
            for conv in [&mut span.c1_r, &mut span.c2_r, &mut span.c3_r] {
                conv.update_params()?;
            }
        }
        self.sisr_end_conv.update_params()
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, Module};

    use super::*;

    #[test]
    fn fused_conv3xc_matches_the_training_path() {
        let (c_in, c_out, gain) = (3, 4, 2);
        let shapes: [(&str, Vec<usize>); 8] = [
            ("sk.weight", vec![c_out, c_in, 1, 1]),
            ("sk.bias", vec![c_out]),
            ("conv.0.weight", vec![c_in * gain, c_in, 1, 1]),
            ("conv.0.bias", vec![c_in * gain]),
            ("conv.1.weight", vec![c_out * gain, c_in * gain, 3, 3]),
            ("conv.1.bias", vec![c_out * gain]),
            ("conv.2.weight", vec![c_out, c_out * gain, 1, 1]),
            ("conv.2.bias", vec![c_out]),
        ];
        let mut state: State = shapes
            .iter()
            .map(|(name, shape)| {
                let tensor = Tensor::randn(0f32, 1f32, shape.as_slice(), &Device::Cpu);
                (name.to_string(), tensor.expect("randn"))
            })
            .collect();
        state.insert(
            "eval_conv.weight".into(),
            Tensor::zeros((c_out, c_in, 3, 3), DType::F32, &Device::Cpu).expect("zeros"),
        );
        state.insert(
            "eval_conv.bias".into(),
            Tensor::zeros(c_out, DType::F32, &Device::Cpu).expect("zeros"),
        );
        let sd = StateDict::new(&state);
        let mut block = Conv3XC::new(c_in, c_out, gain, true, sd.vb()).expect("Conv3XC");
        block.update_params().expect("fuse");
        assert_eq!(block.eval_conv.weight().dtype(), DType::F64);

        // The training path: the chain on the zero-padded input, plus the skip.
        let x = Tensor::randn(0f64, 1f64, (1, c_in, 6, 5), &Device::Cpu).expect("input");
        let chain = |conv: &Conv2d, x: &Tensor| {
            let weight = conv.weight().to_dtype(DType::F64)?;
            let bias = conv.bias().expect("bias").to_dtype(DType::F64)?;
            candle_nn::Conv2d::new(weight, Some(bias), Conv2dConfig::default()).forward(x)
        };
        let padded = x
            .pad_with_zeros(2, 1, 1)
            .and_then(|x| x.pad_with_zeros(3, 1, 1))
            .expect("pad");
        let skip = chain(&block.sk, &x).expect("skip");
        let expected = chain(&block.conv[0], &padded)
            .and_then(|y| chain(&block.conv[1], &y))
            .and_then(|y| chain(&block.conv[2], &y))
            .and_then(|y| y + skip)
            .expect("training path");
        let fused = block.eval_conv.forward(&x).expect("fused path");
        let difference = (fused - expected)
            .and_then(|t| t.abs())
            .and_then(|t| t.max_all())
            .and_then(|t| t.to_scalar::<f64>())
            .expect("compare");
        assert!(difference < 1e-10, "fused weights differ by {difference}");
    }
}
