//! Resselt's FIGSR: `archs/figsr/__init__.py` (detection and the config read
//! from tensor shapes and `MetaUpsample`) and `archs/figsr/arch.py` (the
//! module tree).

use candle_core::Tensor;
use candle_nn::{ConvTranspose2dConfig, VarBuilder};

use crate::Result;
use crate::archs::{has_all, meta_items, uint8_buffer};
use crate::checkpoint::State;
use crate::torch::{Conv2d, StateDict, conv2d, conv2d_no_bias, padding, truediv};
use crate::unsupported;

const BLOCK_KEYS: [&str; 26] = [
    "norm.scale",
    "norm.offset",
    "norm.eps",
    "norm.rms",
    "fc1.weight",
    "fc1.bias",
    "conv.fu.rn.scale",
    "conv.fu.rn.offset",
    "conv.fu.rn.eps",
    "conv.fu.rn.rms",
    "conv.fu.post_norm.scale",
    "conv.fu.post_norm.offset",
    "conv.fu.post_norm.eps",
    "conv.fu.post_norm.rms",
    "conv.fu.fdc.weight",
    "conv.fu.fdc.bias",
    "conv.fu.fpe.weight",
    "conv.fu.fpe.bias",
    "conv.convhw.weight",
    "conv.convhw.bias",
    "conv.convw.weight",
    "conv.convw.bias",
    "conv.convh.weight",
    "conv.convh.bias",
    "fc2.weight",
    "fc2.bias",
];

pub fn detect(state: &State) -> bool {
    let mut keys: Vec<String> = ["in_to_dim.weight", "in_to_dim.bias"]
        .map(String::from)
        .into();
    for body in ["gfisr_body_half.0", "gfisr_body_half_2.0"] {
        keys.extend(BLOCK_KEYS.iter().map(|suffix| format!("{body}.{suffix}")));
    }
    keys.extend(
        [
            "cat_to_dim.weight",
            "cat_to_dim.bias",
            "upscale.MetaUpsample",
        ]
        .map(String::from),
    );
    has_all(state, &keys.iter().map(String::as_str).collect::<Vec<_>>())
}

/// `SampleMods`, in the order `MetaUpsample` indexes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Upsampling {
    Conv,
    PixelShuffleDirect,
    PixelShuffle,
    NearestConv,
    DySample,
    TransposeConv,
    Lda,
    PaUp,
}

impl Upsampling {
    const ALL: [Self; 8] = [
        Self::Conv,
        Self::PixelShuffleDirect,
        Self::PixelShuffle,
        Self::NearestConv,
        Self::DySample,
        Self::TransposeConv,
        Self::Lda,
        Self::PaUp,
    ];

    /// `sample_mods[index]`, with Python's negative indices.
    fn from_index(index: i64) -> Result<Self> {
        let index = if index < 0 { index + 8 } else { index };
        usize::try_from(index)
            .ok()
            .and_then(|i| Self::ALL.get(i).copied())
            .ok_or_else(|| unsupported("list index out of range"))
    }
}

/// `state[key].shape[axis]`.
fn shape_at(sd: &StateDict, key: &str, axis: usize) -> Result<usize> {
    sd.shape(key)?
        .get(axis)
        .copied()
        .ok_or_else(|| unsupported(format!("{key} has no axis {axis}")))
}

pub(crate) fn non_negative(value: i64) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| unsupported(format!("Unsupported negative upscale metadata {value}")))
}

/// `FIGSRrch.load`: read the constructor arguments from the checkpoint and
/// build the model from it. `FIGSR.load_state_dict` replaces
/// `upscale.MetaUpsample` with the model's own buffer, so it only has to exist.
pub fn load(sd: &StateDict) -> Result<Figsr> {
    let meta = meta_items(&sd.take("upscale.MetaUpsample")?)?;
    let [_, upsampler, scale, _, out_nc, mid_dim, _] = meta;
    let upsampler = Upsampling::from_index(upsampler)?;
    let dim = shape_at(sd, "in_to_dim.weight", 0)?;
    let in_nc = shape_at(sd, "in_to_dim.weight", 1)?;
    let fc1 = shape_at(sd, "gfisr_body_half.0.fc1.weight", 0)?;
    if dim == 0 {
        return Err(unsupported("float division by zero"));
    }
    let expansion_ratio = truediv(fc1, 2)? / dim as f64;
    let n_blocks = sd.seq_len("gfisr_body_half") + sd.seq_len("gfisr_body_half_2") - 1;
    Figsr::new(
        Args {
            in_nc,
            dim,
            expansion_ratio,
            scale: non_negative(scale)?,
            out_nc: non_negative(out_nc)?,
            upsampler,
            mid_dim: non_negative(mid_dim)?,
            n_blocks,
            gc: shape_at(sd, "gfisr_body_half.0.conv.convh.bias", 0)?,
            square_kernel_size: shape_at(sd, "gfisr_body_half.0.conv.convhw.weight", 2)?,
            band_kernel_size: shape_at(sd, "gfisr_body_half.0.conv.convh.weight", 2)?,
        },
        sd.vb(),
    )
}

/// The arguments of `FIGSR.__init__`.
#[derive(Debug, Clone, Copy)]
pub struct Args {
    pub in_nc: usize,
    pub dim: usize,
    pub expansion_ratio: f64,
    pub scale: usize,
    pub out_nc: usize,
    pub upsampler: Upsampling,
    pub mid_dim: usize,
    pub n_blocks: usize,
    pub gc: usize,
    pub square_kernel_size: usize,
    pub band_kernel_size: usize,
}

/// `RMSNorm`: `eps` and `rms` are one-element parameters.
#[derive(Debug)]
pub struct RMSNorm {
    pub scale: Tensor,
    pub offset: Tensor,
    pub eps: Tensor,
    pub rms: Tensor,
}

impl RMSNorm {
    fn new(dim: usize, vb: VarBuilder) -> Result<Self> {
        if dim == 0 {
            return Err(unsupported(
                "0.0 cannot be raised to a negative power (RMSNorm of width 0)",
            ));
        }
        Ok(Self {
            scale: vb.get(dim, "scale")?,
            offset: vb.get(dim, "offset")?,
            eps: vb.get(1, "eps")?,
            rms: vb.get(1, "rms")?,
        })
    }
}

/// `FourierUnit`: the FFT wrappers hold no parameters.
#[derive(Debug)]
pub struct FourierUnit {
    pub rn: RMSNorm,
    pub post_norm: RMSNorm,
    pub fdc: Conv2d,
    pub fpe: Conv2d,
    /// `nn.GELU()`.
    pub gelu: Layer,
}

impl FourierUnit {
    fn new(in_channels: usize, out_channels: usize, vb: VarBuilder) -> Result<Self> {
        let depthwise = candle_nn::Conv2dConfig {
            padding: 1,
            groups: in_channels * 2,
            ..Default::default()
        };
        Ok(Self {
            rn: RMSNorm::new(out_channels * 2, vb.pp("rn"))?,
            post_norm: RMSNorm::new(out_channels, vb.pp("post_norm"))?,
            fdc: conv2d(
                in_channels * 2,
                out_channels * 2,
                1,
                padding(0),
                vb.pp("fdc"),
            )?,
            fpe: conv2d(in_channels * 2, in_channels * 2, 3, depthwise, vb.pp("fpe"))?,
            gelu: Layer::Gelu {
                approximate: "none",
            },
        })
    }
}

/// `InceptionConv2d`.
#[derive(Debug)]
pub struct InceptionConv2d {
    pub fu: FourierUnit,
    pub convhw: Conv2d,
    pub convw: Conv2d,
    pub convh: Conv2d,
}

impl InceptionConv2d {
    fn new(
        fu_dim: usize,
        gc: usize,
        square_kernel_size: usize,
        band_kernel_size: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let none = candle_nn::Conv2dConfig::default();
        let band = band_kernel_size;
        Ok(Self {
            fu: FourierUnit::new(fu_dim, fu_dim, vb.pp("fu"))?,
            convhw: conv2d(
                gc,
                gc,
                square_kernel_size,
                padding(square_kernel_size / 2),
                vb.pp("convhw"),
            )?,
            convw: Conv2d::new(gc, gc, [1, band], [0, band / 2], none, true, vb.pp("convw"))?,
            convh: Conv2d::new(gc, gc, [band, 1], [band / 2, 0], none, true, vb.pp("convh"))?,
        })
    }
}

/// `GatedCNNBlock`.
#[derive(Debug)]
pub struct GatedCNNBlock {
    pub norm: RMSNorm,
    pub fc1: Conv2d,
    /// `nn.SiLU()`.
    pub act: Layer,
    /// Python ints; the second is negative when `dim` exceeds `hidden`.
    pub split_indices: [i64; 6],
    pub conv: InceptionConv2d,
    pub fc2: Conv2d,
}

impl GatedCNNBlock {
    fn new(
        dim: usize,
        expansion_ratio: f64,
        gc: usize,
        square_kernel_size: usize,
        band_kernel_size: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        // Python's int() truncates toward zero.
        let hidden = (expansion_ratio * dim as f64) as usize / 8 * 8;
        let norm = RMSNorm::new(dim, vb.pp("norm"))?;
        let fc1 = conv2d(dim, hidden * 2, 3, padding(1), vb.pp("fc1"))?;
        // A non-positive Fourier width fails in `nn.Conv2d` or `RMSNorm`.
        let fu_dim = dim
            .checked_sub(gc * 3)
            .filter(|&fu_dim| fu_dim > 0)
            .ok_or_else(|| unsupported(format!("Invalid FIGSR channel split: {dim} - 3 * {gc}")))?;
        let split = |value: usize| value as i64;
        Ok(Self {
            norm,
            fc1,
            act: Layer::SiLU,
            split_indices: [
                split(hidden),
                hidden as i64 - dim as i64,
                split(fu_dim),
                split(gc),
                split(gc),
                split(gc),
            ],
            conv: InceptionConv2d::new(
                fu_dim,
                gc,
                square_kernel_size,
                band_kernel_size,
                vb.pp("conv"),
            )?,
            fc2: conv2d(hidden, dim, 3, padding(1), vb.pp("fc2"))?,
        })
    }
}

/// The `LayerNorm` of `arch.py` (not `nn.LayerNorm`).
#[derive(Debug)]
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
}

impl LayerNorm {
    fn new(dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(dim, "weight")?,
            bias: vb.get(dim, "bias")?,
        })
    }
}

/// `DySample` of `arch.py`: unlike the shared utility it rejects
/// `in_channels == groups` and takes an end-convolution kernel.
#[derive(Debug)]
pub struct DySample {
    pub scale: usize,
    pub groups: usize,
    pub end_conv: Conv2d,
    pub offset: Conv2d,
    pub scope: Conv2d,
    pub init_pos: Tensor,
}

impl DySample {
    fn new(
        in_channels: usize,
        out_ch: usize,
        scale: usize,
        groups: usize,
        end_kernel: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        if in_channels <= groups || !in_channels.is_multiple_of(groups) {
            return Err(unsupported("Incorrect in_channels and groups values."));
        }
        let out_channels = 2 * groups * scale * scale;
        Ok(Self {
            scale,
            groups,
            end_conv: conv2d(
                in_channels,
                out_ch,
                end_kernel,
                padding(end_kernel / 2),
                vb.pp("end_conv"),
            )?,
            offset: conv2d(in_channels, out_channels, 1, padding(0), vb.pp("offset"))?,
            scope: conv2d_no_bias(in_channels, out_channels, 1, padding(0), vb.pp("scope"))?,
            init_pos: vb.get((1, out_channels, 1, 1), "init_pos")?,
        })
    }
}

/// `LDA_AQU.conv_offset`: `Sequential(conv, LayerNorm, SiLU, conv)`.
#[derive(Debug)]
pub struct ConvOffset {
    pub depthwise: Conv2d,
    pub norm: LayerNorm,
    pub conv: Conv2d,
}

/// `LDA_AQU` with its default arguments (`reduction_factor=4`, one head, two
/// groups, `k_e=k_u=3`, relative position bias on). `base_offset` is not
/// persistent.
#[derive(Debug)]
pub struct LdaAqu {
    pub scale_factor: usize,
    pub proj_q: Conv2d,
    pub proj_k: Conv2d,
    pub conv_offset: ConvOffset,
    pub layer_norm: LayerNorm,
    pub relative_position_bias_table: Tensor,
}

impl LdaAqu {
    fn new(in_channels: usize, scale_factor: usize, vb: VarBuilder) -> Result<Self> {
        const REDUCTION: usize = 4;
        const GROUPS: usize = 2;
        const K_U: usize = 3;
        let hidden_dim = in_channels / REDUCTION;
        // `self.attn_dim ** -0.5`
        if hidden_dim == 0 {
            return Err(unsupported(
                "0.0 cannot be raised to a negative power (LDA_AQU attn_dim)",
            ));
        }
        let group_channel = in_channels / (REDUCTION * GROUPS);
        let depthwise = candle_nn::Conv2dConfig {
            padding: 1,
            groups: group_channel,
            ..Default::default()
        };
        let offset = vb.pp("conv_offset");
        Ok(Self {
            scale_factor,
            proj_q: conv2d_no_bias(in_channels, hidden_dim, 1, padding(0), vb.pp("proj_q"))?,
            proj_k: conv2d_no_bias(in_channels, hidden_dim, 1, padding(0), vb.pp("proj_k"))?,
            conv_offset: ConvOffset {
                depthwise: Conv2d::new(
                    group_channel,
                    group_channel,
                    [3, 3],
                    [1, 1],
                    depthwise,
                    false,
                    offset.pp(0),
                )?,
                norm: LayerNorm::new(group_channel, offset.pp(1))?,
                conv: conv2d(group_channel, 2 * K_U * K_U, 3, padding(1), offset.pp(3))?,
            },
            layer_norm: LayerNorm::new(in_channels, vb.pp("layer_norm"))?,
            relative_position_bias_table: vb.get(
                (1, 1, 1, K_U * K_U, hidden_dim),
                "relative_position_bias_table",
            )?,
        })
    }
}

/// A child of an `nn.Sequential` in `UniUpsampleV3`.
#[derive(Debug)]
pub enum Layer {
    Conv2d(Conv2d),
    ConvTranspose2d(candle_nn::ConvTranspose2d),
    PixelShuffle(usize),
    /// `nn.LeakyReLU(negative_slope)`.
    LeakyReLU(f64),
    /// `nn.Upsample(scale_factor)`.
    Upsample(usize),
    SiLU,
    Gelu {
        approximate: &'static str,
    },
    /// `PA`: `Sequential(Conv2d, Sigmoid)`.
    Pa(Conv2d),
    DySample(Box<DySample>),
    LdaAqu(Box<LdaAqu>),
}

/// The `nn.Sequential` under construction; each child loads from its index.
struct Sequential<'a> {
    vb: VarBuilder<'a>,
    layers: Vec<Layer>,
}

impl Sequential<'_> {
    fn next_vb(&self) -> VarBuilder<'_> {
        self.vb.pp(self.layers.len())
    }

    /// `nn.Conv2d(i, o, 3, 1, 1)`.
    fn conv(&mut self, i: usize, o: usize) -> Result<()> {
        let layer = conv2d(i, o, 3, padding(1), self.next_vb())?;
        self.layers.push(Layer::Conv2d(layer));
        Ok(())
    }

    fn transpose(
        &mut self,
        i: usize,
        o: usize,
        kernel: usize,
        stride: usize,
        pad: usize,
    ) -> Result<()> {
        let cfg = ConvTranspose2dConfig {
            padding: pad,
            stride,
            ..Default::default()
        };
        let layer = candle_nn::conv_transpose2d(i, o, kernel, cfg, self.next_vb())?;
        self.layers.push(Layer::ConvTranspose2d(layer));
        Ok(())
    }

    fn lrelu(&mut self, slope: f64) {
        self.layers.push(Layer::LeakyReLU(slope));
    }
}

/// `UniUpsampleV3(upsample, scale, in_dim, out_dim, mid_dim,
/// dysample_end_kernel=3)`: the children of the `nn.Sequential`.
fn uni_upsample_v3(
    upsample: Upsampling,
    scale: usize,
    in_dim: usize,
    out_dim: usize,
    mid_dim: usize,
    vb: VarBuilder,
) -> Result<Vec<Layer>> {
    // `UniUpsampleV3`'s default group count, and the kernel `FIGSR` passes.
    const GROUP: usize = 4;
    const DYSAMPLE_END_KERNEL: usize = 3;
    let is_power_of_two = scale & scale.wrapping_sub(1) == 0;
    let steps = || {
        scale
            .checked_ilog2()
            .ok_or_else(|| unsupported("math domain error"))
    };
    let unsupported_scale = |what: &str| {
        unsupported(format!(
            "scale {scale} is not supported. Supported scales: {what}"
        ))
    };
    let mut m = Sequential {
        vb,
        layers: Vec::new(),
    };
    let index = Upsampling::ALL
        .iter()
        .position(|u| *u == upsample)
        .unwrap_or_default();
    let meta_in_dim = if scale != 1 && upsample == Upsampling::PaUp && is_power_of_two {
        mid_dim
    } else {
        in_dim
    };
    if scale == 1 || upsample == Upsampling::Conv {
        m.conv(in_dim, out_dim)?;
        uint8_buffer(&[3, index, scale, meta_in_dim, out_dim, mid_dim, GROUP])?;
        return Ok(m.layers);
    }
    match upsample {
        Upsampling::Conv => {}
        Upsampling::PixelShuffleDirect => {
            m.conv(in_dim, out_dim * scale * scale)?;
            m.layers.push(Layer::PixelShuffle(scale));
        }
        Upsampling::PixelShuffle => {
            m.conv(in_dim, mid_dim)?;
            m.lrelu(0.01);
            if is_power_of_two {
                for _ in 0..steps()? {
                    m.conv(mid_dim, 4 * mid_dim)?;
                    m.layers.push(Layer::PixelShuffle(2));
                }
            } else if scale == 3 {
                m.conv(mid_dim, 9 * mid_dim)?;
                m.layers.push(Layer::PixelShuffle(3));
            } else {
                return Err(unsupported_scale("2^n and 3."));
            }
            m.conv(mid_dim, out_dim)?;
        }
        Upsampling::NearestConv => {
            if is_power_of_two {
                for _ in 0..steps()? {
                    m.conv(in_dim, in_dim)?;
                    m.layers.push(Layer::Upsample(2));
                    m.lrelu(0.2);
                }
            } else if scale == 3 {
                m.conv(in_dim, in_dim)?;
                m.layers.push(Layer::Upsample(scale));
                m.lrelu(0.2);
            } else {
                return Err(unsupported_scale("2^n and 3."));
            }
            m.conv(in_dim, in_dim)?;
            m.lrelu(0.2);
            m.conv(in_dim, out_dim)?;
        }
        Upsampling::DySample => {
            if mid_dim != in_dim {
                m.conv(in_dim, mid_dim)?;
                m.lrelu(0.01);
            }
            let layer = DySample::new(
                mid_dim,
                out_dim,
                scale,
                GROUP,
                DYSAMPLE_END_KERNEL,
                m.next_vb(),
            )?;
            m.layers.push(Layer::DySample(Box::new(layer)));
        }
        Upsampling::TransposeConv => {
            match scale {
                2 => m.transpose(in_dim, out_dim, 4, 2, 1)?,
                3 => m.transpose(in_dim, out_dim, 3, 3, 0)?,
                4 => {
                    m.transpose(in_dim, in_dim, 4, 2, 1)?;
                    m.layers.push(Layer::Gelu {
                        approximate: "none",
                    });
                    m.transpose(in_dim, out_dim, 4, 2, 1)?;
                }
                _ => return Err(unsupported_scale("2, 3, 4")),
            }
            m.conv(out_dim, out_dim)?;
        }
        Upsampling::Lda => {
            if mid_dim != in_dim {
                m.conv(in_dim, mid_dim)?;
                m.lrelu(0.01);
            }
            let layer = LdaAqu::new(mid_dim, scale, m.next_vb())?;
            m.layers.push(Layer::LdaAqu(Box::new(layer)));
            m.conv(mid_dim, out_dim)?;
        }
        Upsampling::PaUp => {
            let mut in_dim = in_dim;
            let blocks = if is_power_of_two {
                steps()?
            } else if scale == 3 {
                1
            } else {
                return Err(unsupported_scale("2^n and 3."));
            };
            for _ in 0..blocks {
                m.layers
                    .push(Layer::Upsample(if is_power_of_two { 2 } else { scale }));
                m.conv(in_dim, mid_dim)?;
                let pa = conv2d(
                    mid_dim,
                    mid_dim,
                    1,
                    padding(0),
                    m.next_vb().pp("conv").pp(0),
                )?;
                m.layers.push(Layer::Pa(pa));
                m.lrelu(0.2);
                m.conv(mid_dim, mid_dim)?;
                m.lrelu(0.2);
                in_dim = mid_dim;
            }
            m.conv(mid_dim, out_dim)?;
        }
    }
    uint8_buffer(&[3, index, scale, meta_in_dim, out_dim, mid_dim, GROUP])?;
    Ok(m.layers)
}

/// `FIGSR`: Fourier Inception Gated Super Resolution.
#[derive(Debug)]
pub struct Figsr {
    pub in_to_dim: Conv2d,
    pub pad: usize,
    pub gfisr_body_half: Vec<GatedCNNBlock>,
    /// The blocks of `gfisr_body_half_2`, before its closing convolution.
    pub gfisr_body_half_2: Vec<GatedCNNBlock>,
    /// The last child of `gfisr_body_half_2`.
    pub gfisr_body_half_2_conv: Conv2d,
    pub cat_to_dim: Conv2d,
    pub upscale: Vec<Layer>,
    pub scale: usize,
    pub shift: Tensor,
    pub scale_norm: Tensor,
}

impl Figsr {
    pub fn new(a: Args, vb: VarBuilder) -> Result<Self> {
        let dim = a.dim;
        let block = |vb: VarBuilder| {
            GatedCNNBlock::new(
                dim,
                a.expansion_ratio,
                a.gc,
                a.square_kernel_size,
                a.band_kernel_size,
                vb,
            )
        };
        let first = a.n_blocks / 2;
        let second = a.n_blocks - first;
        let half = vb.pp("gfisr_body_half");
        let half_2 = vb.pp("gfisr_body_half_2");
        Ok(Self {
            in_to_dim: conv2d(a.in_nc, dim, 3, padding(1), vb.pp("in_to_dim"))?,
            pad: 2,
            gfisr_body_half: (0..first)
                .map(|i| block(half.pp(i)))
                .collect::<Result<_>>()?,
            gfisr_body_half_2: (0..second)
                .map(|i| block(half_2.pp(i)))
                .collect::<Result<_>>()?,
            gfisr_body_half_2_conv: conv2d(dim, dim, 3, padding(1), half_2.pp(second))?,
            cat_to_dim: conv2d(dim * 3, dim, 1, padding(0), vb.pp("cat_to_dim"))?,
            upscale: uni_upsample_v3(
                a.upsampler,
                a.scale,
                dim,
                a.out_nc,
                a.mid_dim,
                vb.pp("upscale"),
            )?,
            scale: a.scale,
            shift: vb.get((1, 3, 1, 1), "shift")?,
            scale_norm: vb.get((1, 3, 1, 1), "scale_norm")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device};

    use super::*;

    fn tensor(shape: &[usize], dtype: DType) -> Tensor {
        Tensor::ones(shape, dtype, &Device::Cpu).expect("ones")
    }

    /// A 2-block model: dim 8, `gc` 1, hidden 16, kernels 3, pixel shuffle at 2x.
    fn state() -> State {
        let mut state = State::new();
        let mut add = |name: &str, shape: &[usize]| {
            state.insert(name.to_string(), tensor(shape, DType::F16));
        };
        for body in ["gfisr_body_half.0", "gfisr_body_half_2.0"] {
            for (name, shape) in [
                ("norm.scale", &[8][..]),
                ("norm.offset", &[8]),
                ("norm.eps", &[1]),
                ("norm.rms", &[1]),
                ("fc1.weight", &[32, 8, 3, 3]),
                ("fc1.bias", &[32]),
                ("conv.fu.rn.scale", &[10]),
                ("conv.fu.rn.offset", &[10]),
                ("conv.fu.rn.eps", &[1]),
                ("conv.fu.rn.rms", &[1]),
                ("conv.fu.post_norm.scale", &[5]),
                ("conv.fu.post_norm.offset", &[5]),
                ("conv.fu.post_norm.eps", &[1]),
                ("conv.fu.post_norm.rms", &[1]),
                ("conv.fu.fdc.weight", &[10, 10, 1, 1]),
                ("conv.fu.fdc.bias", &[10]),
                ("conv.fu.fpe.weight", &[10, 1, 3, 3]),
                ("conv.fu.fpe.bias", &[10]),
                ("conv.convhw.weight", &[1, 1, 3, 3]),
                ("conv.convhw.bias", &[1]),
                ("conv.convw.weight", &[1, 1, 1, 3]),
                ("conv.convw.bias", &[1]),
                ("conv.convh.weight", &[1, 1, 3, 1]),
                ("conv.convh.bias", &[1]),
                ("fc2.weight", &[8, 16, 3, 3]),
                ("fc2.bias", &[8]),
            ] {
                add(&format!("{body}.{name}"), shape);
            }
        }
        add("in_to_dim.weight", &[8, 3, 3, 3]);
        add("in_to_dim.bias", &[8]);
        add("gfisr_body_half_2.1.weight", &[8, 8, 3, 3]);
        add("gfisr_body_half_2.1.bias", &[8]);
        add("cat_to_dim.weight", &[8, 24, 1, 1]);
        add("cat_to_dim.bias", &[8]);
        add("upscale.0.weight", &[12, 8, 3, 3]);
        add("upscale.0.bias", &[12]);
        add("shift", &[1, 3, 1, 1]);
        add("scale_norm", &[1, 3, 1, 1]);
        let meta = Tensor::new(&[3u8, 1, 2, 8, 3, 32, 4], &Device::Cpu).expect("meta");
        state.insert("upscale.MetaUpsample".into(), meta);
        state
    }

    #[test]
    fn loads_the_config_from_shapes_and_loads_strictly() {
        let state = state();
        assert!(detect(&state));
        let sd = StateDict::new(&state);
        let model = load(&sd).expect("load");
        sd.finish().expect("every tensor is loaded");
        assert_eq!(
            (model.gfisr_body_half.len(), model.gfisr_body_half_2.len()),
            (1, 1)
        );
        let block = &model.gfisr_body_half[0];
        assert_eq!(block.split_indices, [16, 8, 5, 1, 1, 1]);
        assert!(matches!(
            model.upscale[..],
            [Layer::Conv2d(_), Layer::PixelShuffle(2)]
        ));

        let mut extra = state.clone();
        extra.insert("surprise".into(), tensor(&[1], DType::F16));
        let sd = StateDict::new(&extra);
        load(&sd).expect("load");
        assert!(sd.finish().is_err());

        let mut float_meta = state.clone();
        float_meta.insert("upscale.MetaUpsample".into(), tensor(&[7], DType::F32));
        assert!(load(&StateDict::new(&float_meta)).is_err());
        let mut missing = state;
        missing.remove("cat_to_dim.bias");
        assert!(!detect(&missing));
    }
}
