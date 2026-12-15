//! Resselt's GFISRV2: `archs/gfisrv2/__init__.py` (detection and the config
//! read from tensor shapes and `MetaUpsample`) and `archs/gfisrv2/arch.py`
//! (the module tree).

use candle_core::{Device, Tensor};
use candle_nn::{Conv2dConfig, ConvTranspose2dConfig, VarBuilder};

use crate::archs::figsr::non_negative;
use crate::archs::{has_all, meta_items};
use crate::checkpoint::State;
use crate::torch::{Conv2d, StateDict, conv2d, conv2d_no_bias, floordiv, padding, truediv};
use crate::{ExportError, Result, unsupported};

pub fn detect(state: &State) -> bool {
    has_all(
        state,
        &[
            "gfisr_body.0.gamma",
            "gfisr_body.0.norm.scale",
            "gfisr_body.0.norm.offset",
            "gfisr_body.0.fc1.weight",
            "gfisr_body.0.fc1.bias",
            "gfisr_body.0.conv.pconv.rn.scale",
            "gfisr_body.0.conv.pconv.rn.offset",
            "gfisr_body.0.conv.pconv.post_norm.scale",
            "gfisr_body.0.conv.pconv.post_norm.offset",
            "gfisr_body.0.conv.pconv.fdc.weight",
            "gfisr_body.0.conv.pconv.fdc.bias",
            "gfisr_body.0.conv.pconv.fpe.weight",
            "gfisr_body.0.conv.pconv.fpe.bias",
            "gfisr_body.0.conv.dwconv_hw.weight",
            "gfisr_body.0.conv.dwconv_hw.bias",
            "gfisr_body.0.conv.dwconv_w.weight",
            "gfisr_body.0.conv.dwconv_w.bias",
            "gfisr_body.0.conv.dwconv_h.weight",
            "gfisr_body.0.conv.dwconv_h.bias",
            "gfisr_body.0.fc2.weight",
            "gfisr_body.0.fc2.bias",
            "upscale.MetaUpsample",
        ],
    )
}

/// `shape[axis]`, failing like Python's `IndexError`.
fn extent(shape: &[usize], axis: usize) -> Result<usize> {
    shape
        .get(axis)
        .copied()
        .ok_or_else(|| unsupported("Checkpoint tensor has too few dimensions"))
}

/// `GFISRV2Arch.load`: read the constructor arguments from `MetaUpsample` and
/// tensor shapes, and build the model from the checkpoint.
pub fn load(sd: &StateDict) -> Result<GFISRV2> {
    // `GFISRV2.load_state_dict` replaces this entry with the model's own
    // buffer, so the checkpoint's copy only configures the model.
    let [_, upsampler, scale, dim, out_ch, mid_dim, _] =
        meta_items(&sd.take("upscale.MetaUpsample")?)?;
    let upsampler = SampleMods::from_index(upsampler)?;
    let [scale, dim, out_ch, mid_dim] = [scale, dim, out_ch, mid_dim].map(non_negative);
    let (scale, dim, out_ch, mid_dim) = (scale?, dim?, out_ch?, mid_dim?);
    // `range(n_blocks)` of a negative count is empty.
    let n_blocks = (sd.seq_len("gfisr_body") as isize - 3).max(0) as usize;
    let fc1 = sd.shape("gfisr_body.0.fc1.weight")?;
    let expansion_ratio = truediv(floordiv(extent(fc1, 0)?, 2)?, dim)?;
    let (in_nc, pixel_unshuffle) = if sd.contains("in_to_dim.weight") {
        (extent(sd.shape("in_to_dim.weight")?, 1)?, false)
    } else {
        let in_nc = extent(sd.shape("in_to_dim.1.weight")?, 1)?;
        let in_nc = if in_nc.is_multiple_of(16) {
            in_nc / 16
        } else {
            in_nc / 4
        };
        (in_nc, true)
    };
    GFISRV2::new(
        Args {
            in_nc,
            dim,
            expansion_ratio,
            scale,
            out_nc: out_ch,
            upsampler,
            mid_dim,
            pixel_unshuffle,
            n_blocks,
        },
        sd.vb(),
    )
}

/// `SampleMods`, in Resselt's order (the index stored in `MetaUpsample`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleMods {
    Conv,
    PixelShuffleDirect,
    PixelShuffle,
    NearestConv,
    DySample,
    TransposeConv,
    Lda,
    PaUp,
}

impl SampleMods {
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

    /// `samplemods[index]`, with Python's negative indices.
    fn from_index(index: i64) -> Result<Self> {
        let index = if index < 0 { index + 8 } else { index };
        usize::try_from(index)
            .ok()
            .and_then(|i| Self::ALL.get(i).copied())
            .ok_or_else(|| unsupported("MetaUpsample names an unknown upsampler"))
    }

    fn index(self) -> usize {
        Self::ALL
            .iter()
            .position(|m| *m == self)
            .unwrap_or_default()
    }
}

/// The arguments of `GFISRV2.__init__` that `load` passes.
#[derive(Debug, Clone, Copy)]
pub struct Args {
    pub in_nc: usize,
    pub dim: usize,
    pub expansion_ratio: f64,
    pub scale: usize,
    pub out_nc: usize,
    pub upsampler: SampleMods,
    pub mid_dim: usize,
    pub pixel_unshuffle: bool,
    pub n_blocks: usize,
}

/// A child of an `nn.Sequential`.
#[derive(Debug)]
pub enum Layer {
    Conv2d(Conv2d),
    ConvTranspose2d(candle_nn::ConvTranspose2d),
    LayerNorm(LayerNorm),
    SiLU,
    LeakyReLU,
    Gelu,
    /// `nn.PixelShuffle(upscale_factor)`.
    PixelShuffle(usize),
    /// `nn.Upsample(scale_factor)`, nearest.
    Upsample(usize),
    /// `PadPixelUnshuffle(down)`.
    PadPixelUnshuffle(usize),
    PA(Pa),
    DySample(Box<DySample>),
    LdaAqu(Box<LdaAqu>),
    GatedCNNBlock(Box<GatedCNNBlock>),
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

/// `RMSNorm`.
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
            scale: vb.get((dim, 1, 1), "scale")?,
            offset: vb.get((dim, 1, 1), "offset")?,
        })
    }
}

/// `PA`: `conv` is `Sequential(Conv2d, Sigmoid)`.
#[derive(Debug)]
pub struct Pa {
    pub conv: Conv2d,
}

/// `DySample` of `arch.py`, which always has its end convolution.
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
        let cfg = padding(0);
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
            offset: conv2d(in_channels, out_channels, 1, cfg, vb.pp("offset"))?,
            scope: conv2d_no_bias(in_channels, out_channels, 1, cfg, vb.pp("scope"))?,
            init_pos: vb.get((1, out_channels, 1, 1), "init_pos")?,
        })
    }
}

/// `LDA_AQU` with its default `k_u`, `k_e`, head and group counts.
#[derive(Debug)]
pub struct LdaAqu {
    pub k_u: usize,
    pub num_head: usize,
    pub scale_factor: f64,
    pub n_groups: usize,
    pub offset_range_factor: usize,
    pub attn_dim: usize,
    pub scale: f64,
    pub hidden_dim: usize,
    pub proj_q: Conv2d,
    pub proj_k: Conv2d,
    pub group_channel: usize,
    /// `Sequential(Conv2d, LayerNorm, SiLU, Conv2d)`.
    pub conv_offset: [Layer; 4],
    pub layer_norm: LayerNorm,
    pub pad: usize,
    /// The non-persistent `base_offset` buffer.
    pub base_offset: Tensor,
    pub relative_position_bias_table: Tensor,
}

impl LdaAqu {
    fn new(in_channels: usize, scale_factor: f64, vb: VarBuilder) -> Result<Self> {
        let (reduction_factor, k_u, k_e, n_groups, num_head) = (4, 3, 3, 2, 1);
        let attn_dim = in_channels / (reduction_factor * num_head);
        if attn_dim == 0 {
            // `0 ** -0.5` is a ZeroDivisionError.
            return Err(unsupported("LDA_AQU needs at least 4 input channels"));
        }
        let hidden_dim = in_channels / reduction_factor;
        let group_channel = in_channels / (reduction_factor * n_groups);
        let depthwise = Conv2dConfig {
            padding: 1,
            groups: group_channel,
            ..Default::default()
        };
        let offset = vb.pp("conv_offset");
        let pad = (k_u - 1) / 2;
        // `np.stack([repeat(base, k_u), tile(base, k_u)], axis=1).flatten()`.
        let base_offset: Vec<f32> = (0..k_u * k_u)
            .flat_map(|i| [(i / k_u) as f32 - pad as f32, (i % k_u) as f32 - pad as f32])
            .collect();
        Ok(Self {
            k_u,
            num_head,
            scale_factor,
            n_groups,
            offset_range_factor: 11,
            attn_dim,
            scale: (attn_dim as f64).powf(-0.5),
            hidden_dim,
            proj_q: conv2d_no_bias(in_channels, hidden_dim, 1, padding(0), vb.pp("proj_q"))?,
            proj_k: conv2d_no_bias(in_channels, hidden_dim, 1, padding(0), vb.pp("proj_k"))?,
            group_channel,
            conv_offset: [
                Layer::Conv2d(conv2d_no_bias(
                    group_channel,
                    group_channel,
                    3,
                    depthwise,
                    offset.pp(0),
                )?),
                Layer::LayerNorm(LayerNorm::new(group_channel, offset.pp(1))?),
                Layer::SiLU,
                Layer::Conv2d(conv2d(
                    group_channel,
                    2 * k_u * k_u,
                    k_e,
                    padding(k_e / 2),
                    offset.pp(3),
                )?),
            ],
            layer_norm: LayerNorm::new(in_channels, vb.pp("layer_norm"))?,
            pad,
            base_offset: Tensor::from_vec(base_offset, (1, 2 * k_u * k_u, 1, 1), &Device::Cpu)?,
            relative_position_bias_table: vb.get(
                (1, num_head, 1, k_u * k_u, hidden_dim / num_head),
                "relative_position_bias_table",
            )?,
        })
    }
}

/// A `Sequential` under construction; each child takes the next index.
struct Seq<'a> {
    vb: VarBuilder<'a>,
    layers: Vec<Layer>,
}

impl<'a> Seq<'a> {
    fn push(&mut self, layer: Layer) {
        self.layers.push(layer);
    }

    /// `nn.Conv2d(i, o, k, 1, pad)`.
    fn conv(&mut self, i: usize, o: usize, k: usize, pad: usize) -> Result<()> {
        let vb = self.vb.pp(self.layers.len());
        self.layers
            .push(Layer::Conv2d(conv2d(i, o, k, padding(pad), vb)?));
        Ok(())
    }

    /// `nn.ConvTranspose2d(i, o, k, stride, pad)`.
    fn conv_transpose(
        &mut self,
        i: usize,
        o: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<()> {
        let cfg = ConvTranspose2dConfig {
            padding: pad,
            stride,
            ..Default::default()
        };
        let vb = self.vb.pp(self.layers.len());
        self.layers
            .push(Layer::ConvTranspose2d(candle_nn::conv_transpose2d(
                i, o, k, cfg, vb,
            )?));
        Ok(())
    }

    /// A child with its own parameters, built from its index's `VarBuilder`.
    fn module(&mut self, build: impl FnOnce(VarBuilder<'a>) -> Result<Layer>) -> Result<()> {
        let layer = build(self.vb.pp(self.layers.len()))?;
        self.layers.push(layer);
        Ok(())
    }
}

/// `int(math.log2(scale))` for the `scale = 2^n` branches.
fn log2(scale: usize) -> Result<usize> {
    if scale == 0 {
        return Err(unsupported("math domain error"));
    }
    Ok(scale.ilog2() as usize)
}

fn unsupported_scale(scale: usize, supported: &str) -> ExportError {
    unsupported(format!(
        "scale {scale} is not supported. Supported scales: {supported}."
    ))
}

/// `UniUpsampleV3`: an `nn.Sequential` plus the `MetaUpsample` buffer.
#[derive(Debug)]
pub struct UniUpsampleV3 {
    pub layers: Vec<Layer>,
    pub meta_upsample: [u8; 7],
}

/// The arguments of `UniUpsampleV3.__init__` that `GFISRV2` passes.
struct UpsampleArgs {
    upsample: SampleMods,
    scale: usize,
    in_dim: usize,
    out_dim: usize,
    mid_dim: usize,
    group: usize,
    dysample_end_kernel: usize,
}

impl UniUpsampleV3 {
    fn new(a: UpsampleArgs, vb: VarBuilder) -> Result<Self> {
        let UpsampleArgs {
            upsample,
            scale,
            mut in_dim,
            out_dim,
            mid_dim,
            group,
            dysample_end_kernel,
        } = a;
        let mut m = Seq {
            vb,
            layers: Vec::new(),
        };
        // `(scale & (scale - 1)) == 0`
        let power_of_two = scale & scale.wrapping_sub(1) == 0;
        if scale == 1 || upsample == SampleMods::Conv {
            m.conv(in_dim, out_dim, 3, 1)?;
        } else {
            match upsample {
                SampleMods::Conv => unreachable!("handled above"),
                SampleMods::PixelShuffleDirect => {
                    m.conv(in_dim, out_dim * scale * scale, 3, 1)?;
                    m.push(Layer::PixelShuffle(scale));
                }
                SampleMods::PixelShuffle => {
                    m.conv(in_dim, mid_dim, 3, 1)?;
                    m.push(Layer::LeakyReLU);
                    if power_of_two {
                        for _ in 0..log2(scale)? {
                            m.conv(mid_dim, 4 * mid_dim, 3, 1)?;
                            m.push(Layer::PixelShuffle(2));
                        }
                    } else if scale == 3 {
                        m.conv(mid_dim, 9 * mid_dim, 3, 1)?;
                        m.push(Layer::PixelShuffle(3));
                    } else {
                        return Err(unsupported_scale(scale, "2^n and 3"));
                    }
                    m.conv(mid_dim, out_dim, 3, 1)?;
                }
                SampleMods::NearestConv => {
                    if power_of_two {
                        for _ in 0..log2(scale)? {
                            m.conv(in_dim, in_dim, 3, 1)?;
                            m.push(Layer::Upsample(2));
                            m.push(Layer::LeakyReLU);
                        }
                    } else if scale == 3 {
                        m.conv(in_dim, in_dim, 3, 1)?;
                        m.push(Layer::Upsample(scale));
                        m.push(Layer::LeakyReLU);
                    } else {
                        return Err(unsupported_scale(scale, "2^n and 3"));
                    }
                    m.conv(in_dim, in_dim, 3, 1)?;
                    m.push(Layer::LeakyReLU);
                    m.conv(in_dim, out_dim, 3, 1)?;
                }
                SampleMods::DySample => {
                    if mid_dim != in_dim {
                        m.conv(in_dim, mid_dim, 3, 1)?;
                        m.push(Layer::LeakyReLU);
                    }
                    m.module(|vb| {
                        let up =
                            DySample::new(mid_dim, out_dim, scale, group, dysample_end_kernel, vb)?;
                        Ok(Layer::DySample(Box::new(up)))
                    })?;
                }
                SampleMods::TransposeConv => {
                    match scale {
                        2 => m.conv_transpose(in_dim, out_dim, 4, 2, 1)?,
                        3 => m.conv_transpose(in_dim, out_dim, 3, 3, 0)?,
                        4 => {
                            m.conv_transpose(in_dim, in_dim, 4, 2, 1)?;
                            m.push(Layer::Gelu);
                            m.conv_transpose(in_dim, out_dim, 4, 2, 1)?;
                        }
                        _ => return Err(unsupported_scale(scale, "2, 3, 4")),
                    }
                    m.conv(out_dim, out_dim, 3, 1)?;
                }
                SampleMods::Lda => {
                    if mid_dim != in_dim {
                        m.conv(in_dim, mid_dim, 3, 1)?;
                        m.push(Layer::LeakyReLU);
                    }
                    m.module(|vb| {
                        let up = LdaAqu::new(mid_dim, scale as f64, vb)?;
                        Ok(Layer::LdaAqu(Box::new(up)))
                    })?;
                    m.conv(mid_dim, out_dim, 3, 1)?;
                }
                SampleMods::PaUp => {
                    if power_of_two {
                        for _ in 0..log2(scale)? {
                            Self::pa_up_stage(&mut m, 2, in_dim, mid_dim)?;
                            in_dim = mid_dim;
                        }
                    } else if scale == 3 {
                        Self::pa_up_stage(&mut m, 3, in_dim, mid_dim)?;
                    } else {
                        return Err(unsupported_scale(scale, "2^n and 3"));
                    }
                    m.conv(mid_dim, out_dim, 3, 1)?;
                }
            }
        }
        // `torch.tensor([...], dtype=torch.uint8)` rejects values above 255.
        let meta = [3, upsample.index(), scale, in_dim, out_dim, mid_dim, group].map(u8::try_from);
        let meta_upsample = meta
            .into_iter()
            .collect::<std::result::Result<Vec<u8>, _>>()
            .ok()
            .and_then(|v| <[u8; 7]>::try_from(v).ok())
            .ok_or_else(|| unsupported("MetaUpsample value does not fit in uint8"))?;
        Ok(Self {
            layers: m.layers,
            meta_upsample,
        })
    }

    /// `Upsample, Conv2d, PA, LeakyReLU, Conv2d, LeakyReLU`.
    fn pa_up_stage(m: &mut Seq, factor: usize, in_dim: usize, mid_dim: usize) -> Result<()> {
        m.push(Layer::Upsample(factor));
        m.conv(in_dim, mid_dim, 3, 1)?;
        m.module(|vb| {
            let conv = conv2d(mid_dim, mid_dim, 1, padding(0), vb.pp("conv").pp(0))?;
            Ok(Layer::PA(Pa { conv }))
        })?;
        m.push(Layer::LeakyReLU);
        m.conv(mid_dim, mid_dim, 3, 1)?;
        m.push(Layer::LeakyReLU);
        Ok(())
    }
}

/// `FourierUnit`.
#[derive(Debug)]
pub struct FourierUnit {
    pub rn: RMSNorm,
    pub post_norm: RMSNorm,
    pub fdc: Conv2d,
    pub fpe: Conv2d,
}

impl FourierUnit {
    fn new(in_channels: usize, out_channels: usize, vb: VarBuilder) -> Result<Self> {
        let fpe = Conv2dConfig {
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
            fpe: conv2d(in_channels * 2, in_channels * 2, 3, fpe, vb.pp("fpe"))?,
        })
    }
}

/// One of `InceptionDWConv2d.convs`, which the block stores rotated by `shift`.
#[derive(Debug)]
pub enum Branch {
    FourierUnit(FourierUnit),
    Conv2d(Conv2d),
}

/// `InceptionDWConv2d`.
#[derive(Debug)]
pub struct InceptionDWConv2d {
    pub pconv: Branch,
    pub dwconv_hw: Branch,
    pub dwconv_w: Branch,
    pub dwconv_h: Branch,
    pub split_indexes: [usize; 4],
}

impl InceptionDWConv2d {
    fn new(in_channels: usize, shift: usize, vb: VarBuilder) -> Result<Self> {
        let (square_kernel_size, band_kernel_size) = (3, 11);
        // `int(in_channels * 0.125)`
        let gc = (in_channels as f64 * 0.125) as usize;
        let unit = in_channels - 3 * gc;
        let depthwise = Conv2dConfig {
            groups: gc,
            ..Default::default()
        };
        // `self.convs`, which the four attributes index with a rotation.
        let branch = |kind: usize, vb: VarBuilder| -> Result<Branch> {
            let conv = |kernel: [usize; 2], vb: VarBuilder| {
                let pad = kernel.map(|k| k / 2);
                Conv2d::new(gc, gc, kernel, pad, depthwise, true, vb).map(Branch::Conv2d)
            };
            match kind {
                0 => Ok(Branch::FourierUnit(FourierUnit::new(unit, unit, vb)?)),
                1 => conv([square_kernel_size; 2], vb),
                2 => conv([1, band_kernel_size], vb),
                _ => conv([band_kernel_size, 1], vb),
            }
        };
        let indexs = [unit, gc, gc, gc];
        Ok(Self {
            pconv: branch(shift % 4, vb.pp("pconv"))?,
            dwconv_hw: branch((shift + 1) % 4, vb.pp("dwconv_hw"))?,
            dwconv_w: branch((shift + 2) % 4, vb.pp("dwconv_w"))?,
            dwconv_h: branch((shift + 3) % 4, vb.pp("dwconv_h"))?,
            split_indexes: std::array::from_fn(|i| indexs[(shift + i) % 4]),
        })
    }
}

#[derive(Debug)]
pub struct GatedCNNBlock {
    pub gamma: Tensor,
    pub norm: RMSNorm,
    pub fc1: Conv2d,
    pub act: Layer,
    /// Python ints; the middle one is negative when `dim` exceeds the hidden width.
    pub split_indices: [i64; 3],
    pub conv: InceptionDWConv2d,
    pub fc2: Conv2d,
}

impl GatedCNNBlock {
    fn new(dim: usize, expansion_ratio: f64, shift: usize, vb: VarBuilder) -> Result<Self> {
        // Python's int() truncates toward zero.
        let hidden = (expansion_ratio * dim as f64) as usize;
        let conv_channels = dim;
        Ok(Self {
            gamma: vb.get((1, dim, 1, 1), "gamma")?,
            norm: RMSNorm::new(dim, vb.pp("norm"))?,
            fc1: conv2d(dim, hidden * 2, 3, padding(1), vb.pp("fc1"))?,
            act: Layer::SiLU,
            split_indices: [
                hidden as i64,
                hidden as i64 - conv_channels as i64,
                conv_channels as i64,
            ],
            conv: InceptionDWConv2d::new(dim, shift, vb.pp("conv"))?,
            fc2: conv2d(hidden, dim, 3, padding(1), vb.pp("fc2"))?,
        })
    }
}

/// `in_to_dim`: a convolution, or `Sequential(PadPixelUnshuffle, Conv2d)`.
#[derive(Debug)]
pub enum InToDim {
    Conv2d(Conv2d),
    Sequential(Box<[Layer; 2]>),
}

/// `GFISRV2`.
#[derive(Debug)]
pub struct GFISRV2 {
    pub in_to_dim: InToDim,
    pub gfisr_body: Vec<Layer>,
    pub upscale: UniUpsampleV3,
    pub scale: usize,
}

impl GFISRV2 {
    pub fn new(a: Args, vb: VarBuilder) -> Result<Self> {
        let dim = a.dim;
        let mut scale = a.scale;
        let in_to_dim = if a.pixel_unshuffle && (scale == 1 || scale == 2) {
            let down = 4 / scale;
            let conv = conv2d(
                a.in_nc * down * down,
                dim,
                3,
                padding(1),
                vb.pp("in_to_dim").pp(1),
            )?;
            scale = 4;
            InToDim::Sequential(Box::new([
                Layer::PadPixelUnshuffle(down),
                Layer::Conv2d(conv),
            ]))
        } else {
            InToDim::Conv2d(conv2d(a.in_nc, dim, 3, padding(1), vb.pp("in_to_dim"))?)
        };
        let body = vb.pp("gfisr_body");
        let mut gfisr_body = Vec::with_capacity(a.n_blocks + 3);
        for i in 0..a.n_blocks {
            let block = GatedCNNBlock::new(dim, a.expansion_ratio, i, body.pp(i))?;
            gfisr_body.push(Layer::GatedCNNBlock(Box::new(block)));
        }
        let tail = a.n_blocks;
        gfisr_body.extend([
            Layer::Conv2d(conv2d(dim, dim * 2, 3, padding(1), body.pp(tail))?),
            Layer::SiLU,
            Layer::Conv2d(conv2d(dim * 2, dim, 3, padding(1), body.pp(tail + 2))?),
        ]);
        let upscale = UniUpsampleV3::new(
            UpsampleArgs {
                upsample: a.upsampler,
                scale,
                in_dim: dim,
                out_dim: a.out_nc,
                mid_dim: a.mid_dim,
                group: 4,
                dysample_end_kernel: 3,
            },
            vb.pp("upscale"),
        )?;
        Ok(Self {
            in_to_dim,
            gfisr_body,
            upscale,
            scale: 4,
        })
    }
}
