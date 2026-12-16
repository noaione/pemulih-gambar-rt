//! Resselt's SMoSR: `archs/smosr/__init__.py` (detection and the config read
//! from tensor shapes and the `MetaUpsample` buffer) and `archs/smosr/arch.py`
//! (the module tree, including the eval-mode fusion of `ConvNXC` and
//! `DOConv2d`).

use candle_core::{DType, Tensor};
use candle_nn::{Conv2dConfig, VarBuilder};

use crate::archs::{has_all, uint8_buffer};
use crate::checkpoint::State;
use crate::torch::{Conv2d, StateDict, conv2d, conv2d_no_bias, padding};
use crate::{Result, unsupported};

pub fn detect(state: &State) -> bool {
    has_all(
        state,
        &[
            "short.weight",
            "short.bias",
            "blocks_1.0.short.weight",
            "blocks_1.0.short.bias",
            "blocks_1.0.body.0.eval_conv.weight",
            "blocks_1.0.body.0.eval_conv.bias",
            "blocks_1.0.body.2.eval_conv.weight",
            "blocks_1.0.body.2.eval_conv.bias",
            "blocks_1.0.body.4.eval_conv.weight",
            "blocks_1.0.body.4.eval_conv.bias",
            "blocks_1.1.body.0.eval_conv.weight",
            "blocks_1.1.body.0.eval_conv.bias",
            "blocks_1.1.body.2.eval_conv.weight",
            "blocks_1.1.body.2.eval_conv.bias",
            "blocks_1.1.body.4.eval_conv.weight",
            "blocks_1.1.body.4.eval_conv.bias",
            "blocks_2.0.body.0.eval_conv.weight",
            "blocks_2.0.body.0.eval_conv.bias",
            "blocks_2.0.body.2.eval_conv.weight",
            "blocks_2.0.body.2.eval_conv.bias",
            "blocks_2.0.body.4.eval_conv.weight",
            "blocks_2.0.body.4.eval_conv.bias",
            "end_block.0.body.0.eval_conv.weight",
            "end_block.0.body.0.eval_conv.bias",
            "end_block.0.body.2.eval_conv.weight",
            "end_block.0.body.2.eval_conv.bias",
            "end_block.0.body.4.eval_conv.weight",
            "end_block.0.body.4.eval_conv.bias",
            "end_block.1.eval_conv.weight",
            "end_block.1.eval_conv.bias",
            "upsampler.MetaUpsample",
        ],
    )
}

/// `SampleMods`, in the order `MetaUpsample` indexes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleMod {
    Conv,
    PixelShuffleDirect,
    PixelShuffle,
    NearestConv,
    DySample,
    PaUp,
}

const SAMPLE_MODS: [SampleMod; 6] = [
    SampleMod::Conv,
    SampleMod::PixelShuffleDirect,
    SampleMod::PixelShuffle,
    SampleMod::NearestConv,
    SampleMod::DySample,
    SampleMod::PaUp,
];

/// `shape[:N]`, unpacked.
fn leading<const N: usize>(shape: &[usize]) -> Result<[usize; N]> {
    shape
        .get(..N)
        .and_then(|dims| dims.try_into().ok())
        .ok_or_else(|| unsupported(format!("Expected at least {N} dimensions, got {shape:?}")))
}

/// `[int(i) for i in tensor]`.
fn ints(tensor: &Tensor) -> Result<Vec<i64>> {
    if tensor.rank() != 1 {
        return Err(unsupported(format!(
            "Expected a one-dimensional tensor, got {:?}",
            tensor.dims()
        )));
    }
    tensor
        .to_dtype(DType::F64)?
        .to_vec1::<f64>()?
        .into_iter()
        .map(|v| {
            if v.is_finite() {
                Ok(v as i64)
            } else {
                Err(unsupported("Cannot convert a non-finite value to int"))
            }
        })
        .collect()
}

fn size(value: i64) -> Result<usize> {
    usize::try_from(value).map_err(|_| unsupported(format!("Invalid SMoSR size {value}")))
}

/// `SMoSRArch.load`: read the constructor arguments from tensor shapes and
/// the `MetaUpsample` buffer, and build the model from the checkpoint.
pub fn load(sd: &StateDict) -> Result<SMoSR> {
    let [dim, in_ch] = leading(sd.shape("blocks_1.0.body.0.eval_conv.weight")?)?;
    let n_mb = sd.seq_len("blocks_2");
    let meta = ints(sd.tensor("upsampler.MetaUpsample")?)?;
    let [_, upsampler, scale, _, out_dim, mid_dim, _, rep] =
        <[i64; 8]>::try_from(meta).map_err(|meta| {
            unsupported(format!(
                "Expected 8 MetaUpsample values, got {}",
                meta.len()
            ))
        })?;
    // Python indexes the list with a possibly negative integer.
    let upsampler = if upsampler < 0 {
        upsampler + SAMPLE_MODS.len() as i64
    } else {
        upsampler
    };
    let upsampler = usize::try_from(upsampler)
        .ok()
        .and_then(|i| SAMPLE_MODS.get(i))
        .copied()
        .ok_or_else(|| unsupported("MetaUpsample selects an unknown upsampler"))?;
    let d_kernel = if upsampler == SampleMod::DySample {
        let end_conv = sd.shape("upsampler.2.end_conv.weight")?;
        *end_conv
            .get(2)
            .ok_or_else(|| unsupported("The DySample end convolution has no kernel"))?
    } else {
        1
    };
    let args = Args {
        in_ch,
        out_ch: size(out_dim)?,
        dim,
        scale: size(scale)?,
        rep: rep != 0,
        n_mb,
        upsampler,
        upsampler_mid_dim: size(mid_dim)?,
        d_kernel,
    };
    SMoSR::new(args, sd.vb())
}

/// The arguments of `SMoSR.__init__`.
#[derive(Debug, Clone, Copy)]
pub struct Args {
    pub in_ch: usize,
    pub out_ch: usize,
    pub dim: usize,
    pub scale: usize,
    pub rep: bool,
    pub n_mb: usize,
    pub upsampler: SampleMod,
    pub upsampler_mid_dim: usize,
    pub d_kernel: usize,
}

/// A copy of `conv` with new weights, as `eval_conv.weight.data = ...` does.
fn refit(conv: &Conv2d, weight: Tensor, bias: Tensor) -> Conv2d {
    Conv2d {
        conv: candle_nn::Conv2d::new(weight, Some(bias), *conv.config()),
        ..conv.clone()
    }
}

/// `module.to(torch.float64)` for one tensor.
fn f64(tensor: &Tensor) -> Result<Tensor> {
    Ok(tensor.to_dtype(DType::F64)?)
}

/// `DOConv2d` with `groups=1` and `dilation=1`, the only ones SMoSR builds.
#[derive(Debug)]
pub struct DOConv2d {
    pub mul: Tensor,
    /// `(out_channels, in_channels, D_mul)`.
    pub w: Tensor,
    /// `D` and `d_diag`, present when the kernel has more than one element.
    pub d: Option<(Tensor, Tensor)>,
    pub bias: Tensor,
    pub eval_conv: Conv2d,
}

impl DOConv2d {
    /// `DOConv2d(in_channels, out_channels, kernel_size, padding=padding)`; no
    /// padding means the "same" padding.
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        padding: Option<[usize; 2]>,
        vb: VarBuilder,
    ) -> Result<Self> {
        let [kh, kw] = kernel_size;
        let d_mul = kh * kw;
        let padding = padding.unwrap_or([(kh - 1) / 2, (kw - 1) / 2]);
        let d = if d_mul > 1 {
            let shape = (in_channels, d_mul, d_mul);
            Some((vb.get(shape, "D")?, vb.get(shape, "d_diag")?))
        } else {
            None
        };
        Ok(Self {
            mul: vb.get(1, "mul")?,
            w: vb.get((out_channels, in_channels, d_mul), "W")?,
            d,
            bias: vb.get(out_channels, "bias")?,
            eval_conv: Conv2d::new(
                in_channels,
                out_channels,
                kernel_size,
                padding,
                Conv2dConfig::default(),
                true,
                vb.pp("eval_conv"),
            )?,
        })
    }

    /// `dow` or `dow_mult`: the kernel, `(out_channels, in_channels, kh, kw)`.
    fn dow(&self) -> Result<Tensor> {
        let w = f64(&self.w)?;
        let [kh, kw] = self.eval_conv.kernel_size;
        let shape = (
            self.eval_conv.out_channels,
            self.eval_conv.in_channels,
            kh,
            kw,
        );
        let Some((d, d_diag)) = &self.d else {
            return Ok(w.reshape(shape)?);
        };
        // einsum('ims,ois->oim', D + d_diag, W) as a batched matmul over `i`.
        let d = (f64(d)? + f64(d_diag)?)?;
        let w = w.permute((1, 2, 0))?.contiguous()?;
        Ok(d.matmul(&w)?
            .permute((2, 0, 1))?
            .contiguous()?
            .reshape(shape)?)
    }

    /// `update_eval`: `eval_conv` takes `dow * mul` and `bias * mul`.
    fn update_eval(&mut self) -> Result<()> {
        let mul = f64(&self.mul)?;
        let weight = self.dow()?.broadcast_mul(&mul)?;
        let bias = f64(&self.bias)?.broadcast_mul(&mul)?;
        self.eval_conv = refit(&self.eval_conv, weight, bias);
        Ok(())
    }
}

/// Re-parameterized `ConvNXC`.
#[derive(Debug)]
pub struct ConvNXC {
    pub sk: DOConv2d,
    pub conv: [DOConv2d; 3],
    pub eval_conv: Conv2d,
}

impl ConvNXC {
    fn new(c_in: usize, c_out: usize, kernel_size: [usize; 2], vb: VarBuilder) -> Result<Self> {
        let gain = 2;
        let [kh, kw] = kernel_size;
        let conv = vb.pp("conv");
        let pointwise = |c_in, c_out, vb| DOConv2d::new(c_in, c_out, [1, 1], Some([0, 0]), vb);
        Ok(Self {
            sk: pointwise(c_in, c_out, vb.pp("sk"))?,
            conv: [
                pointwise(c_in, c_in * gain, conv.pp(0))?,
                DOConv2d::new(
                    c_in * gain,
                    c_out * gain,
                    kernel_size,
                    Some([0, 0]),
                    conv.pp(1),
                )?,
                pointwise(c_out * gain, c_out, conv.pp(2))?,
            ],
            eval_conv: Conv2d::new(
                c_in,
                c_out,
                kernel_size,
                [(kh - 1) / 2, (kw - 1) / 2],
                Conv2dConfig::default(),
                true,
                vb.pp("eval_conv"),
            )?,
        })
    }

    /// `update_params`: fuse the three convolutions and the shortcut into
    /// `eval_conv`. Every tensor is float64.
    fn update_params(&mut self) -> Result<()> {
        for conv in &mut self.conv {
            conv.update_eval()?;
        }
        self.sk.update_eval()?;
        let (weight, bias) = fuse(
            self.conv.each_ref().map(|conv| &conv.eval_conv),
            &self.sk.eval_conv,
        )?;
        self.eval_conv = refit(&self.eval_conv, weight, bias);
        Ok(())
    }
}

/// Merge a 1x1, a KxK and a 1x1 convolution, plus the 1x1 shortcut `sk`, into the weight and bias
/// of one "same"-padded KxK convolution. Pass float64 weights.
pub(super) fn fuse([c0, c1, c2]: [&Conv2d; 3], sk: &Conv2d) -> Result<(Tensor, Tensor)> {
    let (w1, w2, w3) = (c0.weight(), c1.weight(), c2.weight());
    let [kh, kw] = c1.kernel_size;

    // `F.conv2d(x, w, padding=(ph, pw))`.
    let conv = |x: &Tensor, w: &Tensor, ph, pw| -> Result<Tensor> {
        let x = x.pad_with_zeros(2, ph, ph)?.pad_with_zeros(3, pw, pw)?;
        Ok(x.contiguous()?.conv2d(&w.contiguous()?, 0, 1, 1, 1)?)
    };
    let swap = |x: &Tensor| -> Result<Tensor> {
        Ok(x.flip(&[2, 3])?.permute((1, 0, 2, 3))?.contiguous()?)
    };
    let w = swap(&conv(&swap(w1)?, w2, kh - 1, kw - 1)?)?;
    let weight = conv(&swap(&w)?, w3, 0, 0)?;
    let weight = swap(&weight)?;

    let column = |bias: &Tensor| bias.reshape((1, (), 1, 1));
    let b = (w2.broadcast_mul(&column(c0.bias().ok_or_else(missing_bias)?)?)?)
        .sum([1, 2, 3])?
        .add(c1.bias().ok_or_else(missing_bias)?)?;
    let bias = (w3.broadcast_mul(&column(&b)?)?)
        .sum([1, 2, 3])?
        .add(c2.bias().ok_or_else(missing_bias)?)?;

    let sk_w = sk.weight();
    let sk_w = sk_w
        .pad_with_zeros(3, (kw - 1) / 2, (kw - 1) / 2)?
        .pad_with_zeros(2, (kh - 1) / 2, (kh - 1) / 2)?;
    let sk_b = sk.bias().ok_or_else(missing_bias)?;
    Ok(((weight + sk_w)?, (bias + sk_b)?))
}

fn missing_bias() -> crate::ExportError {
    unsupported("Missing convolution bias")
}

/// `ConvNXC(...) if rep else DOConv2d(...)`.
#[derive(Debug)]
pub enum Conv {
    ConvNXC(Box<ConvNXC>),
    DOConv2d(Box<DOConv2d>),
}

impl Conv {
    /// A square kernel; `nxc_out` and `do_out` differ only where Resselt's
    /// DySample branch passes different widths to the two classes.
    fn new(
        rep: bool,
        c_in: usize,
        (nxc_out, do_out): (usize, usize),
        kernel_size: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let kernel = [kernel_size; 2];
        Ok(if rep {
            Self::ConvNXC(Box::new(ConvNXC::new(c_in, nxc_out, kernel, vb)?))
        } else {
            Self::DOConv2d(Box::new(DOConv2d::new(c_in, do_out, kernel, None, vb)?))
        })
    }

    /// The convolution the module runs in eval mode.
    pub fn eval_conv(&self) -> &Conv2d {
        match self {
            Self::ConvNXC(conv) => &conv.eval_conv,
            Self::DOConv2d(conv) => &conv.eval_conv,
        }
    }

    fn eval(&mut self) -> Result<()> {
        match self {
            Self::ConvNXC(conv) => conv.update_params(),
            Self::DOConv2d(conv) => conv.update_eval(),
        }
    }
}

/// `PA`: pixel attention, `Sequential(conv, Sigmoid)`.
#[derive(Debug)]
pub struct PA {
    pub conv: Conv,
}

/// SMoSR's own `DySample`, with a configurable end kernel.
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
        let cfg = Conv2dConfig::default();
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

/// A child of an `nn.Sequential`.
#[derive(Debug)]
pub enum Layer {
    Conv(Conv),
    PA(PA),
    DySample(Box<DySample>),
    PixelShuffle(usize),
    /// `nn.Upsample(scale_factor=...)`.
    Upsample(usize),
    LeakyReLU,
    SiLU,
}

impl Layer {
    /// The eval-mode convolution of a `ConvNXC`/`DOConv2d` layer.
    pub fn conv(&self) -> Option<&Conv2d> {
        match self {
            Self::Conv(conv) => Some(conv.eval_conv()),
            _ => None,
        }
    }

    fn eval(&mut self) -> Result<()> {
        match self {
            Self::Conv(conv) => conv.eval(),
            Self::PA(pa) => pa.conv.eval(),
            _ => Ok(()),
        }
    }
}

/// `Smb`: `body` is `Sequential(conv, SiLU, conv, SiLU, conv)`.
#[derive(Debug)]
pub struct Smb {
    /// `None` is `nn.Identity`.
    pub short: Option<Conv2d>,
    pub body: [Layer; 5],
}

impl Smb {
    fn new(
        in_channels: usize,
        out_channels: Option<usize>,
        rep: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let out_channels = out_channels.unwrap_or(in_channels);
        let short = if in_channels == out_channels {
            None
        } else {
            Some(conv2d(
                in_channels,
                out_channels,
                1,
                padding(0),
                vb.pp("short"),
            )?)
        };
        let body = vb.pp("body");
        let conv = |c_in, c_out, i| -> Result<Layer> {
            let conv = Conv::new(rep, c_in, (c_out, c_out), 3, body.pp(i))?;
            Ok(Layer::Conv(conv))
        };
        Ok(Self {
            short,
            body: [
                conv(in_channels, out_channels, 0)?,
                Layer::SiLU,
                conv(out_channels, out_channels, 2)?,
                Layer::SiLU,
                conv(out_channels, out_channels * 2, 4)?,
            ],
        })
    }

    fn eval(&mut self) -> Result<()> {
        self.body.iter_mut().try_for_each(Layer::eval)
    }
}

/// The `nn.Sequential` that `UniUpsampleV4_light` builds, with its
/// `MetaUpsample` buffer. Children are named by their index.
#[derive(Debug)]
pub struct Upsampler {
    pub layers: Vec<Layer>,
    pub meta_upsample: Tensor,
}

/// How `UniUpsampleV4_light` splits a scale: `scale & (scale - 1) == 0`
/// repeats a 2x step `log2(scale)` times, and 3 is a single step.
enum Steps {
    Doublings(u32),
    Triple,
}

impl Steps {
    fn new(scale: usize) -> Result<Self> {
        match scale {
            // `math.log2(0)` raises.
            0 => Err(unsupported("math domain error")),
            s if s.is_power_of_two() => Ok(Self::Doublings(s.ilog2())),
            3 => Ok(Self::Triple),
            s => Err(unsupported(format!(
                "scale {s} is not supported. Supported scales: 2^n and 3."
            ))),
        }
    }
}

struct Sequential<'a> {
    vb: VarBuilder<'a>,
    rep: bool,
    layers: Vec<Layer>,
}

impl Sequential<'_> {
    fn conv(&mut self, c_in: usize, c_out: usize, kernel_size: usize) -> Result<()> {
        self.conv_widths(c_in, (c_out, c_out), kernel_size)
    }

    fn conv_widths(
        &mut self,
        c_in: usize,
        widths: (usize, usize),
        kernel_size: usize,
    ) -> Result<()> {
        let vb = self.vb.pp(self.layers.len());
        let conv = Conv::new(self.rep, c_in, widths, kernel_size, vb)?;
        self.layers.push(Layer::Conv(conv));
        Ok(())
    }

    fn pa(&mut self, dim: usize) -> Result<()> {
        let vb = self.vb.pp(self.layers.len()).pp("conv").pp(0);
        let conv = Conv::new(self.rep, dim, (dim, dim), 1, vb)?;
        self.layers.push(Layer::PA(PA { conv }));
        Ok(())
    }
}

impl Upsampler {
    /// `UniUpsampleV4_light`.
    #[allow(clippy::too_many_arguments)]
    fn new(
        upsample: SampleMod,
        scale: usize,
        in_dim: usize,
        out_dim: usize,
        mid_dim: usize,
        group: usize,
        dysample_end_kernel: usize,
        rep: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let mut in_dim = in_dim;
        let mut m = Sequential {
            vb: vb.clone(),
            rep,
            layers: Vec::new(),
        };
        match upsample {
            _ if scale == 1 => m.conv(in_dim, out_dim, 3)?,
            SampleMod::Conv => m.conv(in_dim, out_dim, 3)?,
            SampleMod::PixelShuffleDirect => {
                m.conv(in_dim, out_dim * scale * scale, 3)?;
                m.layers.push(Layer::PixelShuffle(scale));
            }
            SampleMod::PixelShuffle => {
                m.conv(in_dim, mid_dim, 3)?;
                m.layers.push(Layer::LeakyReLU);
                match Steps::new(scale)? {
                    Steps::Doublings(n) => {
                        for _ in 0..n {
                            m.conv(mid_dim, mid_dim * 4, 3)?;
                            m.layers.push(Layer::PixelShuffle(2));
                        }
                    }
                    Steps::Triple => {
                        m.conv(mid_dim, mid_dim * 9, 3)?;
                        m.layers.push(Layer::PixelShuffle(3));
                    }
                }
                m.conv(mid_dim, out_dim, 3)?;
            }
            SampleMod::NearestConv => {
                match Steps::new(scale)? {
                    Steps::Doublings(n) => {
                        for _ in 0..n {
                            m.conv(in_dim, in_dim, 3)?;
                            m.layers.extend([Layer::Upsample(2), Layer::LeakyReLU]);
                        }
                    }
                    Steps::Triple => {
                        m.conv(in_dim, in_dim, 3)?;
                        m.layers.extend([Layer::Upsample(3), Layer::LeakyReLU]);
                    }
                }
                m.conv(in_dim, in_dim, 3)?;
                m.layers.push(Layer::LeakyReLU);
                m.conv(in_dim, out_dim, 3)?;
            }
            SampleMod::DySample => {
                if mid_dim != in_dim {
                    // Resselt gives `ConvNXC` the output width and `DOConv2d` the middle one.
                    m.conv_widths(in_dim, (out_dim, mid_dim), 3)?;
                    m.layers.push(Layer::LeakyReLU);
                }
                let dysample = DySample::new(
                    mid_dim,
                    out_dim,
                    scale,
                    group,
                    dysample_end_kernel,
                    vb.pp(m.layers.len()),
                )?;
                m.layers.push(Layer::DySample(Box::new(dysample)));
            }
            SampleMod::PaUp => {
                let steps = match Steps::new(scale)? {
                    Steps::Doublings(n) => n,
                    Steps::Triple => 1,
                };
                let factor = if scale == 3 { 3 } else { 2 };
                for _ in 0..steps {
                    m.layers.push(Layer::Upsample(factor));
                    m.conv(in_dim, mid_dim, 3)?;
                    m.pa(mid_dim)?;
                    m.layers.push(Layer::LeakyReLU);
                    m.conv(mid_dim, mid_dim, 3)?;
                    m.layers.push(Layer::LeakyReLU);
                    in_dim = mid_dim;
                }
                m.conv(mid_dim, out_dim, 3)?;
            }
        }
        let index = SAMPLE_MODS
            .iter()
            .position(|u| *u == upsample)
            .unwrap_or_default();
        uint8_buffer(&[
            254,
            index,
            scale,
            in_dim,
            out_dim,
            mid_dim,
            group,
            usize::from(rep),
        ])?;
        Ok(Self {
            layers: m.layers,
            meta_upsample: vb.get(8, "MetaUpsample")?,
        })
    }
}

/// `SMoSR`.
#[derive(Debug)]
pub struct SMoSR {
    pub short: Conv2d,
    pub blocks_1: [Smb; 2],
    pub blocks_2: Vec<Smb>,
    /// `Sequential(Smb, ConvNXC | DOConv2d)`.
    pub end_block: (Smb, Conv),
    pub upsampler: Upsampler,
    /// `scale * 2`: the border cropped from the output.
    pub scale: usize,
}

impl SMoSR {
    pub fn new(a: Args, vb: VarBuilder) -> Result<Self> {
        let (dim, rep) = (a.dim, a.rep);
        let rgb_skip = a.in_ch * a.scale * a.scale;
        let blocks_1 = vb.pp("blocks_1");
        let blocks_2 = vb.pp("blocks_2");
        let end_block = vb.pp("end_block");
        Ok(Self {
            short: conv2d(a.in_ch, rgb_skip, 1, padding(0), vb.pp("short"))?,
            blocks_1: [
                Smb::new(a.in_ch, Some(dim), rep, blocks_1.pp(0))?,
                Smb::new(dim, None, rep, blocks_1.pp(1))?,
            ],
            blocks_2: (0..a.n_mb)
                .map(|i| Smb::new(dim, None, rep, blocks_2.pp(i)))
                .collect::<Result<_>>()?,
            end_block: (
                Smb::new(dim, None, rep, end_block.pp(0))?,
                Conv::new(rep, dim, (dim, dim), 3, end_block.pp(1))?,
            ),
            upsampler: Upsampler::new(
                a.upsampler,
                a.scale,
                dim + rgb_skip,
                a.out_ch,
                a.upsampler_mid_dim,
                4,
                a.d_kernel,
                rep,
                vb.pp("upsampler"),
            )?,
            scale: a.scale * 2,
        })
    }

    /// `model.to(torch.float64).eval()`: every `ConvNXC` and `DOConv2d` fuses
    /// into its `eval_conv`, in float64.
    pub fn eval(&mut self) -> Result<()> {
        for block in self.blocks_1.iter_mut().chain(&mut self.blocks_2) {
            block.eval()?;
        }
        self.end_block.0.eval()?;
        self.end_block.1.eval()?;
        self.upsampler.layers.iter_mut().try_for_each(Layer::eval)
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, Module};

    use super::*;

    /// A deterministic pseudo-random state for the entries.
    fn state(entries: &[(String, Vec<usize>)]) -> State {
        let mut seed = 12345u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        entries
            .iter()
            .map(|(name, shape)| {
                let count: usize = shape.iter().product();
                let values: Vec<f32> = (0..count).map(|_| next()).collect();
                let tensor =
                    Tensor::from_vec(values, shape.as_slice(), &Device::Cpu).expect("tensor");
                (name.clone(), tensor)
            })
            .collect()
    }

    fn doconv(prefix: &str, c_in: usize, c_out: usize, k: usize) -> Vec<(String, Vec<usize>)> {
        let mut entries = vec![
            ("mul", vec![1]),
            ("W", vec![c_out, c_in, k * k]),
            ("bias", vec![c_out]),
            ("eval_conv.weight", vec![c_out, c_in, k, k]),
            ("eval_conv.bias", vec![c_out]),
        ];
        if k > 1 {
            entries.push(("D", vec![c_in, k * k, k * k]));
            entries.push(("d_diag", vec![c_in, k * k, k * k]));
        }
        entries
            .into_iter()
            .map(|(name, shape)| (format!("{prefix}.{name}"), shape))
            .collect()
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> f64 {
        (a - b)
            .and_then(|d| d.abs()?.flatten_all()?.max(0)?.to_scalar::<f64>())
            .expect("diff")
    }

    #[test]
    fn identity_d_diag_makes_dow_the_reshaped_w() {
        let mut entries = doconv("x", 2, 3, 3);
        entries.retain(|(name, _)| name != "x.D");
        let mut state = state(&entries);
        state.insert(
            "x.D".into(),
            Tensor::zeros((2, 9, 9), DType::F32, &Device::Cpu).expect("zeros"),
        );
        let eye = Tensor::eye(9, DType::F32, &Device::Cpu).expect("eye");
        state.insert(
            "x.d_diag".into(),
            eye.broadcast_as((2, 9, 9))
                .expect("broadcast")
                .contiguous()
                .expect("copy"),
        );
        let sd = StateDict::new(&state);
        let conv = DOConv2d::new(2, 3, [3, 3], None, sd.vb().pp("x")).expect("conv");
        let w = f64(&conv.w)
            .expect("w")
            .reshape((3, 2, 3, 3))
            .expect("reshape");
        assert!(max_diff(&conv.dow().expect("dow"), &w) < 1e-12);
    }

    #[test]
    fn fused_conv_nxc_matches_its_branches() {
        let (c_in, c_out) = (2, 3);
        let mut entries = doconv("sk", c_in, c_out, 1);
        entries.extend(doconv("conv.0", c_in, 2 * c_in, 1));
        entries.extend(doconv("conv.1", 2 * c_in, 2 * c_out, 3));
        entries.extend(doconv("conv.2", 2 * c_out, c_out, 1));
        entries.push(("eval_conv.weight".into(), vec![c_out, c_in, 3, 3]));
        entries.push(("eval_conv.bias".into(), vec![c_out]));
        let state = state(&entries);
        let sd = StateDict::new(&state);
        let mut conv = ConvNXC::new(c_in, c_out, [3, 3], sd.vb()).expect("conv");
        sd.finish().expect("every tensor is used");
        conv.update_params().expect("fuse");

        // `forward_train`: pad, the three convolutions, plus the shortcut.
        let x = Tensor::randn(0f64, 1f64, (1, c_in, 6, 5), &Device::Cpu).expect("x");
        let padded = x
            .pad_with_zeros(2, 1, 1)
            .and_then(|x| x.pad_with_zeros(3, 1, 1))
            .expect("pad");
        let body = conv
            .conv
            .iter()
            .fold(padded, |x, c| c.eval_conv.forward(&x).expect("conv"));
        let expected = (body + conv.sk.eval_conv.forward(&x).expect("sk")).expect("sum");
        let fused = conv.eval_conv.forward(&x).expect("fused");
        assert_eq!(fused.dtype(), DType::F64);
        assert!(max_diff(&fused, &expected) < 1e-12);
    }
}
