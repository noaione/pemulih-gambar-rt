//! What the model ports need from `torch.nn` beyond candle-nn: a strict
//! `load_state_dict` as a [`VarBuilder`] backend, and `nn.Conv2d` with
//! rectangular kernels and padding.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError};

use candle_core::{DType, Device, Module, Shape, Tensor};
use candle_nn::var_builder::SimpleBackend;
use candle_nn::{Conv2dConfig, Init, VarBuilder};

use crate::checkpoint::State;
use crate::{Result, unsupported};

/// The dtype of a Resselt model: `load_state_dict` copies the checkpoint
/// into float32 parameters.
pub const DTYPE: DType = DType::F32;

type Used = Arc<Mutex<BTreeSet<String>>>;

/// Serves checkpoint tensors by name, failing on a missing name or a shape
/// mismatch, and records which names the model took.
struct Strict<'a> {
    state: &'a State,
    used: Used,
}

impl SimpleBackend for Strict<'_> {
    fn get(
        &self,
        shape: Shape,
        name: &str,
        _: Init,
        dtype: DType,
        dev: &Device,
    ) -> candle_core::Result<Tensor> {
        let tensor = self.get_unchecked(name, dtype, dev)?;
        if tensor.shape() != &shape {
            candle_core::bail!(
                "Size mismatch for {name}: the checkpoint has {:?}, the model {:?}",
                tensor.dims(),
                shape.dims()
            );
        }
        Ok(tensor)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> candle_core::Result<Tensor> {
        let tensor = self.state.get(name).ok_or_else(|| {
            candle_core::Error::Msg(format!("Missing key in state_dict: {name:?}"))
        })?;
        self.used
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(name.to_string());
        tensor.to_dtype(dtype)?.to_device(dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.state.contains_key(name)
    }
}

/// A checkpoint, read the way Resselt's `load` reads shapes, and loaded
/// strictly the way `nn.Module.load_state_dict` loads it.
pub struct StateDict<'a> {
    state: &'a State,
    used: Used,
}

impl<'a> StateDict<'a> {
    pub fn new(state: &'a State) -> Self {
        Self {
            state,
            used: Used::default(),
        }
    }

    /// The builder the model constructors load their parameters from.
    pub fn vb(&self) -> VarBuilder<'a> {
        let backend: Box<dyn SimpleBackend + 'a> = Box::new(Strict {
            state: self.state,
            used: self.used.clone(),
        });
        VarBuilder::from_backend(backend, DTYPE, Device::Cpu)
    }

    pub fn contains(&self, key: &str) -> bool {
        self.state.contains_key(key)
    }

    /// `state[key]`, failing like Python's `KeyError` when it is missing.
    pub fn tensor(&self, key: &str) -> Result<&'a Tensor> {
        let state: &'a State = self.state;
        state
            .get(key)
            .ok_or_else(|| unsupported(format!("Missing checkpoint tensor {key:?}")))
    }

    /// `state[key].shape`, failing like Python's `KeyError` when it is missing.
    pub fn shape(&self, key: &str) -> Result<&'a [usize]> {
        Ok(self.tensor(key)?.dims())
    }

    /// `state[key].shape[index]`, failing like Python's `IndexError` when the
    /// tensor has fewer dimensions.
    pub fn dim(&self, key: &str, index: usize) -> Result<usize> {
        let shape = self.shape(key)?;
        shape.get(index).copied().ok_or_else(|| {
            unsupported(format!(
                "{key} has shape {shape:?}, without dimension {index}"
            ))
        })
    }

    /// `state[key]` in its stored dtype, counted as loaded: for a buffer that
    /// `load` reads its config from and the model then overwrites.
    pub fn take(&self, key: &str) -> Result<Tensor> {
        let tensor = self.tensor(key)?.clone();
        self.used
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key.to_string());
        Ok(tensor)
    }

    /// Resselt's `get_seq_len`: one past the highest index `i` of `prefix.i.*`.
    pub fn seq_len(&self, prefix: &str) -> usize {
        let prefix = format!("{prefix}.");
        self.state
            .keys()
            .filter_map(|key| key.strip_prefix(&prefix))
            .filter_map(|rest| rest.split('.').next()?.parse::<usize>().ok())
            .max()
            .map_or(0, |last| last + 1)
    }

    /// Every checkpoint tensor was loaded into the model.
    pub fn finish(self) -> Result<()> {
        let used = self.used.lock().unwrap_or_else(PoisonError::into_inner);
        let unexpected: Vec<&String> = self
            .state
            .keys()
            .filter(|key| !used.contains(*key))
            .collect();
        if unexpected.is_empty() {
            Ok(())
        } else {
            Err(unsupported(format!(
                "Unexpected keys in state_dict: {unexpected:?}"
            )))
        }
    }
}

/// Python's `a // b`, failing like `ZeroDivisionError`.
pub fn floordiv(a: usize, b: usize) -> Result<usize> {
    a.checked_div(b)
        .ok_or_else(|| unsupported("Division by zero while reading the checkpoint shape"))
}

/// Python's `a / b`, failing like `ZeroDivisionError`.
pub fn truediv(a: usize, b: usize) -> Result<f64> {
    if b == 0 {
        return Err(unsupported(
            "Division by zero while reading the checkpoint shape",
        ));
    }
    Ok(a as f64 / b as f64)
}

/// Resselt's `pixelshuffle_scale`.
pub fn pixelshuffle_scale(size: usize, channels: usize) -> Result<usize> {
    Ok(floordiv(size, channels)?.isqrt())
}

/// Resselt's `dysample_scale`.
pub fn dysample_scale(size: usize) -> usize {
    (size / 8).isqrt()
}

/// `nn.Conv2d`: candle's convolution plus the settings its square
/// [`Conv2dConfig`] cannot hold. Stride, dilation and groups are in
/// [`Conv2d::config`].
#[derive(Debug, Clone)]
pub struct Conv2d {
    pub conv: candle_nn::Conv2d,
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: [usize; 2],
    pub padding: [usize; 2],
}

impl Conv2d {
    /// `nn.Conv2d(in_channels, out_channels, (kh, kw), padding=(ph, pw), ...)`,
    /// loading `weight` and, with `bias`, `bias` from `vb`.
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        padding: [usize; 2],
        cfg: Conv2dConfig,
        bias: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        // nn.Conv2d raises ValueError for these.
        if cfg.groups == 0
            || !in_channels.is_multiple_of(cfg.groups)
            || !out_channels.is_multiple_of(cfg.groups)
        {
            return Err(unsupported(format!(
                "{}: in_channels {in_channels} and out_channels {out_channels} must be divisible by groups {}",
                vb.prefix(),
                cfg.groups
            )));
        }
        let [kh, kw] = kernel_size;
        let weight = vb.get((out_channels, in_channels / cfg.groups, kh, kw), "weight")?;
        let bias = if bias {
            Some(vb.get(out_channels, "bias")?)
        } else {
            None
        };
        // candle pads both axes alike; uneven padding is applied in `forward`.
        let cfg = Conv2dConfig {
            padding: if padding[0] == padding[1] {
                padding[0]
            } else {
                0
            },
            ..cfg
        };
        Ok(Self {
            conv: candle_nn::Conv2d::new(weight, bias, cfg),
            in_channels,
            out_channels,
            kernel_size,
            padding,
        })
    }

    pub fn weight(&self) -> &Tensor {
        self.conv.weight()
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.conv.bias()
    }

    pub fn config(&self) -> &Conv2dConfig {
        self.conv.config()
    }
}

impl Module for Conv2d {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let [ph, pw] = self.padding;
        if ph == pw {
            return self.conv.forward(x);
        }
        let x = x.pad_with_zeros(2, ph, ph)?.pad_with_zeros(3, pw, pw)?;
        self.conv.forward(&x)
    }
}

/// `nn.Conv2d(in_channels, out_channels, kernel_size, ...)` with a square
/// kernel; `cfg.padding` pads both axes.
pub fn conv2d(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: Conv2dConfig,
    vb: VarBuilder,
) -> Result<Conv2d> {
    let padding = [cfg.padding; 2];
    Conv2d::new(
        in_channels,
        out_channels,
        [kernel_size; 2],
        padding,
        cfg,
        true,
        vb,
    )
}

/// [`conv2d`] with `bias=False`.
pub fn conv2d_no_bias(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: Conv2dConfig,
    vb: VarBuilder,
) -> Result<Conv2d> {
    let padding = [cfg.padding; 2];
    Conv2d::new(
        in_channels,
        out_channels,
        [kernel_size; 2],
        padding,
        cfg,
        false,
        vb,
    )
}

/// A [`Conv2dConfig`] with only `padding` set, for `nn.Conv2d(i, o, k, 1, padding)`.
pub fn padding(padding: usize) -> Conv2dConfig {
    Conv2dConfig {
        padding,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device};

    use super::*;

    fn state(entries: &[(&str, &[usize])]) -> State {
        entries
            .iter()
            .map(|(name, shape)| {
                let tensor = Tensor::ones(*shape, DType::F16, &Device::Cpu).expect("ones");
                (name.to_string(), tensor)
            })
            .collect()
    }

    #[test]
    fn strict_load_checks_keys_and_shapes() {
        let state = state(&[
            ("a.weight", &[4, 2, 1, 3]),
            ("a.bias", &[4]),
            ("seq.0.x", &[1]),
            ("seq.3.x", &[1]),
        ]);
        let sd = StateDict::new(&state);
        assert_eq!(sd.seq_len("seq"), 4);
        assert!(conv2d(2, 4, 3, padding(1), sd.vb().pp("a")).is_err());
        let grouped = Conv2dConfig {
            groups: 2,
            ..Default::default()
        };
        assert!(Conv2d::new(3, 4, [1, 3], [0, 1], grouped, true, sd.vb().pp("a")).is_err());
        let conv = Conv2d::new(
            2,
            4,
            [1, 3],
            [0, 1],
            Conv2dConfig::default(),
            true,
            sd.vb().pp("a"),
        )
        .expect("conv");
        assert_eq!(conv.weight().dtype(), DTYPE);
        let x = Tensor::ones((1, 2, 5, 5), DTYPE, &Device::Cpu).expect("x");
        assert_eq!(conv.forward(&x).expect("forward").dims(), [1, 4, 5, 5]);
        sd.vb().get(1, "seq.0.x").expect("seq.0");
        assert!(sd.finish().is_err(), "seq.3.x is unused");
    }
}
