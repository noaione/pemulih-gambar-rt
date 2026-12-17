//! Weight packing for the shared convolution shaders and the fused cooperative-matrix kernels.

use half::f16;

use super::nhwc::WeightPrecision;
use crate::error::{InferError, Result};

/// A filter's byte offsets in the weight buffer.
#[derive(Clone, Copy, Default)]
pub(in crate::kernels) struct Offsets {
    pub weight: usize,
    pub bias: Option<usize>,
}

/// Little-endian FP32 values of a package section.
pub(in crate::kernels) fn read_f32(data: &[u8], at: usize, count: usize) -> Vec<f32> {
    let bytes = data[at..at + count * 4].as_chunks::<4>().0;
    bytes.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

pub(in crate::kernels) struct Packer {
    pub bytes: Vec<u8>,
    precision: WeightPrecision,
}

impl Packer {
    pub fn new(precision: WeightPrecision) -> Self {
        Self {
            bytes: Vec::new(),
            precision,
        }
    }

    fn start(&mut self) -> usize {
        let start = self.bytes.len().next_multiple_of(16);
        self.bytes.resize(start, 0);
        start
    }

    pub fn floats(&mut self, values: &[f32]) -> usize {
        let start = self.start();
        self.bytes
            .extend(values.iter().flat_map(|v| v.to_le_bytes()));
        start
    }

    fn halves(&mut self, values: impl Iterator<Item = f32>) -> Result<usize> {
        let start = self.start();
        for value in values {
            let half = f16::from_f32(value);
            if !half.is_finite() {
                return Err(InferError::InvalidArgument(
                    "Model weights exceed the finite FP16 range".into(),
                ));
            }
            self.bytes.extend_from_slice(&half.to_le_bytes());
        }
        Ok(start)
    }

    /// OHWI weights and a bias for the shared convolutions.
    pub fn conv(&mut self, weight: &[f32], bias: Option<&[f32]>) -> Result<Offsets> {
        let weight = if self.precision == WeightPrecision::Fp32 {
            self.floats(weight)
        } else {
            self.halves(weight.iter().copied())?
        };
        let bias = match bias {
            Some(bias) if self.precision == WeightPrecision::Fp16 => {
                Some(self.halves(bias.iter().copied())?)
            }
            Some(bias) => Some(self.floats(bias)),
            None => None,
        };
        Ok(Offsets { weight, bias })
    }

    /// Weights for the fused kernels, always FP16: `[tap][16-input plane][output][16 inputs]` from
    /// `weight(output, tap, input)`. The channel counts are multiples of 16.
    pub fn matrices(
        &mut self,
        taps: usize,
        cin: usize,
        cout: usize,
        weight: impl Fn(usize, usize, usize) -> f32,
    ) -> Result<usize> {
        self.halves((0..taps * cin * cout).map(|i| {
            let (tap, plane) = (i / (cin * cout), i / (16 * cout) % (cin / 16));
            weight(i / 16 % cout, tap, plane * 16 + i % 16)
        }))
    }

    /// [`Self::matrices`] and a bias, as 16 equal FP32 rows, for `common/matrix_conv.glsl`.
    pub fn matrix(
        &mut self,
        taps: usize,
        cin: usize,
        cout: usize,
        weight: impl Fn(usize, usize, usize) -> f32,
        bias: &[f32],
    ) -> Result<Offsets> {
        let weight = self.matrices(taps, cin, cout, weight)?;
        let bias = Some(self.floats(&bias.repeat(16)));
        Ok(Offsets { weight, bias })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_weights_group_inputs_in_planes() {
        let mut packer = Packer::new(WeightPrecision::Fp16);
        packer.floats(&[0.0]);
        let bias: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let at = packer
            .matrix(2, 32, 16, |o, t, i| ((o * 2 + t) * 32 + i) as f32, &bias)
            .unwrap();
        let half = |i: usize| {
            f16::from_le_bytes([
                packer.bytes[at.weight + 2 * i],
                packer.bytes[at.weight + 2 * i + 1],
            ])
            .to_f32()
        };
        assert_eq!(at.weight, 16);
        // Tap 1, plane 1, output 3, input 16 + 5.
        assert_eq!(
            half(((2 + 1) * 16 + 3) * 16 + 5),
            ((3 * 2 + 1) * 32 + 21) as f32
        );
        let row = read_f32(&packer.bytes, at.bias.unwrap() + 15 * 64, 16);
        assert_eq!(row, bias);
    }
}
