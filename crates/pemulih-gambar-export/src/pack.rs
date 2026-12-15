//! The weights section: tensors written one after another, each starting on
//! a 256-byte boundary, as the Python packers write them.

use candle_core::{DType, Tensor};
use half::f16;

use crate::{Result, unsupported};

pub const ALIGNMENT: usize = 256;

#[derive(Debug, Default)]
pub struct Weights {
    pub bytes: Vec<u8>,
    /// The byte offset of each tensor.
    pub offsets: Vec<usize>,
    /// The byte size of each tensor, without padding.
    pub sizes: Vec<usize>,
}

impl Weights {
    /// `tensor.to(torch.float32)`, rejecting NaN and infinity.
    pub fn f32(&mut self, tensor: &Tensor) -> Result<()> {
        let values = tensor
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        if !values.iter().all(|v| v.is_finite()) {
            return Err(unsupported("Non-finite parameter"));
        }
        self.write(values.iter().flat_map(|v| v.to_le_bytes()));
        Ok(())
    }

    /// `tensor.float().to(dtype)` for `F32` or `F16`, for the packers that do
    /// not check for NaN and infinity. Returns the tensor's byte offset.
    pub fn put(&mut self, tensor: &Tensor, dtype: DType) -> Result<usize> {
        let values = tensor
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        match dtype {
            DType::F32 => Ok(self.write(values.iter().flat_map(|v| v.to_le_bytes()))),
            DType::F16 => {
                Ok(self.write(values.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes())))
            }
            other => Err(unsupported(format!("Cannot pack {other:?} weights"))),
        }
    }

    /// Append raw bytes on a 256-byte boundary and return their byte offset.
    pub fn write(&mut self, data: impl IntoIterator<Item = u8>) -> usize {
        self.bytes
            .resize(self.bytes.len().next_multiple_of(ALIGNMENT), 0);
        let start = self.bytes.len();
        self.bytes.extend(data);
        self.offsets.push(start);
        self.sizes.push(self.bytes.len() - start);
        start
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    #[test]
    fn tensors_start_on_alignment_and_reject_nan() {
        let mut w = Weights::default();
        w.f32(&Tensor::new(&[1f32, 2., 3.], &Device::Cpu).expect("tensor"))
            .expect("f32");
        w.put(
            &Tensor::new(&[1f32], &Device::Cpu).expect("tensor"),
            DType::F16,
        )
        .expect("f16");
        assert_eq!(w.sizes, [12, 2]);
        assert_eq!(w.bytes.len(), ALIGNMENT + 2);
        assert_eq!(&w.bytes[ALIGNMENT..], f16::ONE.to_le_bytes());
        assert_eq!(w.offsets, [0, ALIGNMENT]);
        let nan = Tensor::new(&[f32::NAN], &Device::Cpu).expect("tensor");
        assert!(w.f32(&nan).is_err());
        // `put` keeps non-finite values and reports where the tensor starts.
        assert_eq!(w.put(&nan, DType::F32).expect("put"), 2 * ALIGNMENT);
    }
}
