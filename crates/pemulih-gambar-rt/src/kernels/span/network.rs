//! Filter descriptors and weight layouts for the SPAN architecture.

use pemulih_gambar_common::float_to_half;
use pemulih_gambar_common::schema::SPAN_FILTERS;

use super::{BLOCKS, FEATURES};
use crate::error::{InferError, Result};

/// Positions in `Network::filters`; the blocks' filters sit in between.
pub(super) const CONV_1: usize = 0;
pub(super) const CONV_2: usize = 1 + 3 * BLOCKS;
pub(super) const CONV_CAT: usize = CONV_2 + 1;
pub(super) const UPSAMPLER: usize = CONV_2 + 2;

/// Dimensions come from `SPAN_FILTERS`, so their casts between `i32` and `usize` are exact.
#[derive(Clone, Copy, Default)]
pub(super) struct Filter {
    pub(super) cin: i32,
    pub(super) cout: i32,
    /// Kernel positions: 9, 1, or the 12 of `merge_conv_cat`.
    pub(super) taps: i32,
    pub(super) weight: usize,
    pub(super) bias: usize,
}

impl Filter {
    pub(super) const fn elements(self) -> usize {
        (self.cin * self.cout * self.taps) as usize
    }
}

/// `filters` is in `SPAN_FILTERS` order.
#[derive(Clone)]
pub(super) struct Network {
    pub(super) filters: [Filter; SPAN_FILTERS.len()],
    pub(super) bytes: usize,
}

impl Network {
    /// The package layout, which the FP32 path keeps apart from the axis order.
    pub(super) fn source() -> Self {
        Self::new(4, 1, SPAN_FILTERS.map(|(cin, cout, k)| (cin, cout, k * k)))
    }

    #[cfg(any(feature = "cuda", feature = "hip"))]
    /// Channels padded to the 16 lanes of a Tensor Core tile, with `conv_cat` merged into `conv_2`.
    pub(super) fn half() -> Self {
        let mut filters = SPAN_FILTERS.map(|(cin, cout, k)| (cin, cout, k * k));
        filters[CONV_2].2 = 12;
        filters[CONV_CAT].2 = 0;
        Self::new(2, 16, filters)
    }

    fn new(
        element_bytes: usize,
        lanes: usize,
        filters: [(usize, usize, usize); SPAN_FILTERS.len()],
    ) -> Self {
        let mut bytes = 0usize;
        let filters = filters.map(|(cin, cout, taps)| {
            let mut filter = Filter {
                cin: cin.next_multiple_of(lanes) as i32,
                cout: cout.next_multiple_of(lanes) as i32,
                taps: taps as i32,
                weight: bytes.next_multiple_of(256),
                bias: 0,
            };
            filter.bias = (filter.weight + filter.elements() * element_bytes).next_multiple_of(256);
            bytes = filter.bias + filter.cout as usize * 4;
            filter
        });
        Self { filters, bytes }
    }

    #[cfg(feature = "cuda")]
    /// OHWI package weights to the OIHW order of cuDNN and `mix_full`.
    pub(super) fn full_weights(&self, data: &[u8]) -> Vec<u8> {
        let mut result = data.to_vec();
        for filter in self.filters {
            let (taps, cin) = (filter.taps as usize, filter.cin as usize);
            for i in 0..filter.elements() {
                let (out, tap, in_c) = (i / (taps * cin), i / cin % taps, i % cin);
                let src = filter.weight + i * 4;
                let dst = filter.weight + ((out * cin + in_c) * taps + tap) * 4;
                result[dst..dst + 4].copy_from_slice(&data[src..src + 4]);
            }
        }
        result
    }

    /// The weight or bias values of the package starting at byte `at`.
    fn floats(data: &[u8], at: usize, count: usize) -> Vec<f32> {
        let bytes = data[at..at + count * 4].as_chunks::<4>().0;
        bytes.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    /// `conv_cat(concat[f, conv_2(x), b1, s])` as one layer: the slice of the 1x1 `conv_cat` that
    /// reads `conv_2` folds into the 3x3 weights, and the slices for `f`, `b1` and `s` become taps
    /// 9 to 11. Returns OHWI weights and the bias.
    pub(super) fn merge_conv_cat(&self, data: &[u8]) -> (Vec<f32>, Vec<f32>) {
        const C: usize = FEATURES as usize;
        let [(conv, conv_bias), (cat, cat_bias)] = [CONV_2, CONV_CAT].map(|i| {
            let filter = self.filters[i];
            (
                Self::floats(data, filter.weight, filter.elements()),
                Self::floats(data, filter.bias, C),
            )
        });
        let mut weight = Vec::with_capacity(C * 12 * C);
        let mut bias = Vec::with_capacity(C);
        for (row, cat_bias) in cat.as_chunks::<{ 4 * C }>().0.iter().zip(cat_bias) {
            let fold = |value: &dyn Fn(usize) -> f32| -> f64 {
                (0..C)
                    .map(|c| f64::from(row[C + c]) * f64::from(value(c)))
                    .sum()
            };
            weight.extend((0..9 * C).map(|i| fold(&|c| conv[c * 9 * C + i]) as f32));
            weight.extend_from_slice(&row[..C]);
            weight.extend_from_slice(&row[2 * C..]);
            bias.push((fold(&|c| conv_bias[c]) + f64::from(cat_bias)) as f32);
        }
        (weight, bias)
    }

    /// FP16 OHWI weights and FP32 biases for the HIP scalar kernels.
    #[allow(
        dead_code,
        reason = "used by HIP backend mostly, and can be unused if HIP disabled"
    )]
    pub(super) fn hip_weights(&self, source: &Network, data: &[u8]) -> Result<Vec<u8>> {
        let mut result = vec![0u8; self.bytes];
        for (index, (from, to)) in source.filters.into_iter().zip(self.filters).enumerate() {
            if to.taps == 0 {
                continue;
            }
            let (weight, bias) = if index == CONV_2 {
                source.merge_conv_cat(data)
            } else {
                (
                    Self::floats(data, from.weight, from.elements()),
                    Self::floats(data, from.bias, from.cout as usize),
                )
            };
            let (taps, from_cin) = (to.taps as usize, from.cin as usize);
            let (cin, source_cout) = (to.cin as usize, from.cout as usize);
            let expected = source_cout * taps * from_cin;
            if weight.len() != expected {
                return Err(InferError::InvalidArgument(
                    "Invalid SPAN weight shape for HIP".into(),
                ));
            }
            for (i, value) in weight.into_iter().enumerate() {
                let (out, tap, in_c) = (i / (taps * from_cin), i / from_cin % taps, i % from_cin);
                let half = float_to_half(value);
                if (half & 0x7fff) >= 0x7c00 {
                    return Err(InferError::InvalidArgument(
                        "SPAN weights exceed the finite FP16 range".into(),
                    ));
                }
                let dst = to.weight + ((out * taps + tap) * cin + in_c) * 2;
                result[dst..dst + 2].copy_from_slice(&half.to_le_bytes());
            }
            for (i, value) in bias.into_iter().enumerate() {
                result[to.bias + i * 4..][..4].copy_from_slice(&value.to_le_bytes());
            }
        }
        Ok(result)
    }

    #[cfg(feature = "cuda")]
    /// FP16 weights for the Tensor Core kernels:
    /// `[tap][16 input channels][output channel][8 swizzled halves]`.
    pub(super) fn half_weights(&self, source: &Network, data: &[u8]) -> Result<Vec<u8>> {
        let mut result = vec![0u8; self.bytes];
        for (index, (from, to)) in source.filters.into_iter().zip(self.filters).enumerate() {
            if to.taps == 0 {
                continue;
            }
            let (weight, bias) = if index == CONV_2 {
                source.merge_conv_cat(data)
            } else {
                (
                    Self::floats(data, from.weight, from.elements()),
                    Self::floats(data, from.bias, from.cout as usize),
                )
            };
            let (taps, from_cin) = (to.taps as usize, from.cin as usize);
            let (cin, cout) = (to.cin as usize, to.cout as usize);
            for (i, value) in weight.into_iter().enumerate() {
                let (out, tap, in_c) = (i / (taps * from_cin), i / from_cin % taps, i % from_cin);
                let half = float_to_half(value);
                if (half & 0x7fff) >= 0x7c00 {
                    return Err(InferError::InvalidArgument(
                        "SPAN weights exceed the finite FP16 range".into(),
                    ));
                }
                let chunk = (in_c / 8 % 2) ^ (out >> 2 & 1);
                let dst = ((tap * cin / 16 + in_c / 16) * cout + out) * 16 + chunk * 8 + in_c % 8;
                let at = to.weight + dst * 2;
                result[at..at + 2].copy_from_slice(&half.to_le_bytes());
            }
            for (i, value) in bias.into_iter().enumerate() {
                result[to.bias + i * 4..][..4].copy_from_slice(&value.to_le_bytes());
            }
        }
        Ok(result)
    }
}
