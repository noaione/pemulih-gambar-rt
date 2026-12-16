//! Filter descriptors and weight layouts for the SPAN architecture.

use pemulih_gambar_common::schema::SPAN_FILTERS;
use pemulih_gambar_cuda::float_to_half;

use crate::error::{InferError, Result};

/// Dimensions come from `SPAN_FILTERS`, so their casts between `i32` and `usize` are exact.
#[derive(Clone, Copy, Default)]
pub(super) struct Filter {
    pub(super) cin: i32,
    pub(super) cout: i32,
    pub(super) k: i32,
    pub(super) weight: usize,
    pub(super) bias: usize,
}

impl Filter {
    pub(super) const fn elements(self) -> usize {
        (self.cin * self.cout * self.k * self.k) as usize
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
        Self::new(4, 1)
    }

    /// Channels padded to the 16 lanes of a Tensor Core tile.
    pub(super) fn half() -> Self {
        Self::new(2, 16)
    }

    fn new(element_bytes: usize, lanes: usize) -> Self {
        let mut bytes = 0usize;
        let filters = SPAN_FILTERS.map(|(cin, cout, k)| {
            let mut filter = Filter {
                cin: cin.next_multiple_of(lanes) as i32,
                cout: cout.next_multiple_of(lanes) as i32,
                k: k as i32,
                weight: bytes.next_multiple_of(256),
                bias: 0,
            };
            filter.bias = (filter.weight + filter.elements() * element_bytes).next_multiple_of(256);
            bytes = filter.bias + filter.cout as usize * 4;
            filter
        });
        Self { filters, bytes }
    }

    /// OHWI package weights to the OIHW order of cuDNN and `mix_full`.
    pub(super) fn full_weights(&self, data: &[u8]) -> Vec<u8> {
        let mut result = data.to_vec();
        for filter in self.filters {
            let (taps, cin) = ((filter.k * filter.k) as usize, filter.cin as usize);
            for i in 0..filter.elements() {
                let (out, tap, in_c) = (i / (taps * cin), i / cin % taps, i % cin);
                let src = filter.weight + i * 4;
                let dst = filter.weight + ((out * cin + in_c) * taps + tap) * 4;
                result[dst..dst + 4].copy_from_slice(&data[src..src + 4]);
            }
        }
        result
    }

    /// FP16 weights for the Tensor Core kernels:
    /// `[tap][16 input channels][output channel][8 swizzled halves]`.
    pub(super) fn half_weights(&self, source: &Network, data: &[u8]) -> Result<Vec<u8>> {
        let mut result = vec![0u8; self.bytes];
        for (from, to) in source.filters.into_iter().zip(self.filters) {
            let (taps, from_cin) = ((from.k * from.k) as usize, from.cin as usize);
            let (cin, cout) = (to.cin as usize, to.cout as usize);
            for i in 0..from.elements() {
                let (out, tap, in_c) = (i / (taps * from_cin), i / from_cin % taps, i % from_cin);
                let at = from.weight + i * 4;
                let half = float_to_half(f32::from_le_bytes(std::array::from_fn(|b| data[at + b])));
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
            let bytes = from.cout as usize * 4;
            result[to.bias..to.bias + bytes].copy_from_slice(&data[from.bias..from.bias + bytes]);
        }
        Ok(result)
    }
}
