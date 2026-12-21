//! Weight layout conversion for the FP32 cuDNN path and the FP16 Tensor Core path.

use pemulih_gambar_common::float_to_half;

use super::FEATURES;
use super::network::{Filter, Network};
use crate::error::{InferError, Result};

impl Network {
    pub(super) fn filters(&self) -> impl Iterator<Item = Filter> {
        [self.rgb, self.first_skip]
            .into_iter()
            .chain(self.blocks.into_iter().flatten())
            .chain([self.end, self.tail])
    }

    #[cfg(feature = "cuda")]
    /// FP32 OIHW weights for cuDNN.
    pub(super) fn full_weights(&self, source: &Network, data: &[u8]) -> Vec<u8> {
        let mut result = vec![0u8; self.bytes];
        for (from, to) in source.filters().zip(self.filters()) {
            let taps = (to.k * to.k) as usize;
            let cin = to.cin as usize;
            for out in 0..to.cout as usize {
                for in_c in 0..cin {
                    for tap in 0..taps {
                        let src = from.weight + ((out * taps + tap) * cin + in_c) * 4;
                        let dst = to.weight + ((out * cin + in_c) * taps + tap) * 4;
                        result[dst..dst + 4].copy_from_slice(&data[src..src + 4]);
                    }
                }
            }
            copy_bias(&mut result, to, data, from);
        }
        result
    }

    /// FP16 OHWI weights and FP32 biases for the HIP scalar/WMMA kernels.
    #[allow(
        dead_code,
        reason = "used by HIP backend mostly, and can be unused if HIP disabled"
    )]
    pub(super) fn hip_weights(
        &self,
        source: &Network,
        data: &[u8],
        half_source: bool,
    ) -> Result<Vec<u8>> {
        let mut result = vec![0u8; self.bytes];
        for (from, to) in source.filters().zip(self.filters()) {
            let taps = (to.k * to.k) as usize;
            let (cin, cout) = (to.cin as usize, to.cout as usize);
            for out in 0..cout {
                for tap in 0..taps {
                    for in_c in 0..cin {
                        let from_c = match (to.cin, in_c) {
                            (64, 0..48) => in_c + 12,
                            (64, 48..60) => in_c - FEATURES as usize,
                            _ => in_c,
                        };
                        if from_c >= from.cin as usize {
                            continue;
                        }
                        let src = (out * taps + tap) * from.cin as usize + from_c;
                        let half = if half_source {
                            let at = from.weight + src * 2;
                            u16::from_le_bytes([data[at], data[at + 1]])
                        } else {
                            let at = from.weight + src * 4;
                            float_to_half(f32::from_le_bytes(std::array::from_fn(|i| data[at + i])))
                        };
                        if (half & 0x7fff) >= 0x7c00 {
                            return Err(InferError::InvalidArgument(
                                "SMoSR weights exceed the finite FP16 range".into(),
                            ));
                        }
                        let dst = to.weight + ((out * taps + tap) * cin + in_c) * 2;
                        result[dst..dst + 2].copy_from_slice(&half.to_le_bytes());
                    }
                }
            }
            copy_bias(&mut result, to, data, from);
        }
        Ok(result)
    }

    #[cfg(feature = "cuda")]
    /// FP16 weights for the Tensor Core kernels: OHWI for 1x1 filters, and
    /// `[tap][16 input channels][output channel][8 swizzled halves]` for 3x3 filters.
    pub(super) fn half_weights(
        &self,
        source: &Network,
        data: &[u8],
        half_source: bool,
    ) -> Result<Vec<u8>> {
        let mut result = vec![0u8; self.bytes];
        for (from, to) in source.filters().zip(self.filters()) {
            let taps = (to.k * to.k) as usize;
            let (cin, cout) = (to.cin as usize, to.cout as usize);
            for out in 0..cout {
                for tap in 0..taps {
                    for in_c in 0..cin {
                        // The tail kernel reads the body before the RGB shortcut.
                        let from_c = match (to.cin, in_c) {
                            (64, 0..48) => in_c + 12,
                            (64, 48..60) => in_c - FEATURES as usize,
                            _ => in_c,
                        };
                        if from_c >= from.cin as usize {
                            continue;
                        }
                        let src = (out * taps + tap) * from.cin as usize + from_c;
                        let half = if half_source {
                            let at = from.weight + src * 2;
                            u16::from_le_bytes([data[at], data[at + 1]])
                        } else {
                            let at = from.weight + src * 4;
                            float_to_half(f32::from_le_bytes(std::array::from_fn(|i| data[at + i])))
                        };
                        if (half & 0x7fff) >= 0x7c00 {
                            return Err(InferError::InvalidArgument(
                                "SMoSR weights exceed the finite FP16 range".into(),
                            ));
                        }
                        let dst = if to.k == 1 {
                            out * cin + in_c
                        } else {
                            let chunk = (in_c / 8 % 2) ^ (out >> 2 & 1);
                            ((tap * cin / 16 + in_c / 16) * cout + out) * 16 + chunk * 8 + in_c % 8
                        };
                        let at = to.weight + dst * 2;
                        result[at..at + 2].copy_from_slice(&half.to_le_bytes());
                    }
                }
            }
            copy_bias(&mut result, to, data, from);
        }
        Ok(result)
    }
}

fn copy_bias(result: &mut [u8], to: Filter, data: &[u8], from: Filter) {
    let bytes = (to.cout as usize) * 4;
    result[to.bias..to.bias + bytes].copy_from_slice(&data[from.bias..from.bias + bytes]);
}
