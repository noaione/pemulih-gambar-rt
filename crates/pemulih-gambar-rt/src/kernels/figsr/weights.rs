//! Weight conversion: FP16 packing and NCHW reordering of the packed parameters.

use pemulih_gambar_common::float_to_half;

use super::network::Network;
#[cfg(feature = "cuda")]
use super::{FEATURES, HIDDEN};
use crate::error::{InferError, Result};

/// 256 bytes per tap pair of the 13x13, 1x17 and 17x1 filters of one block.
#[cfg(feature = "cuda")]
const SPATIAL_WEIGHT_BYTES: usize = (85 + 9 + 9) * 256;
#[cfg(feature = "cuda")]
const PROJECT_WEIGHT_BYTES: usize = (HIDDEN * FEATURES * 9 * 2) as usize;

impl Network {
    pub(super) fn half_weights(&self, source: &Network, weights: &[u8]) -> Result<Vec<u8>> {
        let mut packed = vec![0u8; self.bytes];
        for (i, param) in self.parameters.iter().enumerate() {
            let src_off = source.parameters[i].offset;
            let dst_off = param.offset;
            if !param.is_filter {
                let len = param.count * 4;
                packed[dst_off..dst_off + len].copy_from_slice(&weights[src_off..src_off + len]);
                continue;
            }
            for j in 0..param.count {
                let val = f32::from_le_bytes(std::array::from_fn(|k| weights[src_off + j * 4 + k]));
                let half = float_to_half(val);
                if (half & 0x7fff) >= 0x7c00 {
                    return Err(InferError::InvalidArgument(
                        "FiGSR filter exceeds the finite FP16 range".into(),
                    ));
                }
                packed[dst_off + j * 2..dst_off + j * 2 + 2].copy_from_slice(&half.to_le_bytes());
            }
        }
        Ok(packed)
    }

    /// Byte offset of block `index` in the copy `push_kernel_weights` appends.
    #[cfg(feature = "cuda")]
    pub(super) const fn spatial_weights(&self, index: usize) -> usize {
        self.bytes.next_multiple_of(256) + index * (SPATIAL_WEIGHT_BYTES + PROJECT_WEIGHT_BYTES)
    }

    #[cfg(feature = "cuda")]
    pub(super) const fn project_weights(&self, index: usize) -> usize {
        self.spatial_weights(index) + SPATIAL_WEIGHT_BYTES
    }

    /// Appends the filters in the order the fused kernels read them, per block:
    /// - `spatial_branches`: tap pair, output, input pair, tap, input.
    /// - `project_residual`: slice of 16 inputs, tap, output, input.
    #[cfg(feature = "cuda")]
    pub(super) fn push_kernel_weights(&self, packed: &mut Vec<u8>) {
        packed.resize(self.spatial_weights(0), 0);
        for b in &self.blocks {
            for filter in [b.square, b.row, b.column] {
                let taps = (filter.kh * filter.kw) as usize;
                let (cout, cin) = (filter.cout as usize, filter.cin as usize);
                for first in (0..taps).step_by(2) {
                    for out in 0..cout {
                        for pair in (0..cin).step_by(2) {
                            for tap in [first, first + 1] {
                                let from = filter.weight + ((out * taps + tap) * cin + pair) * 2;
                                let value: [u8; 4] = if tap < taps {
                                    std::array::from_fn(|k| packed[from + k])
                                } else {
                                    [0; 4]
                                };
                                packed.extend_from_slice(&value);
                            }
                        }
                    }
                }
            }
            for slice in (0..HIDDEN as usize).step_by(16) {
                for tap in 0..9 {
                    for out in 0..FEATURES as usize {
                        let from =
                            b.project.weight + ((out * 9 + tap) * HIDDEN as usize + slice) * 2;
                        packed.extend_from_within(from..from + 32);
                    }
                }
            }
        }
        debug_assert_eq!(packed.len(), self.spatial_weights(self.blocks.len()));
    }

    #[cfg(feature = "cuda")]
    pub(super) fn nchw_body_weights(&self, source: &[u8]) -> Vec<u8> {
        let mut packed = source.to_vec();
        for b in &self.blocks {
            for filter in [b.expand, b.project] {
                let taps = (filter.kh * filter.kw) as usize;
                let cout = filter.cout as usize;
                let cin = filter.cin as usize;
                for out in 0..cout {
                    for in_c in 0..cin {
                        for tap in 0..taps {
                            let ohwi = (out * taps + tap) * cin + in_c;
                            let oihw = (out * cin + in_c) * taps + tap;
                            let src = filter.weight + ohwi * 4;
                            let dst = filter.weight + oihw * 4;
                            packed[dst..dst + 4].copy_from_slice(&source[src..src + 4]);
                        }
                    }
                }
            }
        }
        packed
    }
}
