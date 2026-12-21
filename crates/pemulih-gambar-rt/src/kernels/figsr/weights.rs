//! Weight conversion: FP16 packing and NCHW reordering of the packed parameters.

use pemulih_gambar_common::float_to_half;

use super::network::Network;
use crate::error::{InferError, Result};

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
