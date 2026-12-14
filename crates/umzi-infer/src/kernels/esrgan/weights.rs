//! FP16 OHWI weight packing for ESRGAN.

use super::network::Network;
use crate::error::{InferError, Result};
use umzi_cuda::float_to_half;

fn checked_half(val: f32) -> Result<u16> {
    let h = float_to_half(val);
    if (h & 0x7fff) >= 0x7c00 {
        return Err(InferError::InvalidArgument(
            "ESRGAN weight exceeds the finite FP16 range".into(),
        ));
    }
    Ok(h)
}

fn read_f32(slice: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes(std::array::from_fn(|i| slice[off + i]))
}

fn write_u16(slice: &mut [u8], idx: usize, val: u16) {
    let off = idx * 2;
    slice[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

pub(super) fn pack_half_weights(src: &Network, dst: &Network, raw: &[u8]) -> Result<Vec<u8>> {
    let mut out = vec![0u8; dst.bytes];
    for idx in 0..src.entries.len() {
        let s = &src.entries[idx];
        let d = &dst.entries[idx];
        let in_f = &raw[s.offset..];
        if !s.is_conv {
            let nbytes = s.count * 4;
            out[d.offset..d.offset + nbytes].copy_from_slice(&in_f[..nbytes]);
            if d.half_offset != 0 {
                let dst_h = &mut out[d.half_offset..];
                for i in 0..s.count {
                    let h = checked_half(read_f32(in_f, i))?;
                    write_u16(dst_h, i, h);
                }
            }
            continue;
        }
        let dst_h = &mut out[d.offset..];
        for o in 0..s.cout {
            for tap in 0..9 {
                for i in 0..s.cin {
                    let val = read_f32(in_f, (o * s.cin + i) * 9 + tap);
                    let h = checked_half(val)?;
                    write_u16(dst_h, (o * 9 + tap) * d.cin + i, h);
                }
            }
        }
    }
    Ok(out)
}
