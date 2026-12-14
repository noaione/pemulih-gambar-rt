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
        if d.winograd_offset != 0 {
            let dst_wino = &mut out[d.winograd_offset..];
            for o in 0..s.cout {
                for i in 0..s.cin {
                    let mut g = [[0.0f64; 3]; 3];
                    for (ky, row) in g.iter_mut().enumerate() {
                        for (kx, slot) in row.iter_mut().enumerate() {
                            *slot = f64::from(read_f32(in_f, (o * s.cin + i) * 9 + ky * 3 + kx));
                        }
                    }
                    let mut t = [[0.0f64; 3]; 4];
                    for c in 0..3 {
                        t[0][c] = g[0][c];
                        t[1][c] = 0.5 * (g[0][c] + g[1][c] + g[2][c]);
                        t[2][c] = 0.5 * (g[0][c] - g[1][c] + g[2][c]);
                        t[3][c] = g[2][c];
                    }
                    let k_outer = i / 16;
                    let k_inner = i % 16;
                    for (fy, t_row) in t.iter().enumerate() {
                        let u = [
                            t_row[0],
                            0.5 * (t_row[0] + t_row[1] + t_row[2]),
                            0.5 * (t_row[0] - t_row[1] + t_row[2]),
                            t_row[2],
                        ];
                        for (fx, &val) in u.iter().enumerate() {
                            let fr = fy * 4 + fx;
                            let idx_w = ((k_outer * 16 + fr) * d.cout + o) * 16 + k_inner;
                            write_u16(dst_wino, idx_w, checked_half(val as f32)?);
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}
