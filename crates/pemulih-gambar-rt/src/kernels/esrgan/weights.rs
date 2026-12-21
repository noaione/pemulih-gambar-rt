//! FP16 OHWI weight packing for ESRGAN.

use super::network::Network;
#[cfg(any(feature = "cuda", feature = "hip"))]
use crate::error::{InferError, Result};
#[cfg(any(feature = "cuda", feature = "hip"))]
use pemulih_gambar_common::float_to_half;

#[cfg(any(feature = "cuda", feature = "hip"))]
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

#[allow(
    dead_code,
    reason = "used by HIP backend mostly, and can be unused if HIP disabled"
)]
fn write_f32(slice: &mut [u8], idx: usize, val: f32) {
    let off = idx * 4;
    slice[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

/// Pack package FP32 conv weights from OIHW to OHWI in place at the same offsets.
#[allow(
    dead_code,
    reason = "used by HIP backend mostly, and can be unused if HIP disabled"
)]
pub(super) fn pack_f32_weights(src: &Network, raw: &[u8]) -> Vec<u8> {
    let mut out = raw.to_vec();
    for entry in &src.entries {
        if !entry.is_conv {
            continue;
        }
        let base = &raw[entry.offset..entry.offset + entry.count * 4];
        let dst = &mut out[entry.offset..entry.offset + entry.count * 4];
        for o in 0..entry.cout {
            for tap in 0..9 {
                for i in 0..entry.cin {
                    let from = (o * entry.cin + i) * 9 + tap;
                    let to = (o * 9 + tap) * entry.cin + i;
                    write_f32(dst, to, read_f32(base, from));
                }
            }
        }
    }
    out
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn write_u16(slice: &mut [u8], idx: usize, val: u16) {
    let off = idx * 2;
    slice[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

#[cfg(any(feature = "cuda", feature = "hip"))]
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
        if d.tail_kind == 0 {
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
        if d.tail_kind != 0 {
            let dst_tail = &mut out[d.tail_offset..];
            if d.tail_kind == 1 {
                // Fold Nearest2x + Conv3x3(64->64) into 4 quadrants x 4 LR 2x2 taps,
                // stored as 8 K32 stages (tap*2 + ko_half) pre-swizzled via swizzle32.
                for dy in 0..2i32 {
                    for dx in 0..2i32 {
                        let q = (dy * 2 + dx) as usize;
                        for ty in 0..2i32 {
                            for tx in 0..2i32 {
                                let tap = (ty * 2 + tx) as usize;
                                for o in 0..64 {
                                    for i in 0..64 {
                                        let mut acc = 0.0f64;
                                        for ky in 0..3i32 {
                                            if (dy + ky - 1).div_euclid(2) != dy - 1 + ty {
                                                continue;
                                            }
                                            for kx in 0..3i32 {
                                                if (dx + kx - 1).div_euclid(2) != dx - 1 + tx {
                                                    continue;
                                                }
                                                let w_idx = (o * 64 + i) * 9
                                                    + (ky as usize) * 3
                                                    + (kx as usize);
                                                acc += f64::from(read_f32(in_f, w_idx));
                                            }
                                        }
                                        let ko_half = i / 32;
                                        let rem = i % 32;
                                        let chunk = rem / 8;
                                        let k_in = rem % 8;
                                        let swz = (o * 4 + (chunk ^ ((o >> 1) & 3))) * 8 + k_in;
                                        let stage = tap * 2 + ko_half;
                                        let idx_t = (q * 8 + stage) * 2048 + swz;
                                        write_u16(dst_tail, idx_t, checked_half(acc as f32)?);
                                    }
                                }
                            }
                        }
                    }
                }
            } else if d.tail_kind == 2 {
                // Pack hr_conv1 (64 -> 3 padded to 8) as 9 taps x 4 K16 chunks x swizzle16(o, chunk).
                for tap in 0..9 {
                    for ko in 0..4 {
                        for o in 0..3 {
                            for i in 0..16 {
                                let ci = ko * 16 + i;
                                let val = read_f32(in_f, (o * 64 + ci) * 9 + tap);
                                let chunk = i / 8;
                                let k_in = i % 8;
                                let swz = (o * 2 + (chunk ^ ((o >> 2) & 1))) * 8 + k_in;
                                let idx_t = (tap * 4 + ko) * 128 + swz;
                                write_u16(dst_tail, idx_t, checked_half(val)?);
                            }
                        }
                    }
                }
            } else if d.tail_kind == 3 || d.tail_kind == 4 {
                // Pack 3x3 conv weights (cin multiple of 32, cout in {32, 64}) as
                // (cin/32)*9 tap stages x swizzle32(o, chunk).
                let num_k32 = s.cin / 32;
                let tap_elems = d.cout * 32;
                for ks in 0..num_k32 {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let tap = ky * 3 + kx;
                            let stage_tap = ks * 9 + tap;
                            for o in 0..s.cout {
                                for i in 0..32 {
                                    let ci = ks * 32 + i;
                                    let val = read_f32(in_f, (o * s.cin + ci) * 9 + tap);
                                    let chunk = i / 8;
                                    let k_in = i % 8;
                                    let swz = (o * 4 + (chunk ^ ((o >> 1) & 3))) * 8 + k_in;
                                    let idx_t = stage_tap * tap_elems + swz;
                                    write_u16(dst_tail, idx_t, checked_half(val)?);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}
