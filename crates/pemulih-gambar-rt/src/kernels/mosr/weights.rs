//! FP16 weight packing, including fused-gate layout and GPS folding.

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
            "MoSR weight exceeds the finite FP16 range".into(),
        ));
    }
    Ok(h)
}

fn read_f32(slice: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes(std::array::from_fn(|i| slice[off + i]))
}

fn write_f32(slice: &mut [u8], idx: usize, val: f32) {
    let off = idx * 4;
    slice[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn write_u16(slice: &mut [u8], idx: usize, val: u16) {
    let off = idx * 2;
    slice[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn pack_fused_fc1(
    dst_w: &mut [u8],
    dst_b: &mut [u8],
    src_w: &[u8],
    src_b: &[u8],
    dim: usize,
    hidden: usize,
) -> Result<()> {
    let plain = hidden - dim;
    for i in 0..plain {
        write_f32(dst_b, i, read_f32(src_b, i));
    }
    for i in 0..plain {
        write_f32(dst_b, plain + i, read_f32(src_b, hidden + i));
    }
    for i in 0..dim {
        write_f32(dst_b, 2 * plain + i, read_f32(src_b, hidden + plain + i));
    }
    for i in 0..dim {
        write_f32(dst_b, 2 * plain + dim + i, read_f32(src_b, plain + i));
    }

    let orig_out = |row: usize| -> usize {
        if row < plain {
            row
        } else if row < 2 * plain {
            hidden + (row - plain)
        } else if row < 2 * plain + dim {
            hidden + plain + (row - 2 * plain)
        } else {
            plain + (row - 2 * plain - dim)
        }
    };

    let cout = 2 * hidden;
    let mut stage = 0usize;
    for ks in 0..(dim / 16) {
        for dy in 0..3 {
            let stage_base = stage * (3 * cout * 16);
            for dx in 0..3 {
                let tap = dy * 3 + dx;
                let tap_base = stage_base + dx * (cout * 16);
                for row in 0..cout {
                    let co = orig_out(row);
                    let mask = (row >> 2) & 1;
                    for chunk in 0..2 {
                        let d = tap_base + (row * 2 + (chunk ^ mask)) * 8;
                        for hi in 0..8 {
                            let ci = ks * 16 + chunk * 8 + hi;
                            let h = checked_half(read_f32(src_w, (co * dim + ci) * 9 + tap))?;
                            write_u16(dst_w, d + hi, h);
                        }
                    }
                }
            }
            stage += 1;
        }
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn pack_fused_fc2(dst_w: &mut [u8], src_w: &[u8], dim: usize, hidden: usize) -> Result<()> {
    let ks_slices = hidden.div_ceil(16);
    let mut stage = 0usize;
    for ks in 0..ks_slices {
        for dy in 0..3 {
            let stage_base = stage * (3 * dim * 16);
            for dx in 0..3 {
                let tap = dy * 3 + dx;
                let tap_base = stage_base + dx * (dim * 16);
                for row in 0..dim {
                    let mask = (row >> 2) & 1;
                    for chunk in 0..2 {
                        let d = tap_base + (row * 2 + (chunk ^ mask)) * 8;
                        for hi in 0..8 {
                            let ci = ks * 16 + chunk * 8 + hi;
                            let h = if ci < hidden {
                                checked_half(read_f32(src_w, (row * hidden + ci) * 9 + tap))?
                            } else {
                                0
                            };
                            write_u16(dst_w, d + hi, h);
                        }
                    }
                }
            }
            stage += 1;
        }
    }
    Ok(())
}

/// Pack package FP32 dense conv weights from OIHW to OHWI at the same offsets.
/// Depthwise weights are already `[channel][tap]` in the package layout.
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
        let taps = entry.k * entry.k;
        for o in 0..entry.cout {
            for tap in 0..taps {
                for i in 0..entry.cin {
                    let from = (o * entry.cin + i) * taps + tap;
                    let to = (o * taps + tap) * entry.cin + i;
                    write_f32(dst, to, read_f32(base, from));
                }
            }
        }
    }
    out
}

#[cfg(any(feature = "cuda", feature = "hip"))]
pub(super) fn pack_half_weights(
    src: &Network,
    dst: &Network,
    raw: &[u8],
    fused_gate: bool,
    fold_gps: bool,
    dim: usize,
    hidden: usize,
) -> Result<Vec<u8>> {
    let mut out = vec![0u8; dst.bytes];
    let mut skip_offsets = Vec::new();

    if fused_gate {
        for b in 0..src.blocks.len() {
            let sb = &src.blocks[b];
            let db = &dst.blocks[b];
            let (dst_w, dst_b) = {
                let b_len = db.fc1.cout * 4;
                let w_off = db.fc1.weight;
                let b_off = db.fc1.bias;
                // fc1 bias comes immediately after fc1 weight (with alignment), so split safely.
                assert!(b_off >= w_off + 2 * db.fc1.cout * db.fc1.cin * 9);
                let (head, tail) = out.split_at_mut(b_off);
                pack_fused_fc1(
                    &mut head[w_off..],
                    &mut tail[..b_len],
                    &raw[sb.fc1.weight..],
                    &raw[sb.fc1.bias..],
                    dim,
                    hidden,
                )?;
                (w_off, b_off)
            };
            let _ = (dst_w, dst_b);
            pack_fused_fc2(
                &mut out[db.fc2.weight..],
                &raw[sb.fc2.weight..],
                dim,
                hidden,
            )?;
            let fc2_b_bytes = dim * 4;
            out[db.fc2.bias..db.fc2.bias + fc2_b_bytes]
                .copy_from_slice(&raw[sb.fc2.bias..sb.fc2.bias + fc2_b_bytes]);
            skip_offsets.push(sb.fc1.weight);
            skip_offsets.push(sb.fc1.bias);
            skip_offsets.push(sb.fc2.weight);
            skip_offsets.push(sb.fc2.bias);
        }
    }

    if fold_gps {
        let su = &src.upsample_conv;
        let du = &dst.upsample_conv;
        let ens = 8usize;
        let plane = su.cout / ens;
        let inv = 1.0f64 / (ens as f64);
        let src_w = &raw[su.weight..];
        let src_b = &raw[su.bias..];
        for c in 0..plane {
            let mut b_acc = 0.0f64;
            for k in 0..ens {
                b_acc += f64::from(read_f32(src_b, k * plane + c));
            }
            write_f32(&mut out[du.bias..], c, (b_acc * inv) as f32);
            for tap in 0..9 {
                for i in 0..dim {
                    let mut w_acc = 0.0f64;
                    for k in 0..ens {
                        let o = k * plane + c;
                        w_acc += f64::from(read_f32(src_w, (o * dim + i) * 9 + tap));
                    }
                    let h = checked_half((w_acc * inv) as f32)?;
                    write_u16(&mut out[du.weight..], (c * 9 + tap) * du.cin + i, h);
                }
            }
        }
        skip_offsets.push(su.weight);
        skip_offsets.push(su.bias);
    }

    for idx in 0..src.entries.len() {
        let s = &src.entries[idx];
        if skip_offsets.contains(&s.offset) {
            continue;
        }
        let d = &dst.entries[idx];
        let in_f = &raw[s.offset..];
        if !s.is_conv {
            let nbytes = s.count * 4;
            out[d.offset..d.offset + nbytes].copy_from_slice(&in_f[..nbytes]);
            continue;
        }
        let dst_h = &mut out[d.offset..];
        let taps = s.k * s.k;
        for o in 0..s.cout {
            for tap in 0..taps {
                for i in 0..s.cin {
                    let val = read_f32(in_f, ((o * s.cin + i) * taps) + tap);
                    let h = checked_half(val)?;
                    write_u16(dst_h, (o * taps + tap) * d.cin + i, h);
                }
            }
        }
    }
    Ok(out)
}
