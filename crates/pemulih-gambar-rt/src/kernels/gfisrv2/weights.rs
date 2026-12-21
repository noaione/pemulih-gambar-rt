//! Weight repacking from the package layout to the device layouts.

#[cfg(feature = "cuda")]
use super::network::{Filter, Network};
use super::{BAND, CHANNELS, FOURIER, HIDDEN};
#[cfg(feature = "cuda")]
use super::{BLOCKS, FREQ_LANES, RGB_LANES, SCALE};
#[cfg(feature = "cuda")]
use pemulih_gambar_common::float_to_half;

pub(super) fn block_canon(block_index: usize) -> [usize; HIDDEN] {
    let mut map = [0usize; HIDDEN];
    for (k, slot) in map.iter_mut().take(HIDDEN - CHANNELS).enumerate() {
        *slot = k;
    }
    let mut offset = 0usize;
    for slot in 0..4 {
        let kind = (slot + block_index) % 4;
        if kind == 0 {
            for c in 0..FOURIER {
                map[80 + offset + c] = 80 + c;
            }
            offset += FOURIER;
        } else {
            let base = 80 + FOURIER + (kind - 1) * BAND;
            for c in 0..BAND {
                map[80 + offset + c] = base + c;
            }
            offset += BAND;
        }
    }
    map
}

#[cfg(feature = "cuda")]
fn read_f32(slice: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes(std::array::from_fn(|i| slice[off + i]))
}

#[cfg(feature = "cuda")]
fn write_f32(slice: &mut [u8], idx: usize, val: f32) {
    let off = idx * 4;
    slice[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[cfg(feature = "cuda")]
fn write_u16(slice: &mut [u8], idx: usize, val: u16) {
    let off = idx * 2;
    slice[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

#[cfg(feature = "cuda")]
fn pack_oihw_to_krsc_half<FOut, FIn>(
    dst_w: &mut [u8],
    dst_b: &mut [u8],
    src: &[u8],
    pack: &KrscPack,
    out_slot: FOut,
    in_slot: FIn,
) where
    FOut: Fn(usize) -> usize,
    FIn: Fn(usize) -> usize,
{
    let KrscPack {
        from,
        cin,
        cout,
        to_cin,
        taps,
    } = *pack;

    let src_w = &src[from.weight..];
    let src_b = &src[from.bias..];
    for o in 0..cout {
        let target_o = out_slot(o);
        write_f32(dst_b, target_o, read_f32(src_b, o));
        for i in 0..cin {
            let target_i = in_slot(i);
            for tap in 0..taps {
                let w = read_f32(src_w, (o * cin + i) * taps + tap);
                write_u16(
                    dst_w,
                    (target_o * taps + tap) * to_cin + target_i,
                    float_to_half(w),
                );
            }
        }
    }
}

#[cfg(feature = "cuda")]
fn pack_oihw_to_krsc_float(dst_w: &mut [u8], dst_b: &mut [u8], src: &[u8], pack: &KrscPack) {
    let KrscPack {
        from,
        cin,
        cout,
        to_cin,
        taps,
    } = *pack;

    let src_w = &src[from.weight..];
    let src_b = &src[from.bias..];
    for o in 0..cout {
        write_f32(dst_b, o, read_f32(src_b, o));
        for i in 0..cin {
            for tap in 0..taps {
                let w = read_f32(src_w, (o * cin + i) * taps + tap);
                write_f32(dst_w, (o * taps + tap) * to_cin + i, w);
            }
        }
    }
}

#[cfg(feature = "cuda")]
fn pack_swizzle16_expand(dst: &mut [u8], logical: &[u8]) {
    let ntile = 64usize;
    let mut stage = 0usize;
    for pass in 0..4 {
        for ks in 0..3 {
            for dy in 0..3 {
                let stage_base = stage * (3 * ntile * 16);
                for dx in 0..3 {
                    let tap = dy * 3 + dx;
                    let tap_base = stage_base + dx * (ntile * 16);
                    for row in 0..ntile {
                        let ch = pass * ntile + row;
                        let mask = (row >> 2) & 1;
                        for chunk in 0..2 {
                            let d = (tap_base + (row * 2 + (chunk ^ mask)) * 8) * 2;
                            let s = ((ch * 9 + tap) * CHANNELS + ks * 16 + chunk * 8) * 2;
                            dst[d..d + 16].copy_from_slice(&logical[s..s + 16]);
                        }
                    }
                }
                stage += 1;
            }
        }
    }
}

#[cfg(feature = "cuda")]
fn pack_swizzle16_project(dst: &mut [u8], logical: &[u8]) {
    let mut stage = 0usize;
    for ks in 0..(HIDDEN / 16) {
        for dy in 0..3 {
            let stage_base = stage * (3 * CHANNELS * 16);
            for dx in 0..3 {
                let tap = dy * 3 + dx;
                let tap_base = stage_base + dx * (CHANNELS * 16);
                for row in 0..CHANNELS {
                    let mask = (row >> 2) & 1;
                    for chunk in 0..2 {
                        let d = (tap_base + (row * 2 + (chunk ^ mask)) * 8) * 2;
                        let s = ((row * 9 + tap) * HIDDEN + ks * 16 + chunk * 8) * 2;
                        dst[d..d + 16].copy_from_slice(&logical[s..s + 16]);
                    }
                }
            }
            stage += 1;
        }
    }
}

#[cfg(feature = "cuda")]
fn pack_swizzle16_spectral_f16(dst: &mut [u8], logical: &[u8]) {
    for ks in 0..4 {
        let slice_base = ks * (FREQ_LANES * 16);
        for row in 0..FREQ_LANES {
            let mask = (row >> 2) & 1;
            for chunk in 0..2 {
                let d = (slice_base + (row * 2 + (chunk ^ mask)) * 8) * 2;
                let s = (row * FREQ_LANES + ks * 16 + chunk * 8) * 2;
                dst[d..d + 16].copy_from_slice(&logical[s..s + 16]);
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub(super) fn build_device_weights(
    from: &Network,
    to: &Network,
    src: &[u8],
    spectral_half: bool,
    fused_conv: bool,
) -> Vec<u8> {
    let mut out = vec![0u8; to.bytes];
    let id = |c: usize| c;

    let pack_filter_half =
        |out: &mut [u8], to_f: Filter, from_f: Filter, cin: usize, cout: usize, to_cin: usize| {
            assert!(to_f.bias >= to_f.weight + to_cin * cout * 9 * 2);
            let (w_slice, b_slice) = out.split_at_mut(to_f.bias);
            pack_oihw_to_krsc_half(
                &mut w_slice[to_f.weight..],
                b_slice,
                src,
                &KrscPack {
                    from: from_f,
                    cin,
                    cout,
                    to_cin,
                    taps: 9,
                },
                id,
                id,
            );
        };

    pack_filter_half(&mut out, to.first, from.first, 3, CHANNELS, RGB_LANES);

    for i in 0..BLOCKS {
        let s = &from.body[i];
        let d = &to.body[i];
        let canon = block_canon(i);
        out[d.norm.scale..d.norm.scale + CHANNELS * 4]
            .copy_from_slice(&src[s.norm.scale..s.norm.scale + CHANNELS * 4]);
        out[d.norm.offset..d.norm.offset + CHANNELS * 4]
            .copy_from_slice(&src[s.norm.offset..s.norm.offset + CHANNELS * 4]);

        if fused_conv {
            let mut logical = vec![0u8; 2 * HIDDEN * 9 * CHANNELS * 2];
            pack_oihw_to_krsc_half(
                &mut logical,
                &mut out[d.expand.bias..],
                src,
                &KrscPack {
                    from: s.expand,
                    cin: CHANNELS,
                    cout: 2 * HIDDEN,
                    to_cin: CHANNELS,
                    taps: 9,
                },
                |o| {
                    let is_value = o >= HIDDEN;
                    let k = if is_value { o - HIDDEN } else { o };
                    let c = canon[k];
                    8 * (c / 4) + if is_value { 4 } else { 0 } + (c % 4)
                },
                id,
            );
            pack_swizzle16_expand(&mut out[d.expand.weight..], &logical);
        } else {
            let (w_slice, b_slice) = out.split_at_mut(d.expand.bias);
            pack_oihw_to_krsc_half(
                &mut w_slice[d.expand.weight..],
                b_slice,
                src,
                &KrscPack {
                    from: s.expand,
                    cin: CHANNELS,
                    cout: 2 * HIDDEN,
                    to_cin: CHANNELS,
                    taps: 9,
                },
                |o| {
                    let is_value = o >= HIDDEN;
                    let k = if is_value { o - HIDDEN } else { o };
                    let c = canon[k];
                    if c < 80 {
                        8 * (c / 4) + if is_value { 4 } else { 0 } + (c % 4)
                    } else {
                        (if is_value { 208 } else { 160 }) + (c - 80)
                    }
                },
                id,
            );
        }

        out[d.fft.pre.scale..d.fft.pre.scale + 2 * FOURIER * 4]
            .copy_from_slice(&src[s.fft.pre.scale..s.fft.pre.scale + 2 * FOURIER * 4]);
        out[d.fft.pre.offset..d.fft.pre.offset + 2 * FOURIER * 4]
            .copy_from_slice(&src[s.fft.pre.offset..s.fft.pre.offset + 2 * FOURIER * 4]);
        out[d.fft.position.weight..d.fft.position.weight + 2 * FOURIER * 9 * 4].copy_from_slice(
            &src[s.fft.position.weight..s.fft.position.weight + 2 * FOURIER * 9 * 4],
        );
        out[d.fft.position.bias..d.fft.position.bias + 2 * FOURIER * 4]
            .copy_from_slice(&src[s.fft.position.bias..s.fft.position.bias + 2 * FOURIER * 4]);

        if spectral_half {
            let mut logical = vec![0u8; FREQ_LANES * FREQ_LANES * 2];
            pack_oihw_to_krsc_half(
                &mut logical,
                &mut out[d.fft.project.bias..],
                src,
                &KrscPack {
                    from: s.fft.project,
                    cin: 2 * FOURIER,
                    cout: 2 * FOURIER,
                    to_cin: FREQ_LANES,
                    taps: 1,
                },
                id,
                id,
            );
            pack_swizzle16_spectral_f16(&mut out[d.fft.project.weight..], &logical);
        } else {
            let (w_slice, b_slice) = out.split_at_mut(d.fft.project.bias);
            pack_oihw_to_krsc_float(
                &mut w_slice[d.fft.project.weight..],
                b_slice,
                src,
                &KrscPack {
                    from: s.fft.project,
                    cin: 2 * FOURIER,
                    cout: 2 * FOURIER,
                    to_cin: FREQ_LANES,
                    taps: 1,
                },
            );
        }

        out[d.fft.post.scale..d.fft.post.scale + FOURIER * 4]
            .copy_from_slice(&src[s.fft.post.scale..s.fft.post.scale + FOURIER * 4]);
        out[d.fft.post.offset..d.fft.post.offset + FOURIER * 4]
            .copy_from_slice(&src[s.fft.post.offset..s.fft.post.offset + FOURIER * 4]);

        for b in 0..3 {
            let taps = if b == 0 { 9 } else { 11 };
            out[d.bands[b].weight..d.bands[b].weight + BAND * taps * 4]
                .copy_from_slice(&src[s.bands[b].weight..s.bands[b].weight + BAND * taps * 4]);
            out[d.bands[b].bias..d.bands[b].bias + BAND * 4]
                .copy_from_slice(&src[s.bands[b].bias..s.bands[b].bias + BAND * 4]);
        }

        if fused_conv {
            let mut logical = vec![0u8; CHANNELS * 9 * HIDDEN * 2];
            pack_oihw_to_krsc_half(
                &mut logical,
                &mut out[d.project.bias..],
                src,
                &KrscPack {
                    from: s.project,
                    cin: HIDDEN,
                    cout: CHANNELS,
                    to_cin: HIDDEN,
                    taps: 9,
                },
                id,
                |k| canon[k],
            );
            pack_swizzle16_project(&mut out[d.project.weight..], &logical);
        } else {
            let (w_slice, b_slice) = out.split_at_mut(d.project.bias);
            pack_oihw_to_krsc_half(
                &mut w_slice[d.project.weight..],
                b_slice,
                src,
                &KrscPack {
                    from: s.project,
                    cin: HIDDEN,
                    cout: CHANNELS,
                    to_cin: HIDDEN,
                    taps: 9,
                },
                id,
                |k| canon[k],
            );
        }
        out[d.gamma..d.gamma + CHANNELS * 4].copy_from_slice(&src[s.gamma..s.gamma + CHANNELS * 4]);
    }

    pack_filter_half(
        &mut out,
        to.tail_expand,
        from.tail_expand,
        CHANNELS,
        2 * CHANNELS,
        CHANNELS,
    );
    pack_filter_half(
        &mut out,
        to.tail_project,
        from.tail_project,
        2 * CHANNELS,
        CHANNELS,
        2 * CHANNELS,
    );
    pack_filter_half(
        &mut out,
        to.last,
        from.last,
        CHANNELS,
        3 * (SCALE as usize) * (SCALE as usize),
        CHANNELS,
    );
    out
}

#[cfg(feature = "cuda")]
/// Source filter and channel layout for repacking OIHW weights to KRSC.
#[derive(Clone, Copy)]
struct KrscPack {
    from: Filter,
    cin: usize,
    cout: usize,
    /// Input channel stride of the packed filter.
    to_cin: usize,
    taps: usize,
}
