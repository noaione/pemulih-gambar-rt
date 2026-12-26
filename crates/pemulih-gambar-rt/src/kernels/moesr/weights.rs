//! Weight packing (swizzle/slot conversion), device weight layout, and the unfused weight fallback.

#[cfg(feature = "cuda")]
use std::sync::Arc;

use half::f16;
#[cfg(feature = "cuda")]
use pemulih_gambar_common::ModelPackage;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::DeviceBuffer;
#[cfg(feature = "cuda")]
use sha2::{Digest as Sha2Digest, Sha256};

use super::network::{Block, Filter, Network};
use super::{CHANNELS, FULL_HIDDEN, REDUCED_HIDDEN, RGB_LANES, SCALE, expand_width, lanes};
#[cfg(feature = "cuda")]
use super::{MoesrSession, SharedWeightBuffer};
#[cfg(feature = "cuda")]
use crate::error::{InferError, Result};

fn copy_weight_to_f16(dst: &mut [u8], src: &[u8], src_elem: usize) {
    if src_elem == 2 {
        dst[..2].copy_from_slice(&src[..2]);
    } else {
        let v = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
        dst[..2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
    }
}

fn copy_weight_to_f32(dst: &mut [u8], src: &[u8], src_elem: usize) {
    if src_elem == 4 {
        dst[..4].copy_from_slice(&src[..4]);
    } else {
        let v = f16::from_le_bytes([src[0], src[1]]).to_f32();
        dst[..4].copy_from_slice(&v.to_le_bytes());
    }
}

fn copy_weights_row_to_f16(dst: &mut [u8], src: &[u8], count: usize, src_elem: usize) {
    if src_elem == 2 {
        dst[..count * 2].copy_from_slice(&src[..count * 2]);
    } else {
        for i in 0..count {
            copy_weight_to_f16(&mut dst[i * 2..i * 2 + 2], &src[i * 4..i * 4 + 4], src_elem);
        }
    }
}

fn copy_dense_f32(
    out: &mut [u8],
    src: &[u8],
    to: Filter,
    from: Filter,
    elements: usize,
    src_elem: usize,
) {
    for i in 0..elements {
        copy_weight_to_f32(
            &mut out[to.weight + i * 4..to.weight + i * 4 + 4],
            &src[from.weight + i * src_elem..from.weight + (i + 1) * src_elem],
            src_elem,
        );
    }
}

fn copy_block_f32(
    out: &mut [u8],
    src: &[u8],
    target: &Block,
    source: &Block,
    hidden: usize,
    src_elem: usize,
) {
    out[target.norm_weight..target.norm_weight + CHANNELS * 4]
        .copy_from_slice(&src[source.norm_weight..source.norm_weight + CHANNELS * 4]);
    out[target.norm_bias..target.norm_bias + CHANNELS * 4]
        .copy_from_slice(&src[source.norm_bias..source.norm_bias + CHANNELS * 4]);
    copy_dense_f32(
        out,
        src,
        target.expand,
        source.expand,
        hidden * 2 * 9 * CHANNELS,
        src_elem,
    );
    out[target.expand.bias..target.expand.bias + hidden * 2 * 4]
        .copy_from_slice(&src[source.expand.bias..source.expand.bias + hidden * 2 * 4]);
    for (t, s, taps) in [
        (target.square, source.square, 9usize),
        (target.row, source.row, 11usize),
        (target.column, source.column, 11usize),
    ] {
        out[t.weight..t.weight + 8 * taps * 4]
            .copy_from_slice(&src[s.weight..s.weight + 8 * taps * 4]);
        out[t.bias..t.bias + 8 * 4].copy_from_slice(&src[s.bias..s.bias + 8 * 4]);
    }
    copy_dense_f32(
        out,
        src,
        target.project,
        source.project,
        hidden * CHANNELS * 9,
        src_elem,
    );
    out[target.project.bias..target.project.bias + CHANNELS * 4]
        .copy_from_slice(&src[source.project.bias..source.project.bias + CHANNELS * 4]);
    out[target.gamma..target.gamma + CHANNELS * 4]
        .copy_from_slice(&src[source.gamma..source.gamma + CHANNELS * 4]);
}

/// Packs MoESR weights into the natural unpadded FP32 layout described by `Network::fp32()`.
pub(super) fn fp32_weights(from: &Network, to: &Network, src: &[u8], src_elem: usize) -> Vec<u8> {
    let mut out = vec![0u8; to.bytes];
    copy_dense_f32(
        &mut out,
        src,
        to.first,
        from.first,
        3 * CHANNELS * 9,
        src_elem,
    );
    out[to.first.bias..to.first.bias + CHANNELS * 4]
        .copy_from_slice(&src[from.first.bias..from.first.bias + CHANNELS * 4]);
    for (fg, tg) in from.groups.iter().zip(&to.groups) {
        for (fb, tb) in fg.full.iter().zip(&tg.full) {
            copy_block_f32(&mut out, src, tb, fb, FULL_HIDDEN, src_elem);
        }
        copy_dense_f32(
            &mut out,
            src,
            tg.down,
            fg.down,
            CHANNELS * (CHANNELS / 4) * 9,
            src_elem,
        );
        out[tg.down.bias..tg.down.bias + (CHANNELS / 4) * 4]
            .copy_from_slice(&src[fg.down.bias..fg.down.bias + (CHANNELS / 4) * 4]);
        for (fb, tb) in fg.reduced.iter().zip(&tg.reduced) {
            copy_block_f32(&mut out, src, tb, fb, REDUCED_HIDDEN, src_elem);
        }
        copy_dense_f32(
            &mut out,
            src,
            tg.up,
            fg.up,
            CHANNELS * (4 * CHANNELS) * 9,
            src_elem,
        );
        out[tg.up.bias..tg.up.bias + (4 * CHANNELS) * 4]
            .copy_from_slice(&src[fg.up.bias..fg.up.bias + (4 * CHANNELS) * 4]);
    }
    copy_dense_f32(
        &mut out,
        src,
        to.last,
        from.last,
        CHANNELS * 3 * (SCALE as usize) * (SCALE as usize) * 9,
        src_elem,
    );
    out[to.last.bias..to.last.bias + 3 * (SCALE as usize) * (SCALE as usize) * 4].copy_from_slice(
        &src[from.last.bias..from.last.bias + 3 * (SCALE as usize) * (SCALE as usize) * 4],
    );
    out
}

fn copy_block_fp32_fused(
    out: &mut [u8],
    src: &[u8],
    target: &Block,
    source: &Block,
    hidden: usize,
    src_elem: usize,
) {
    out[target.norm_weight..target.norm_weight + CHANNELS * 4]
        .copy_from_slice(&src[source.norm_weight..source.norm_weight + CHANNELS * 4]);
    out[target.norm_bias..target.norm_bias + CHANNELS * 4]
        .copy_from_slice(&src[source.norm_bias..source.norm_bias + CHANNELS * 4]);

    // Expand weights: [pass (16 pairs), tap (0..9), ki (0..64), g(0..16)|v(16..32)].
    let passes = hidden.div_ceil(16);
    for pass in 0..passes {
        let p_dst = target.expand.weight + pass * 9 * CHANNELS * 32 * 4;
        for slot in 0..16 {
            let pair = pass * 16 + slot;
            if pair >= hidden {
                break;
            }
            for (co_off, dst_slot) in [(0usize, slot), (hidden, 16 + slot)] {
                let co = co_off + pair;
                for tap in 0..9 {
                    for ki in 0..CHANNELS {
                        let s_off =
                            source.expand.weight + ((co * 9 + tap) * CHANNELS + ki) * src_elem;
                        let d_off = p_dst + ((tap * CHANNELS + ki) * 32 + dst_slot) * 4;
                        copy_weight_to_f32(
                            &mut out[d_off..d_off + 4],
                            &src[s_off..s_off + src_elem],
                            src_elem,
                        );
                    }
                }
            }
        }
    }
    out[target.expand.bias..target.expand.bias + hidden * 2 * 4]
        .copy_from_slice(&src[source.expand.bias..source.expand.bias + hidden * 2 * 4]);

    for (t, s, taps) in [
        (target.square, source.square, 9usize),
        (target.row, source.row, 11usize),
        (target.column, source.column, 11usize),
    ] {
        out[t.weight..t.weight + 8 * taps * 4]
            .copy_from_slice(&src[s.weight..s.weight + 8 * taps * 4]);
        out[t.bias..t.bias + 8 * 4].copy_from_slice(&src[s.bias..s.bias + 8 * 4]);
    }

    // Project weights: [pass (0..2), tap (0..9), ki (0..hidden), co_in_pass (0..32)].
    for pass in 0..2 {
        let p_dst = target.project.weight + pass * 9 * hidden * 32 * 4;
        for c_sub in 0..32 {
            let co = pass * 32 + c_sub;
            for tap in 0..9 {
                for ki in 0..hidden {
                    let s_off = source.project.weight + ((co * 9 + tap) * hidden + ki) * src_elem;
                    let d_off = p_dst + ((tap * hidden + ki) * 32 + c_sub) * 4;
                    copy_weight_to_f32(
                        &mut out[d_off..d_off + 4],
                        &src[s_off..s_off + src_elem],
                        src_elem,
                    );
                }
            }
        }
    }
    out[target.project.bias..target.project.bias + CHANNELS * 4]
        .copy_from_slice(&src[source.project.bias..source.project.bias + CHANNELS * 4]);
    out[target.gamma..target.gamma + CHANNELS * 4]
        .copy_from_slice(&src[source.gamma..source.gamma + CHANNELS * 4]);
}

/// Packs MoESR weights for the fused strict-FP32 CUDA expand/gate/project kernels.
pub(super) fn fp32_fused_weights(
    from: &Network,
    to: &Network,
    src: &[u8],
    src_elem: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; to.bytes];
    copy_dense_f32(
        &mut out,
        src,
        to.first,
        from.first,
        3 * CHANNELS * 9,
        src_elem,
    );
    out[to.first.bias..to.first.bias + CHANNELS * 4]
        .copy_from_slice(&src[from.first.bias..from.first.bias + CHANNELS * 4]);
    for (fg, tg) in from.groups.iter().zip(&to.groups) {
        for (fb, tb) in fg.full.iter().zip(&tg.full) {
            copy_block_fp32_fused(&mut out, src, tb, fb, FULL_HIDDEN, src_elem);
        }
        copy_dense_f32(
            &mut out,
            src,
            tg.down,
            fg.down,
            CHANNELS * (CHANNELS / 4) * 9,
            src_elem,
        );
        out[tg.down.bias..tg.down.bias + (CHANNELS / 4) * 4]
            .copy_from_slice(&src[fg.down.bias..fg.down.bias + (CHANNELS / 4) * 4]);
        for (fb, tb) in fg.reduced.iter().zip(&tg.reduced) {
            copy_block_fp32_fused(&mut out, src, tb, fb, REDUCED_HIDDEN, src_elem);
        }
        copy_dense_f32(
            &mut out,
            src,
            tg.up,
            fg.up,
            CHANNELS * (4 * CHANNELS) * 9,
            src_elem,
        );
        out[tg.up.bias..tg.up.bias + (4 * CHANNELS) * 4]
            .copy_from_slice(&src[fg.up.bias..fg.up.bias + (4 * CHANNELS) * 4]);
    }
    copy_dense_f32(
        &mut out,
        src,
        to.last,
        from.last,
        CHANNELS * 3 * (SCALE as usize) * (SCALE as usize) * 9,
        src_elem,
    );
    out[to.last.bias..to.last.bias + 3 * (SCALE as usize) * (SCALE as usize) * 4].copy_from_slice(
        &src[from.last.bias..from.last.bias + 3 * (SCALE as usize) * (SCALE as usize) * 4],
    );
    out
}

fn copy_dense<FOut, FIn>(
    out: &mut [u8],
    src: &[u8],
    copy: &DenseCopy,
    out_slot: FOut,
    in_slot: FIn,
    src_elem: usize,
) where
    FOut: Fn(usize) -> usize,
    FIn: Fn(usize) -> usize,
{
    let DenseCopy {
        to,
        from,
        cin,
        cout,
        to_cin,
    } = *copy;

    for o in 0..cout {
        let target = out_slot(o);
        for tap in 0..9 {
            for i in 0..cin {
                let dst_off = to.weight + ((target * 9 + tap) * to_cin + in_slot(i)) * 2;
                let src_off = from.weight + ((o * 9 + tap) * cin + i) * src_elem;
                copy_weight_to_f16(
                    &mut out[dst_off..dst_off + 2],
                    &src[src_off..src_off + src_elem],
                    src_elem,
                );
            }
        }
        let dst_bias = to.bias + target * 4;
        let src_bias = from.bias + o * 4;
        out[dst_bias..dst_bias + 4].copy_from_slice(&src[src_bias..src_bias + 4]);
    }
}

fn pack_swizzle32_pass(
    dst: &mut [u8],
    logical: &[u8],
    total_ch: usize,
    ch_start: usize,
    ntile: usize,
) {
    for step in 0..18 {
        let tap = step / 2;
        let kh = step % 2;
        for row in 0..ntile {
            let ch = ch_start + row;
            if ch >= total_ch {
                continue;
            }
            let mask = (row >> 1) & 3;
            for chunk in 0..4 {
                let dst_off = ((step * ntile + row) * 4 + (chunk ^ mask)) * 8 * 2;
                let src_off = ((ch * 9 + tap) * 64 + kh * 32 + chunk * 8) * 2;
                dst[dst_off..dst_off + 16].copy_from_slice(&logical[src_off..src_off + 16]);
            }
        }
    }
}

fn pack_swizzle16_project(dst: &mut [u8], logical: &[u8], width: usize) {
    let slices = width / 16;
    for ks in 0..slices {
        for tap in 0..9 {
            for row in 0..CHANNELS {
                let mask = (row >> 2) & 1;
                for chunk in 0..2 {
                    let dst_off =
                        ((((ks * 9 + tap) * CHANNELS + row) * 2 + (chunk ^ mask)) * 8) * 2;
                    let src_off = ((row * 9 + tap) * width + ks * 16 + chunk * 8) * 2;
                    dst[dst_off..dst_off + 16].copy_from_slice(&logical[src_off..src_off + 16]);
                }
            }
        }
    }
}

const fn unfused_hidden_slot(k: usize, hidden: usize) -> usize {
    let branch = hidden - 24;
    if k >= branch { k - branch } else { 24 + k }
}

const fn fused_project_slot(k: usize, hidden: usize) -> usize {
    let plain = hidden - 24;
    if k < plain {
        k
    } else {
        lanes(hidden) - 24 + (k - plain)
    }
}

#[derive(Clone, Copy)]
struct PackOptions {
    hidden: usize,
    fused: bool,
    accumulate_fp16: bool,
    src_elem: usize,
}

fn pack_block(out: &mut [u8], src: &[u8], target: &Block, source: &Block, opts: PackOptions) {
    let PackOptions {
        hidden,
        fused,
        accumulate_fp16,
        src_elem,
    } = opts;
    let identity = |c: usize| c;
    let width = lanes(hidden);
    out[target.norm_weight..target.norm_weight + CHANNELS * 4]
        .copy_from_slice(&src[source.norm_weight..source.norm_weight + CHANNELS * 4]);
    out[target.norm_bias..target.norm_bias + CHANNELS * 4]
        .copy_from_slice(&src[source.norm_bias..source.norm_bias + CHANNELS * 4]);
    if !fused {
        copy_dense(
            out,
            src,
            &DenseCopy {
                to: target.expand,
                from: source.expand,
                cin: CHANNELS,
                cout: 2 * hidden,
                to_cin: CHANNELS,
            },
            |o| {
                let value = o >= hidden;
                let slot = unfused_hidden_slot(if value { o - hidden } else { o }, hidden);
                8 * (slot / 4) + if value { 4 } else { 0 } + (slot % 4)
            },
            identity,
            src_elem,
        );
    } else {
        let plain = hidden - 24;
        let plain_groups = plain.div_ceil(4);
        let total_ch = expand_width(hidden);
        let mut logical = vec![0u8; total_ch * 9 * CHANNELS * 2];
        for o in 0..(2 * hidden) {
            let value = o >= hidden;
            let k = if value { o - hidden } else { o };
            let g_idx = if k < plain {
                k / 4
            } else {
                plain_groups + (k - plain) / 4
            };
            let sub = if k < plain { k % 4 } else { (k - plain) % 4 };
            let ch = 8 * g_idx + if value { 4 } else { 0 } + sub;
            let row_elems = 9 * CHANNELS;
            let src_off = source.expand.weight + o * row_elems * src_elem;
            let dst_off = ch * row_elems * 2;
            copy_weights_row_to_f16(
                &mut logical[dst_off..dst_off + row_elems * 2],
                &src[src_off..src_off + row_elems * src_elem],
                row_elems,
                src_elem,
            );
            let dst_bias = target.expand.bias + ch * 4;
            let src_bias = source.expand.bias + o * 4;
            out[dst_bias..dst_bias + 4].copy_from_slice(&src[src_bias..src_bias + 4]);
        }
        let dst = &mut out[target.expand.weight..];
        if hidden == FULL_HIDDEN {
            if accumulate_fp16 {
                pack_swizzle32_pass(dst, &logical, total_ch, 0, 192);
                let pass2 = 18 * 192 * 32 * 2;
                pack_swizzle32_pass(&mut dst[pass2..], &logical, total_ch, 192, 160);
            } else {
                for p in 0..4 {
                    let off = p * 18 * 88 * 32 * 2;
                    pack_swizzle32_pass(&mut dst[off..], &logical, total_ch, p * 88, 88);
                }
            }
        } else if accumulate_fp16 {
            pack_swizzle32_pass(dst, &logical, total_ch, 0, 192);
        } else {
            for p in 0..2 {
                let off = p * 18 * 96 * 32 * 2;
                pack_swizzle32_pass(&mut dst[off..], &logical, total_ch, p * 96, 96);
            }
        }
    }

    for (t, s, taps) in [
        (target.square, source.square, 9usize),
        (target.row, source.row, 11usize),
        (target.column, source.column, 11usize),
    ] {
        out[t.weight..t.weight + 8 * taps * 4]
            .copy_from_slice(&src[s.weight..s.weight + 8 * taps * 4]);
        out[t.bias..t.bias + 8 * 4].copy_from_slice(&src[s.bias..s.bias + 8 * 4]);
    }

    if !fused {
        copy_dense(
            out,
            src,
            &DenseCopy {
                to: target.project,
                from: source.project,
                cin: hidden,
                cout: CHANNELS,
                to_cin: width,
            },
            identity,
            |i| unfused_hidden_slot(i, hidden),
            src_elem,
        );
    } else {
        let mut logical = vec![0u8; CHANNELS * 9 * width * 2];
        for o in 0..CHANNELS {
            for tap in 0..9 {
                for i in 0..hidden {
                    let dst_off = ((o * 9 + tap) * width + fused_project_slot(i, hidden)) * 2;
                    let src_off = source.project.weight + ((o * 9 + tap) * hidden + i) * src_elem;
                    copy_weight_to_f16(
                        &mut logical[dst_off..dst_off + 2],
                        &src[src_off..src_off + src_elem],
                        src_elem,
                    );
                }
            }
            let dst_bias = target.project.bias + o * 4;
            let src_bias = source.project.bias + o * 4;
            out[dst_bias..dst_bias + 4].copy_from_slice(&src[src_bias..src_bias + 4]);
        }
        let dst = &mut out[target.project.weight..];
        pack_swizzle16_project(dst, &logical, width);
    }
    out[target.gamma..target.gamma + CHANNELS * 4]
        .copy_from_slice(&src[source.gamma..source.gamma + CHANNELS * 4]);
}

pub(super) fn device_weights(
    from: &Network,
    to: &Network,
    src: &[u8],
    fused: bool,
    accumulate_fp16: bool,
    src_elem: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; to.bytes];
    let identity = |c: usize| c;

    copy_dense(
        &mut out,
        src,
        &DenseCopy {
            to: to.first,
            from: from.first,
            cin: 3,
            cout: CHANNELS,
            to_cin: RGB_LANES,
        },
        identity,
        identity,
        src_elem,
    );

    for g in 0..from.groups.len() {
        let sgroup = &from.groups[g];
        let tgroup = &to.groups[g];

        for i in 0..sgroup.full.len() {
            pack_block(
                &mut out,
                src,
                &tgroup.full[i],
                &sgroup.full[i],
                PackOptions {
                    hidden: FULL_HIDDEN,
                    fused,
                    accumulate_fp16,
                    src_elem,
                },
            );
        }
        copy_dense(
            &mut out,
            src,
            &DenseCopy {
                to: tgroup.down,
                from: sgroup.down,
                cin: CHANNELS,
                cout: CHANNELS / 4,
                to_cin: CHANNELS,
            },
            identity,
            identity,
            src_elem,
        );
        for i in 0..sgroup.reduced.len() {
            pack_block(
                &mut out,
                src,
                &tgroup.reduced[i],
                &sgroup.reduced[i],
                PackOptions {
                    hidden: REDUCED_HIDDEN,
                    fused,
                    accumulate_fp16,
                    src_elem,
                },
            );
        }
        copy_dense(
            &mut out,
            src,
            &DenseCopy {
                to: tgroup.up,
                from: sgroup.up,
                cin: CHANNELS,
                cout: 4 * CHANNELS,
                to_cin: CHANNELS,
            },
            identity,
            identity,
            src_elem,
        );
    }

    copy_dense(
        &mut out,
        src,
        &DenseCopy {
            to: to.last,
            from: from.last,
            cin: CHANNELS,
            cout: 3 * (SCALE as usize) * (SCALE as usize),
            to_cin: CHANNELS,
        },
        identity,
        identity,
        src_elem,
    );
    out
}

/// Source and packed filters of one dense 3x3 conv copy, with their channel counts.
#[derive(Clone, Copy)]
struct DenseCopy {
    to: Filter,
    from: Filter,
    cin: usize,
    cout: usize,
    /// Input channel stride of the packed filter.
    to_cin: usize,
}

#[cfg(feature = "cuda")]
impl MoesrSession {
    pub(super) fn disable_fused_gate(&mut self, reason: &str) -> Result<()> {
        let Some(path) = &self.model_path else {
            return Err(InferError::InvalidArgument(
                "MoESR model path is unavailable for unfused fallback".into(),
            ));
        };
        let pkg = ModelPackage::open(path)?;
        if pkg.digest != self.model_digest {
            return Err(InferError::InvalidArgument(
                "The pemulih-gambar model package changed while the MoESR session was open".into(),
            ));
        }
        let layout = if self.fp32 {
            Network::fp32()
        } else {
            Network::new(true, false)
        };
        let src_elem = if self.schema == 1 { 2 } else { 4 };
        let packed = if self.fp32 {
            fp32_weights(&self.model, &layout, pkg.section(3), src_elem)
        } else {
            device_weights(
                &self.model,
                &layout,
                pkg.section(3),
                false,
                self.accumulate_fp16,
                src_elem,
            )
        };
        let raw_buf = DeviceBuffer::alloc(
            self.shared.primary.context,
            self.shared.primary.device,
            packed.len(),
            "MoESR unfused device weights",
        )?;
        raw_buf.upload(&packed)?;
        self.weights = raw_buf.as_ptr();
        self.unfused_weights = Some(Arc::new(SharedWeightBuffer { _buf: raw_buf }));
        self.device_model = layout;
        self.fused_gate = false;
        if self.cache_environment_error.is_empty() && self.cache_dir.is_some() {
            let mut hasher = Sha256::new();
            hasher.update(self.cache_environment);
            hasher.update(0u32.to_le_bytes());
            self.cache_environment = hasher.finalize().into();
        }
        self.warnings
            .push(format!("Disabled MoESR fused_gate: {reason}"));
        Ok(())
    }
}
