//! Weight packing (swizzle/slot conversion), device weight layout, and the unfused weight fallback.

#[cfg(feature = "cuda")]
use std::sync::Arc;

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

fn copy_dense<FOut, FIn>(out: &mut [u8], src: &[u8], copy: &DenseCopy, out_slot: FOut, in_slot: FIn)
where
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
                let src_off = from.weight + ((o * 9 + tap) * cin + i) * 2;
                out[dst_off..dst_off + 2].copy_from_slice(&src[src_off..src_off + 2]);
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

fn pack_block(
    out: &mut [u8],
    src: &[u8],
    target: &Block,
    source: &Block,
    hidden: usize,
    fused: bool,
    accumulate_fp16: bool,
) {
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
            let row_bytes = 9 * CHANNELS * 2;
            let src_off = source.expand.weight + o * row_bytes;
            let dst_off = ch * row_bytes;
            logical[dst_off..dst_off + row_bytes]
                .copy_from_slice(&src[src_off..src_off + row_bytes]);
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
        );
    } else {
        let mut logical = vec![0u8; CHANNELS * 9 * width * 2];
        for o in 0..CHANNELS {
            for tap in 0..9 {
                for i in 0..hidden {
                    let dst_off = ((o * 9 + tap) * width + fused_project_slot(i, hidden)) * 2;
                    let src_off = source.project.weight + ((o * 9 + tap) * hidden + i) * 2;
                    logical[dst_off..dst_off + 2].copy_from_slice(&src[src_off..src_off + 2]);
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
                FULL_HIDDEN,
                fused,
                accumulate_fp16,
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
        );
        for i in 0..sgroup.reduced.len() {
            pack_block(
                &mut out,
                src,
                &tgroup.reduced[i],
                &sgroup.reduced[i],
                REDUCED_HIDDEN,
                fused,
                accumulate_fp16,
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
        let layout = Network::new(true, false);
        let packed = device_weights(
            &self.model,
            &layout,
            pkg.section(3),
            false,
            self.accumulate_fp16,
        );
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
