//! CPU weight packing for the GateRV2 HIP session.

use pemulih_gambar_common::float_to_half;

use super::network::{Level, Meta, Network};
use crate::error::{InferError, Result, narrow};

const MISSING: u64 = u64::MAX;

pub(super) struct PackedWeights {
    pub(super) bytes32: Vec<u8>,
    pub(super) offsets32: Vec<u64>,
    pub(super) bytes16: Vec<u8>,
    pub(super) offsets16: Vec<u64>,
}

fn pack_local_weights(values: &mut [f32], package_offsets: &[usize], meta: &Meta, channels: usize) {
    let base = package_offsets[meta.local_w] / 4;
    let original = values[base..base + 2 * channels * 18].to_vec();
    for tap in 0..18 {
        for pair in 0..(channels / 2) {
            let packed = base + tap * 2 * channels + 4 * pair;
            for side in 0..2 {
                for output in 0..2 {
                    values[packed + 2 * side + output] =
                        original[(side * channels + 2 * pair + output) * 18 + tap];
                }
            }
        }
    }
}

fn to_krsc(
    values: &mut [f32],
    package_offsets: &[usize],
    index: usize,
    outputs: usize,
    inputs: usize,
    row_fn: &dyn Fn(usize) -> usize,
) {
    let base = package_offsets[index] / 4;
    let original = values[base..base + outputs * inputs * 9].to_vec();
    for o in 0..outputs {
        let dst_o = row_fn(o);
        for i in 0..inputs {
            for t in 0..9 {
                values[base + (dst_o * 9 + t) * inputs + i] = original[(o * inputs + i) * 9 + t];
            }
        }
    }
}

fn mark(use_mask: &mut [u8], items: &[usize], bit: u8) {
    for &i in items {
        use_mask[i] |= bit;
    }
}

fn mark_meta(use_mask: &mut [u8], m: &Meta) {
    mark(
        use_mask,
        &[
            m.norm_scale,
            m.norm_offset,
            m.local_w,
            m.local_b,
            m.sca_w,
            m.sca_b,
            m.gamma0,
            m.glob_scale,
            m.glob_offset,
            m.expand_b,
            m.fc1_b,
            m.fc2_b,
            m.square_w,
            m.square_b,
            m.row_w,
            m.row_b,
            m.column_w,
            m.column_b,
            m.gamma1,
        ],
        1,
    );
    mark(use_mask, &[m.expand_w, m.fc1_w, m.fc2_w], 2);
}

pub(super) fn pack_weights(
    net: &Network,
    package_offsets: &[usize],
    data: &[u8],
    fp32: bool,
) -> Result<PackedWeights> {
    let (chunks, rest) = data.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(InferError::InvalidArgument(
            "Invalid GateRV2 parameter bytes".into(),
        ));
    }
    let mut values: Vec<f32> = chunks
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect();

    let prepare_level = |values: &mut Vec<f32>, level: &Level, decoder: bool| -> Result<()> {
        let half = level.dim as usize;
        let dim = 2 * half;
        let channels = level.dim as usize;
        if decoder {
            to_krsc(values, package_offsets, level.scale_w, 2 * dim, dim, &|o| {
                (o % 4) * half + o / 4
            });
        } else {
            to_krsc(
                values,
                package_offsets,
                level.scale_w,
                channels / 2,
                channels,
                &|o| o,
            );
        }
        for meta in &level.blocks {
            pack_local_weights(values, package_offsets, meta, channels);
        }
        Ok(())
    };
    for level in &net.encoder {
        prepare_level(&mut values, level, false)?;
    }
    for level in &net.decoder {
        prepare_level(&mut values, level, true)?;
    }

    let mut use_mask = vec![0u8; net.counts.len()];
    mark(
        &mut use_mask,
        &[net.in_w, net.in_b, net.out_w, net.out_b],
        1,
    );
    for level in &net.encoder {
        mark(&mut use_mask, &[level.scale_w], 2);
        for meta in &level.blocks {
            mark_meta(&mut use_mask, meta);
        }
    }
    for block in &net.latent {
        mark(
            &mut use_mask,
            &[
                block.scale,
                block.offset,
                block.fc1_b,
                block.qkv_b,
                block.fc2_b,
            ],
            1,
        );
        mark(&mut use_mask, &[block.fc1_w, block.qkv_w, block.fc2_w], 2);
    }
    for level in &net.decoder {
        mark(&mut use_mask, &[level.scale_w, level.shor_w], 2);
        mark(&mut use_mask, &[level.shor_b], 1);
        for meta in &level.blocks {
            mark_meta(&mut use_mask, meta);
        }
    }

    let mut offsets32 = vec![MISSING; net.counts.len()];
    let mut offsets16 = vec![MISSING; net.counts.len()];
    let mut bytes32: Vec<u8> = Vec::new();
    let mut bytes16: Vec<u8> = Vec::new();
    for (i, &count) in net.counts.iter().enumerate() {
        if use_mask[i] == 0 {
            return Err(InferError::InvalidArgument(format!(
                "GateRV2 parameter {i} is unused by the HIP session"
            )));
        }
        let start = package_offsets[i] / 4;
        let count: usize = narrow(count, "GateRV2 parameter count")?;
        let slice = &values[start..start + count];
        let use32 = (use_mask[i] & 1) != 0 || (fp32 && (use_mask[i] & 2) != 0);
        if use32 {
            let aligned = bytes32.len().next_multiple_of(256);
            bytes32.resize(aligned, 0);
            offsets32[i] = aligned as u64;
            for &v in slice {
                bytes32.extend_from_slice(&v.to_le_bytes());
            }
        }
        if !fp32 && (use_mask[i] & 2) != 0 {
            let aligned = bytes16.len().next_multiple_of(256);
            bytes16.resize(aligned, 0);
            offsets16[i] = aligned as u64;
            for &v in slice {
                bytes16.extend_from_slice(&float_to_half(v).to_le_bytes());
            }
        }
    }
    Ok(PackedWeights {
        bytes32,
        offsets32,
        bytes16,
        offsets16,
    })
}
