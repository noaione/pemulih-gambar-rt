//! GateRV2 architecture description and parameter-table layout.

use pemulih_gambar_common::binary::BinaryReader;

use crate::error::{InferError, Result, narrow};

use super::MAX_LEVELS;

const ARCHITECTURE_WORDS: usize = 16;

/// Validated architecture. `parse_architecture` guarantees every field is small
/// and positive (`base` <= 64, `levels` <= 4, `latent_dim()` <= 1024), so the
/// `i32` channel counts here are never negative and `as u64`/`as usize` on them
/// only drops a sign that is always clear.
#[derive(Clone, Copy, Default)]
pub(super) struct Architecture {
    pub(super) input: u32,
    pub(super) output: u32,
    pub(super) alignment: i32,
    pub(super) base: i32,
    pub(super) levels: usize,
    pub(super) latent: usize,
    pub(super) eps: f32,
    pub(super) encoder: [usize; MAX_LEVELS],
    pub(super) decoder: [usize; MAX_LEVELS],
}

impl Architecture {
    pub(super) const fn dim(self, level: usize) -> i32 {
        self.base << level
    }

    pub(super) const fn latent_dim(self) -> i32 {
        self.base << self.levels
    }

    pub(super) const fn keys(self) -> i32 {
        self.latent_dim() / 16
    }
}

pub(super) fn parse_architecture(bytes: &[u8]) -> Result<Architecture> {
    if bytes.len() != ARCHITECTURE_WORDS * 4 {
        return Err(InferError::InvalidArgument(
            "Invalid GateRV2 model metadata size".into(),
        ));
    }
    let mut reader = BinaryReader::new(bytes);
    let input = reader.read_u32()?;
    let output = reader.read_u32()?;
    let scale = reader.read_u32()?;
    let alignment = reader.read_u32()?;
    let base = reader.read_u32()?;
    let levels = reader.read_u32()?;
    let latent = reader.read_u32()?;
    let eps = f32::from_bits(reader.read_u32()?);
    let mut encoder = [0u32; MAX_LEVELS];
    let mut decoder = [0u32; MAX_LEVELS];
    for v in &mut encoder {
        *v = reader.read_u32()?;
    }
    for v in &mut decoder {
        *v = reader.read_u32()?;
    }

    let mut valid = input == 3
        && output == 3
        && scale == 1
        && (1..=MAX_LEVELS).contains(&(levels as usize))
        && alignment == (1u32 << levels)
        && (16..=64).contains(&base)
        && base.is_multiple_of(16)
        && (1..=64).contains(&latent)
        && eps > 0.0
        && eps < 1.0
        && (base << (levels - 1)) <= 256
        && (base << levels) / 16 <= 64;
    for i in 0..MAX_LEVELS {
        let used = i < levels as usize;
        valid = valid
            && if used {
                encoder[i] <= 32 && decoder[i] <= 32
            } else {
                encoder[i] == 0 && decoder[i] == 0
            };
    }
    if !valid {
        return Err(InferError::InvalidArgument(
            "Unsupported GateRV2 model architecture".into(),
        ));
    }
    Ok(Architecture {
        input,
        output,
        alignment: narrow(alignment, "GateRV2 alignment")?,
        base: narrow(base, "GateRV2 base channels")?,
        levels: levels as usize,
        latent: latent as usize,
        eps,
        encoder: encoder.map(|v| v as usize),
        decoder: decoder.map(|v| v as usize),
    })
}

#[derive(Clone, Copy, Default)]
pub(super) struct Meta {
    pub(super) dim: i32,
    pub(super) norm_scale: usize,
    pub(super) norm_offset: usize,
    pub(super) expand_w: usize,
    pub(super) expand_b: usize,
    pub(super) local_w: usize,
    pub(super) local_b: usize,
    pub(super) sca_w: usize,
    pub(super) sca_b: usize,
    pub(super) gamma0: usize,
    pub(super) glob_scale: usize,
    pub(super) glob_offset: usize,
    pub(super) fc1_w: usize,
    pub(super) fc1_b: usize,
    pub(super) square_w: usize,
    pub(super) square_b: usize,
    pub(super) row_w: usize,
    pub(super) row_b: usize,
    pub(super) column_w: usize,
    pub(super) column_b: usize,
    pub(super) fc2_w: usize,
    pub(super) fc2_b: usize,
    pub(super) gamma1: usize,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Latent {
    pub(super) scale: usize,
    pub(super) offset: usize,
    pub(super) fc1_w: usize,
    pub(super) fc1_b: usize,
    pub(super) qkv_w: usize,
    pub(super) qkv_b: usize,
    pub(super) fc2_w: usize,
    pub(super) fc2_b: usize,
}

#[derive(Clone, Default)]
pub(super) struct Level {
    pub(super) dim: i32,
    pub(super) blocks: Vec<Meta>,
    pub(super) scale_w: usize,
    pub(super) shor_w: usize,
    pub(super) shor_b: usize,
}

#[derive(Clone)]
pub(super) struct Network {
    pub(super) counts: Vec<u64>,
    pub(super) in_w: usize,
    pub(super) in_b: usize,
    pub(super) out_w: usize,
    pub(super) out_b: usize,
    pub(super) encoder: Vec<Level>,
    pub(super) decoder: Vec<Level>,
    pub(super) latent: Vec<Latent>,
}

impl Network {
    fn add(counts: &mut Vec<u64>, count: u64) -> usize {
        counts.push(count);
        counts.len() - 1
    }

    fn meta(counts: &mut Vec<u64>, d: i32) -> Meta {
        let c = d as u64;
        let hidden = 3 * c / 2;
        let branch = c / 8;
        Meta {
            dim: d,
            norm_scale: Self::add(counts, c),
            norm_offset: Self::add(counts, c),
            expand_w: Self::add(counts, 2 * c * c),
            expand_b: Self::add(counts, 2 * c),
            local_w: Self::add(counts, 2 * c * 2 * 9),
            local_b: Self::add(counts, 2 * c),
            sca_w: Self::add(counts, c * c),
            sca_b: Self::add(counts, c),
            gamma0: Self::add(counts, c),
            glob_scale: Self::add(counts, c),
            glob_offset: Self::add(counts, c),
            fc1_w: Self::add(counts, 2 * hidden * c),
            fc1_b: Self::add(counts, 2 * hidden),
            square_w: Self::add(counts, branch * 9),
            square_b: Self::add(counts, branch),
            row_w: Self::add(counts, branch * 11),
            row_b: Self::add(counts, branch),
            column_w: Self::add(counts, branch * 11),
            column_b: Self::add(counts, branch),
            fc2_w: Self::add(counts, c * hidden),
            fc2_b: Self::add(counts, c),
            gamma1: Self::add(counts, c),
        }
    }

    pub(super) fn build(arch: Architecture) -> Self {
        let mut counts = Vec::new();
        let base = arch.base as u64;
        let in_w = Self::add(&mut counts, base * u64::from(arch.input) * 9);
        let in_b = Self::add(&mut counts, base);

        let levels = arch.levels;
        let mut encoder = Vec::with_capacity(levels);
        for level in 0..levels {
            let dim = arch.dim(level);
            let count = arch.encoder[level];
            let mut blocks = Vec::with_capacity(count);
            for _ in 0..count {
                blocks.push(Self::meta(&mut counts, dim));
            }
            let scale_w = Self::add(&mut counts, ((dim as u64) / 2) * (dim as u64) * 9);
            encoder.push(Level {
                dim,
                blocks,
                scale_w,
                shor_w: 0,
                shor_b: 0,
            });
        }

        let l = arch.latent_dim() as u64;
        let k = arch.keys() as u64;
        let mut latent = Vec::with_capacity(arch.latent);
        for _ in 0..arch.latent {
            latent.push(Latent {
                scale: Self::add(&mut counts, l),
                offset: Self::add(&mut counts, l),
                fc1_w: Self::add(&mut counts, 3 * l * l),
                fc1_b: Self::add(&mut counts, 3 * l),
                qkv_w: Self::add(&mut counts, (2 * k + l) * l),
                qkv_b: Self::add(&mut counts, 2 * k + l),
                fc2_w: Self::add(&mut counts, l * 3 * l / 2),
                fc2_b: Self::add(&mut counts, l),
            });
        }

        let mut decoder = Vec::with_capacity(levels);
        for i in 0..levels {
            let dim = arch.latent_dim() >> i;
            let half = dim / 2;
            let d = dim as u64;
            let scale_w = Self::add(&mut counts, 2 * d * d * 9);
            let shor_w = Self::add(&mut counts, (d / 2) * d);
            let shor_b = Self::add(&mut counts, d / 2);
            let count = arch.decoder[i];
            let mut blocks = Vec::with_capacity(count);
            for _ in 0..count {
                blocks.push(Self::meta(&mut counts, half));
            }
            decoder.push(Level {
                dim: half,
                blocks,
                scale_w,
                shor_w,
                shor_b,
            });
        }

        let out_w = Self::add(&mut counts, u64::from(arch.output) * base * 9);
        let out_b = Self::add(&mut counts, u64::from(arch.output));

        Self {
            counts,
            in_w,
            in_b,
            out_w,
            out_b,
            encoder,
            decoder,
            latent,
        }
    }
}
