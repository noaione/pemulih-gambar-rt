//! Repacks the natural-order FP32 package weights for the kernels: attention heads padded to 32
//! slots, transposed convolutions as 3x3 convolutions, and FP16 matrices in the half modes.

use pemulih_gambar_common::float_to_half;
use pemulih_gambar_common::schema::{FDAT_HEAD_DIM, FDAT_WINDOW, FdatLayoutSpec};

use super::{RGB_LANES, UP1_LANES};
use crate::error::{InferError, Result};

/// Byte offsets into the device copy.
#[derive(Clone)]
pub(super) struct Block {
    pub spatial: bool,
    /// LayerNorm scale and shift.
    pub norm1: [usize; 2],
    pub qkv: usize,
    /// Position bias table in spatial blocks, temperatures in channel blocks.
    pub table: usize,
    pub proj_w: usize,
    pub proj_b: usize,
    pub branch: usize,
    /// Both matrices of the channel map in spatial blocks, the spatial map's row in channel blocks.
    pub gate: [usize; 2],
    pub norm2: [usize; 2],
    pub fc1: usize,
    pub smix: usize,
    pub fc2: usize,
}

#[derive(Clone)]
pub(super) struct Group {
    pub blocks: Vec<Block>,
    pub conv: usize,
}

#[derive(Clone)]
pub(super) struct Network {
    pub spec: FdatLayoutSpec,
    /// Channels per token with each head padded to 32.
    pub slots: usize,
    /// Padded channels of the first convolution's input.
    pub in_lanes: usize,
    pub first_w: usize,
    pub first_b: usize,
    pub groups: Vec<Group>,
    pub after_w: usize,
    pub up0_w: usize,
    pub up0_b: usize,
    pub up1_w: usize,
    pub up1_b: usize,
    pub last_w: usize,
    pub last_b: usize,
    pub bytes: usize,
}

/// A padded width and the position of each package channel in it.
type Lanes = (usize, fn(usize) -> usize);

const fn slot(channel: usize) -> usize {
    let head_dim = FDAT_HEAD_DIM as usize;
    channel / head_dim * 32 + channel % head_dim
}

const fn same(index: usize) -> usize {
    index
}

struct Packer<'a> {
    data: &'a [u8],
    /// Read position in the package.
    at: usize,
    half: bool,
    out: Vec<u8>,
    overflow: bool,
}

impl Packer<'_> {
    /// The next package tensor; `Network::pack` checked the total size.
    fn next(&mut self, count: usize) -> Vec<f32> {
        let start = self.at.next_multiple_of(256);
        self.at = start + count * 4;
        let floats = self.data[start..self.at].as_chunks::<4>().0;
        floats.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    fn push(&mut self, values: &[f32], half: bool) -> usize {
        let offset = self.out.len().next_multiple_of(256);
        self.out.resize(offset, 0);
        for &value in values {
            if half {
                let bits = float_to_half(value);
                self.overflow |= bits & 0x7fff >= 0x7c00;
                self.out.extend_from_slice(&bits.to_le_bytes());
            } else {
                self.out.extend_from_slice(&value.to_le_bytes());
            }
        }
        offset
    }

    /// The next `[rows][taps][columns]` tensor with its rows and columns padded.
    fn place(&mut self, dims: [usize; 3], rows: Lanes, cols: Lanes) -> Vec<f32> {
        let [_, taps, from] = dims;
        let mut out = vec![0.0; rows.0 * taps * cols.0];
        let source = self.next(dims.iter().product());
        for (i, value) in source.into_iter().enumerate() {
            let (row, tap, col) = (i / (taps * from), i / from % taps, i % from);
            out[((rows.1)(row) * taps + tap) * cols.0 + (cols.1)(col)] = value;
        }
        out
    }

    /// A linear or dense convolution weight, which the half modes use in FP16.
    fn matrix(&mut self, dims: [usize; 3], rows: Lanes, cols: Lanes) -> usize {
        let values = self.place(dims, rows, cols);
        self.push(&values, self.half)
    }

    fn vector(&mut self, count: usize, lanes: Lanes) -> usize {
        let values = self.place([1, 1, count], (1, same), lanes);
        self.push(&values, false)
    }

    /// Depthwise taps, package `[channel][9]`, as `[plane][tap][slots]`.
    fn depthwise(&mut self, channels: usize, lanes: Lanes, slots: usize) -> usize {
        let mut out = vec![0.0; lanes.0 * 9];
        for (i, value) in self.next(channels * 9).into_iter().enumerate() {
            let channel = (lanes.1)(i / 9);
            out[(channel / slots * 9 + i % 9) * slots + channel % slots] = value;
        }
        self.push(&out, false)
    }

    /// The half modes' form of `transposed`: only the taps that each phase reads. `to` maps the
    /// output row and column, the tap row and column, and the output channel to one of `rows` rows.
    fn upsample(
        &mut self,
        [cin, cout]: [usize; 2],
        rows: usize,
        to: impl Fn([usize; 4], usize) -> usize,
        slots: usize,
    ) -> usize {
        let source = self.next(cin * cout * 16);
        let mut out = vec![0.0; rows * slots];
        for at in 0..16usize {
            let [py, px, ty, tx] = [at / 8, at / 4 % 2, at / 2 % 2, at % 2];
            let tap = (3 - py - 2 * ty) * 4 + 3 - px - 2 * tx;
            for (c, i) in (0..cout * cin).map(|at| (at / cin, at % cin)) {
                out[to([py, px, ty, tx], c) * slots + slot(i)] = source[(i * cout + c) * 16 + tap];
            }
        }
        self.push(&out, true)
    }

    /// A 4x4 transposed convolution of stride 2 and padding 1, package `[in][out][4][4]`, as a
    /// 3x3 convolution with one set of `lanes` outputs per phase of the 2x2 upsampling.
    fn transposed(&mut self, [cin, cout]: [usize; 2], lanes: Lanes, slots: usize) -> usize {
        let source = self.next(cin * cout * 16);
        let mut out = vec![0.0; 4 * lanes.0 * 9 * slots];
        for (phase, tap) in (0..36usize).map(|i| (i / 9, i % 9)) {
            // The other taps are zero in this phase.
            let row = (phase / 2 + 3).checked_sub(2 * (tap / 3));
            let col = (phase % 2 + 3).checked_sub(2 * (tap % 3));
            let (Some(row @ 0..4), Some(col @ 0..4)) = (row, col) else {
                continue;
            };
            for (c, i) in (0..cout * cin).map(|at| (at / cin, at % cin)) {
                let to = ((phase * lanes.0 + (lanes.1)(c)) * 9 + tap) * slots + slot(i);
                out[to] = source[(i * cout + c) * 16 + row * 4 + col];
            }
        }
        self.push(&out, false)
    }
}

impl Network {
    pub(super) fn pack(spec: FdatLayoutSpec, data: &[u8], half: bool) -> Result<(Self, Vec<u8>)> {
        let expected = spec
            .parameter_counts()
            .iter()
            .fold(0usize, |end, count| end.next_multiple_of(256) + count * 4);
        if data.len() != expected {
            return Err(InferError::InvalidArgument(
                "Invalid FDAT weight layout".into(),
            ));
        }
        let [d, heads, ffn, aim] =
            [spec.embed_dim, spec.heads, spec.ffn_dim, spec.aim_dim].map(|v| v as usize);
        let slots = 32 * heads;
        if ffn > 2 * slots {
            return Err(InferError::InvalidArgument(format!(
                "FDAT feed-forward width {ffn} exceeds {}",
                2 * slots
            )));
        }
        let cin = (3 * spec.unshuffle * spec.unshuffle) as usize;
        let in_lanes = cin.next_multiple_of(8);
        let table_size = heads * (FDAT_WINDOW * FDAT_WINDOW).pow(2) as usize;
        let mut p = Packer {
            data,
            at: 0,
            half,
            out: Vec::new(),
            overflow: false,
        };
        let padded: Lanes = (slots, slot);
        let hidden: Lanes = (2 * slots, same);
        let rgb: Lanes = (RGB_LANES, same);

        let first_w = p.matrix([d, 9, cin], padded, (in_lanes, same));
        let first_b = p.vector(d, padded);
        let mut groups = Vec::new();
        for _ in 0..spec.groups {
            let mut blocks = Vec::new();
            for block in 0..spec.depth {
                let spatial = block % 2 == 0;
                let norm1 = [p.vector(d, padded), p.vector(d, padded)];
                // Q, K and V are three runs of heads.
                let qkv = p.matrix([3 * d, 1, d], (3 * slots, slot), padded);
                let table = if spatial { table_size } else { heads };
                let table = p.vector(table, (table, same));
                let proj_w = p.matrix([d, 1, d], padded, padded);
                let proj_b = p.vector(d, padded);
                let branch = p.depthwise(d, padded, slots);
                let gate = if spatial {
                    let reduce = p.place([aim, 1, d], (aim, same), padded);
                    let expand = p.place([d, 1, aim], padded, (aim, same));
                    [p.push(&reduce, false), p.push(&expand, false)]
                } else {
                    [p.vector(d, padded); 2]
                };
                let norm2 = [p.vector(d, padded), p.vector(d, padded)];
                let fc1 = p.matrix([ffn, 1, d], hidden, padded);
                let smix = p.depthwise(ffn, hidden, slots);
                // One `[slots][slots]` matrix per half of the hidden channels.
                let wide = p.place([d, 1, ffn], padded, hidden);
                let halves: Vec<f32> = (0..2 * slots * slots)
                    .map(|i| {
                        let (part, row, col) = (i / (slots * slots), i / slots % slots, i % slots);
                        wide[(row * 2 + part) * slots + col]
                    })
                    .collect();
                let fc2 = p.push(&halves, half);
                blocks.push(Block {
                    spatial,
                    norm1,
                    qkv,
                    table,
                    proj_w,
                    proj_b,
                    branch,
                    gate,
                    norm2,
                    fc1,
                    smix,
                    fc2,
                });
            }
            let conv = p.matrix([d, 9, d], padded, padded);
            groups.push(Group { blocks, conv });
        }
        let after_w = p.matrix([d, 9, d], padded, padded);
        let up0_w = if half {
            let row =
                |[py, px, ty, tx]: [usize; 4], c| (py * 8 + px * 4 + ty * 2 + tx) * slots + slot(c);
            p.upsample([d, d], 16 * slots, row, slots)
        } else {
            p.transposed([d, d], padded, slots)
        };
        let up0_b = p.vector(d, padded);
        let up1_w = if half {
            let row = |[py, px, ty, tx]: [usize; 4], c| {
                (((ty * 2 + py) * 3 + px + tx) * 2 + px) * UP1_LANES + c
            };
            p.upsample([d, 3], 24 * UP1_LANES, row, slots)
        } else {
            p.transposed([d, 3], (UP1_LANES, same), slots)
        };
        let up1_b = p.vector(3, rgb);
        let last_w = p.matrix([3, 9, 3], rgb, rgb);
        let last_b = p.vector(3, rgb);
        if p.overflow {
            return Err(InferError::InvalidArgument(
                "FDAT weights exceed the finite FP16 range".into(),
            ));
        }
        let net = Self {
            spec,
            slots,
            in_lanes,
            first_w,
            first_b,
            groups,
            after_w,
            up0_w,
            up0_b,
            up1_w,
            up1_b,
            last_w,
            last_b,
            bytes: p.out.len(),
        };
        Ok((net, p.out))
    }
}
