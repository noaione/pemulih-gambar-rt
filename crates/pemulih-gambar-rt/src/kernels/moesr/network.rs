//! Packed-weight layout description: filters, blocks, groups, and the `Network` offset table.

use super::{CHANNELS, FULL_HIDDEN, REDUCED_HIDDEN, RGB_LANES, SCALE, expand_width, lanes};

#[derive(Clone, Copy, Default)]
pub(super) struct Filter {
    pub(super) weight: usize,
    pub(super) bias: usize,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Block {
    pub(super) norm_weight: usize,
    pub(super) norm_bias: usize,
    pub(super) gamma: usize,
    pub(super) expand: Filter,
    pub(super) square: Filter,
    pub(super) row: Filter,
    pub(super) column: Filter,
    pub(super) project: Filter,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Group {
    pub(super) full: [Block; 4],
    pub(super) reduced: [Block; 3],
    pub(super) down: Filter,
    pub(super) up: Filter,
}

#[derive(Clone)]
pub(super) struct Network {
    pub(super) first: Filter,
    pub(super) last: Filter,
    pub(super) groups: [Group; 9],
    pub(super) bytes: usize,
}

impl Network {
    fn take(bytes: &mut usize, size: usize) -> usize {
        let offset = (*bytes + 255) & !255;
        *bytes = offset + size;
        offset
    }

    fn dense(bytes: &mut usize, cin: usize, cout: usize) -> Filter {
        Filter {
            weight: Self::take(bytes, cin * cout * 9 * 2),
            bias: Self::take(bytes, cout * 4),
        }
    }

    fn depthwise(bytes: &mut usize, taps: usize) -> Filter {
        Filter {
            weight: Self::take(bytes, 8 * taps * 4),
            bias: Self::take(bytes, 8 * 4),
        }
    }

    fn gated(bytes: &mut usize, padded: bool, fused: bool, hidden: usize) -> Block {
        let width = if padded { lanes(hidden) } else { hidden };
        let expand_cout = if padded {
            expand_width(hidden)
        } else {
            2 * hidden
        };
        let weight_cout = if padded && fused && hidden == FULL_HIDDEN {
            352
        } else {
            expand_cout
        };
        Block {
            norm_weight: Self::take(bytes, CHANNELS * 4),
            norm_bias: Self::take(bytes, CHANNELS * 4),
            expand: Filter {
                weight: Self::take(bytes, CHANNELS * weight_cout * 9 * 2),
                bias: Self::take(bytes, weight_cout * 4),
            },
            square: Self::depthwise(bytes, 9),
            row: Self::depthwise(bytes, 11),
            column: Self::depthwise(bytes, 11),
            project: Self::dense(bytes, width, CHANNELS),
            gamma: Self::take(bytes, CHANNELS * 4),
        }
    }

    pub(super) fn new(padded: bool, fused: bool) -> Self {
        let mut bytes = 0usize;
        let first = Self::dense(&mut bytes, if padded { RGB_LANES } else { 3 }, CHANNELS);
        let mut groups = [Group::default(); 9];
        for group in &mut groups {
            for block in &mut group.full {
                *block = Self::gated(&mut bytes, padded, fused, FULL_HIDDEN);
            }
            group.down = Self::dense(&mut bytes, CHANNELS, CHANNELS / 4);
            for block in &mut group.reduced {
                *block = Self::gated(&mut bytes, padded, fused, REDUCED_HIDDEN);
            }
            group.up = Self::dense(&mut bytes, CHANNELS, 4 * CHANNELS);
        }
        let last = Self::dense(
            &mut bytes,
            CHANNELS,
            3 * (SCALE as usize) * (SCALE as usize),
        );
        Self {
            first,
            last,
            groups,
            bytes,
        }
    }
}
