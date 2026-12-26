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

    fn dense(bytes: &mut usize, cin: usize, cout: usize, elem: usize) -> Filter {
        Filter {
            weight: Self::take(bytes, cin * cout * 9 * elem),
            bias: Self::take(bytes, cout * 4),
        }
    }

    fn depthwise(bytes: &mut usize, taps: usize) -> Filter {
        Filter {
            weight: Self::take(bytes, 8 * taps * 4),
            bias: Self::take(bytes, 8 * 4),
        }
    }

    fn gated(bytes: &mut usize, padded: bool, fused: bool, hidden: usize, elem: usize) -> Block {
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
                weight: Self::take(bytes, CHANNELS * weight_cout * 9 * elem),
                bias: Self::take(bytes, weight_cout * 4),
            },
            square: Self::depthwise(bytes, 9),
            row: Self::depthwise(bytes, 11),
            column: Self::depthwise(bytes, 11),
            project: Self::dense(bytes, width, CHANNELS, elem),
            gamma: Self::take(bytes, CHANNELS * 4),
        }
    }

    fn build(padded: bool, fused: bool, elem: usize) -> Self {
        let mut bytes = 0usize;
        let first = Self::dense(
            &mut bytes,
            if padded { RGB_LANES } else { 3 },
            CHANNELS,
            elem,
        );
        let mut groups = [Group::default(); 9];
        for group in &mut groups {
            for block in &mut group.full {
                *block = Self::gated(&mut bytes, padded, fused, FULL_HIDDEN, elem);
            }
            group.down = Self::dense(&mut bytes, CHANNELS, CHANNELS / 4, elem);
            for block in &mut group.reduced {
                *block = Self::gated(&mut bytes, padded, fused, REDUCED_HIDDEN, elem);
            }
            group.up = Self::dense(&mut bytes, CHANNELS, 4 * CHANNELS, elem);
        }
        let last = Self::dense(
            &mut bytes,
            CHANNELS,
            3 * (SCALE as usize) * (SCALE as usize),
            elem,
        );
        Self {
            first,
            last,
            groups,
            bytes,
        }
    }

    pub(super) fn new(padded: bool, fused: bool) -> Self {
        Self::build(padded, fused, 2)
    }

    pub(super) fn source(schema: u32) -> Self {
        Self::build(false, false, if schema == 1 { 2 } else { 4 })
    }

    #[allow(dead_code, reason = "Unused in some features")]
    fn gated_fp32_fused(bytes: &mut usize, hidden: usize) -> Block {
        let passes = hidden.div_ceil(16);
        Block {
            norm_weight: Self::take(bytes, CHANNELS * 4),
            norm_bias: Self::take(bytes, CHANNELS * 4),
            expand: Filter {
                weight: Self::take(bytes, passes * 9 * CHANNELS * 32 * 4),
                bias: Self::take(bytes, 2 * hidden * 4),
            },
            square: Self::depthwise(bytes, 9),
            row: Self::depthwise(bytes, 11),
            column: Self::depthwise(bytes, 11),
            project: Self::dense(bytes, hidden, CHANNELS, 4),
            gamma: Self::take(bytes, CHANNELS * 4),
        }
    }

    #[allow(dead_code, reason = "Unused in some features")]
    pub(super) fn fp32() -> Self {
        Self::build(false, false, 4)
    }

    #[allow(dead_code, reason = "Unused in some features")]
    pub(super) fn fp32_fused() -> Self {
        let mut bytes = 0usize;
        let first = Self::dense(&mut bytes, 3, CHANNELS, 4);
        let mut groups = [Group::default(); 9];
        for group in &mut groups {
            for block in &mut group.full {
                *block = Self::gated_fp32_fused(&mut bytes, FULL_HIDDEN);
            }
            group.down = Self::dense(&mut bytes, CHANNELS, CHANNELS / 4, 4);
            for block in &mut group.reduced {
                *block = Self::gated_fp32_fused(&mut bytes, REDUCED_HIDDEN);
            }
            group.up = Self::dense(&mut bytes, CHANNELS, 4 * CHANNELS, 4);
        }
        let last = Self::dense(
            &mut bytes,
            CHANNELS,
            3 * (SCALE as usize) * (SCALE as usize),
            4,
        );
        Self {
            first,
            last,
            groups,
            bytes,
        }
    }
}
