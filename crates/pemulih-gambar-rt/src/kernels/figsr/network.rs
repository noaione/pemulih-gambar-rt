//! FiGSR network description: filters, blocks, and the packed parameter layout.

use super::{FEATURES, FOURIER, GROUP_BLOCKS, HIDDEN};

// Dimensions come from the fixed architecture constants, so they are positive and
// `as usize` on them cannot wrap.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Filter {
    pub(super) cin: i32,
    pub(super) cout: i32,
    pub(super) kh: i32,
    pub(super) kw: i32,
    pub(super) groups: i32,
    pub(super) weight: usize,
    pub(super) bias: usize,
}

impl Filter {
    const fn new(cin: i32, cout: i32, kh: i32, kw: i32, groups: i32) -> Self {
        Self {
            cin,
            cout,
            kh,
            kw,
            groups,
            weight: 0,
            bias: 0,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Block {
    pub(super) norm: usize,
    pub(super) spectral_norm: usize,
    pub(super) inverse_norm: usize,
    pub(super) expand: Filter,
    pub(super) fpe: Filter,
    pub(super) fdc: Filter,
    pub(super) square: Filter,
    pub(super) row: Filter,
    pub(super) column: Filter,
    pub(super) project: Filter,
}

impl Default for Block {
    fn default() -> Self {
        Self {
            norm: 0,
            spectral_norm: 0,
            inverse_norm: 0,
            expand: Filter::new(FEATURES, 2 * HIDDEN, 3, 3, 1),
            fpe: Filter::new(2 * FOURIER, 2 * FOURIER, 3, 3, 2 * FOURIER),
            fdc: Filter::new(2 * FOURIER, 2 * FOURIER, 1, 1, 1),
            square: Filter::new(FOURIER, FOURIER, 13, 13, 1),
            row: Filter::new(FOURIER, FOURIER, 1, 17, 1),
            column: Filter::new(FOURIER, FOURIER, 17, 1, 1),
            project: Filter::new(HIDDEN, FEATURES, 3, 3, 1),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Parameter {
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    pub(super) offset: usize,
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    pub(super) count: usize,
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    pub(super) is_filter: bool,
}

#[derive(Clone)]
pub(super) struct Network {
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    pub(super) parameters: Vec<Parameter>,
    pub(super) bytes: usize,
    pub(super) rgb: usize,
    pub(super) head: Filter,
    pub(super) end: Filter,
    pub(super) combine: Filter,
    pub(super) tail: Filter,
    pub(super) blocks: Vec<Block>,
}

impl Network {
    fn pack_count(
        bytes: &mut usize,
        parameters: &mut Vec<Parameter>,
        filter_bytes: usize,
        count: usize,
        is_filter: bool,
    ) -> usize {
        let offset = (*bytes + 255) & !255;
        *bytes = offset + count * if is_filter { filter_bytes } else { 4 };
        parameters.push(Parameter {
            offset,
            count,
            is_filter,
        });
        offset
    }

    fn pack_filter(
        bytes: &mut usize,
        parameters: &mut Vec<Parameter>,
        filter_bytes: usize,
        f: &mut Filter,
    ) {
        let elems =
            (f.cout as usize) * ((f.cin / f.groups) as usize) * (f.kh as usize) * (f.kw as usize);
        f.weight = Self::pack_count(bytes, parameters, filter_bytes, elems, true);
        f.bias = Self::pack_count(bytes, parameters, filter_bytes, f.cout as usize, false);
    }

    pub(super) fn new(filter_bytes: usize) -> Self {
        let mut bytes = 0usize;
        let mut parameters = Vec::new();
        let rgb = Self::pack_count(&mut bytes, &mut parameters, filter_bytes, 6, false);
        let mut head = Filter::new(8, FEATURES, 3, 3, 1);
        Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut head);
        let mut blocks = vec![Block::default(); 2 * GROUP_BLOCKS as usize];
        for b in &mut blocks {
            b.norm = Self::pack_count(
                &mut bytes,
                &mut parameters,
                filter_bytes,
                (2 * FEATURES + 2) as usize,
                false,
            );
            b.spectral_norm = Self::pack_count(
                &mut bytes,
                &mut parameters,
                filter_bytes,
                (2 * 2 * FOURIER + 2) as usize,
                false,
            );
            b.inverse_norm = Self::pack_count(
                &mut bytes,
                &mut parameters,
                filter_bytes,
                (2 * FOURIER + 2) as usize,
                false,
            );
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.expand);
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.fpe);
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.fdc);
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.square);
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.row);
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.column);
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.project);
        }
        let mut end = Filter::new(FEATURES, FEATURES, 3, 3, 1);
        let mut combine = Filter::new(3 * FEATURES, FEATURES, 1, 1, 1);
        let mut tail = Filter::new(FEATURES, 16, 3, 3, 1);
        Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut end);
        Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut combine);
        Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut tail);

        Self {
            parameters,
            bytes,
            rgb,
            head,
            end,
            combine,
            tail,
            blocks,
        }
    }
}
