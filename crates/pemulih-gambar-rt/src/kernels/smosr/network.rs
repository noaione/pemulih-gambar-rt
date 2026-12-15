//! Network and filter descriptors for the SMoSR architecture.

use super::FEATURES;

/// Dimensions are compile-time positive constants set in `Network::new`, so their `usize` casts are exact.
#[derive(Clone, Copy, Default)]
pub(super) struct Filter {
    pub(super) cin: i32,
    pub(super) cout: i32,
    pub(super) k: i32,
    pub(super) weight: usize,
    pub(super) bias: usize,
}

impl Filter {
    pub(super) const fn elements(self) -> usize {
        (self.cin as usize) * (self.cout as usize) * (self.k as usize) * (self.k as usize)
    }
}

#[derive(Clone)]
pub(super) struct Network {
    pub(super) rgb: Filter,
    pub(super) first_skip: Filter,
    pub(super) blocks: [[Filter; 3]; 6],
    pub(super) end: Filter,
    pub(super) tail: Filter,
    pub(super) bytes: usize,
}

impl Network {
    pub(super) fn new(element_bytes: usize) -> Self {
        Self::with_rgb_lanes(element_bytes, 8)
    }

    /// `rgb_lanes` is the padded input width of the first block's convolution.
    pub(super) fn with_rgb_lanes(element_bytes: usize, rgb_lanes: i32) -> Self {
        let mut net = Self {
            rgb: Filter {
                cin: 8,
                cout: 16,
                k: 1,
                ..Default::default()
            },
            first_skip: Filter {
                cin: 8,
                cout: FEATURES,
                k: 1,
                ..Default::default()
            },
            blocks: [[Filter::default(); 3]; 6],
            end: Filter {
                cin: FEATURES,
                cout: FEATURES,
                k: 3,
                ..Default::default()
            },
            tail: Filter {
                cin: 64,
                cout: 16,
                k: 3,
                ..Default::default()
            },
            bytes: 0,
        };
        let mut pack = |f: &mut Filter| {
            f.weight = (net.bytes + 255) & !255;
            let end = f.weight + f.elements() * element_bytes;
            f.bias = (end + 255) & !255;
            net.bytes = f.bias + (f.cout as usize) * std::mem::size_of::<f32>();
        };
        pack(&mut net.rgb);
        pack(&mut net.first_skip);
        for (i, block) in net.blocks.iter_mut().enumerate() {
            let cin0 = if i != 0 { FEATURES } else { rgb_lanes };
            *block = [
                Filter {
                    cin: cin0,
                    cout: FEATURES,
                    k: 3,
                    ..Default::default()
                },
                Filter {
                    cin: FEATURES,
                    cout: FEATURES,
                    k: 3,
                    ..Default::default()
                },
                Filter {
                    cin: FEATURES,
                    cout: 2 * FEATURES,
                    k: 3,
                    ..Default::default()
                },
            ];
            for filter in block.iter_mut() {
                pack(filter);
            }
        }
        pack(&mut net.end);
        pack(&mut net.tail);
        net
    }
}
