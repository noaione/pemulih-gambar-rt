//! Network layout descriptors for the host and device weight blobs.

use super::{BAND, BLOCKS, CHANNELS, FOURIER, HIDDEN, SCALE};
#[cfg(feature = "cuda")]
use super::{FREQ_LANES, RGB_LANES};

#[derive(Clone, Copy, Default)]
pub(super) struct Norm {
    pub(super) scale: usize,
    pub(super) offset: usize,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Filter {
    pub(super) weight: usize,
    pub(super) bias: usize,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Fourier {
    pub(super) pre: Norm,
    pub(super) position: Filter,
    pub(super) project: Filter,
    pub(super) post: Norm,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Block {
    pub(super) norm: Norm,
    pub(super) expand: Filter,
    pub(super) fft: Fourier,
    pub(super) bands: [Filter; 3],
    pub(super) project: Filter,
    pub(super) gamma: usize,
}

#[derive(Clone)]
pub(super) struct Network {
    pub(super) bytes: usize,
    pub(super) first: Filter,
    pub(super) tail_expand: Filter,
    pub(super) tail_project: Filter,
    pub(super) last: Filter,
    pub(super) body: [Block; BLOCKS],
}

impl Network {
    pub(super) fn take(bytes: &mut usize, count: usize) -> usize {
        let offset = (*bytes + 255) & !255;
        *bytes = offset + count * 4;
        offset
    }

    pub(super) fn norm(bytes: &mut usize, c: usize) -> Norm {
        Norm {
            scale: Self::take(bytes, c),
            offset: Self::take(bytes, c),
        }
    }

    pub(super) fn conv(bytes: &mut usize, cin: usize, cout: usize, taps: usize) -> Filter {
        Filter {
            weight: Self::take(bytes, cin * cout * taps),
            bias: Self::take(bytes, cout),
        }
    }

    pub(super) fn host() -> Self {
        let mut bytes = 0usize;
        let first = Self::conv(&mut bytes, 3, CHANNELS, 9);
        let mut body = [Block::default(); BLOCKS];
        for block in &mut body {
            block.norm = Self::norm(&mut bytes, CHANNELS);
            block.expand = Self::conv(&mut bytes, CHANNELS, 2 * HIDDEN, 9);
            block.fft = Fourier {
                pre: Self::norm(&mut bytes, 2 * FOURIER),
                position: Self::conv(&mut bytes, 1, 2 * FOURIER, 9),
                project: Self::conv(&mut bytes, 2 * FOURIER, 2 * FOURIER, 1),
                post: Self::norm(&mut bytes, FOURIER),
            };
            block.bands = [
                Self::conv(&mut bytes, 1, BAND, 9),
                Self::conv(&mut bytes, 1, BAND, 11),
                Self::conv(&mut bytes, 1, BAND, 11),
            ];
            block.project = Self::conv(&mut bytes, HIDDEN, CHANNELS, 9);
            block.gamma = Self::take(&mut bytes, CHANNELS);
        }
        let tail_expand = Self::conv(&mut bytes, CHANNELS, 2 * CHANNELS, 9);
        let tail_project = Self::conv(&mut bytes, 2 * CHANNELS, CHANNELS, 9);
        let last = Self::conv(
            &mut bytes,
            CHANNELS,
            3 * (SCALE as usize) * (SCALE as usize),
            9,
        );
        Self {
            bytes,
            first,
            tail_expand,
            tail_project,
            last,
            body,
        }
    }

    #[cfg(feature = "cuda")]
    fn take_bytes(bytes: &mut usize, count: usize) -> usize {
        let offset = (*bytes + 255) & !255;
        *bytes = offset + count;
        offset
    }

    #[cfg(feature = "cuda")]
    fn dev_norm(bytes: &mut usize, c: usize) -> Norm {
        Norm {
            scale: Self::take_bytes(bytes, c * 4),
            offset: Self::take_bytes(bytes, c * 4),
        }
    }

    #[cfg(feature = "cuda")]
    fn dense_half(bytes: &mut usize, cin: usize, cout: usize, taps: usize) -> Filter {
        Filter {
            weight: Self::take_bytes(bytes, cin * cout * taps * 2),
            bias: Self::take_bytes(bytes, cout * 4),
        }
    }

    #[cfg(feature = "cuda")]
    fn dense_float(bytes: &mut usize, cin: usize, cout: usize, taps: usize) -> Filter {
        Filter {
            weight: Self::take_bytes(bytes, cin * cout * taps * 4),
            bias: Self::take_bytes(bytes, cout * 4),
        }
    }

    #[cfg(feature = "cuda")]
    pub(super) fn device(spectral_half: bool) -> Self {
        let mut bytes = 0usize;
        let first = Self::dense_half(&mut bytes, RGB_LANES, CHANNELS, 9);
        let mut body = [Block::default(); BLOCKS];
        for block in &mut body {
            block.norm = Self::dev_norm(&mut bytes, CHANNELS);
            block.expand = Self::dense_half(&mut bytes, CHANNELS, 2 * HIDDEN, 9);
            block.fft = Fourier {
                pre: Self::dev_norm(&mut bytes, 2 * FOURIER),
                position: Filter {
                    weight: Self::take_bytes(&mut bytes, 2 * FOURIER * 9 * 4),
                    bias: Self::take_bytes(&mut bytes, 2 * FOURIER * 4),
                },
                project: if spectral_half {
                    Self::dense_half(&mut bytes, FREQ_LANES, FREQ_LANES, 1)
                } else {
                    Self::dense_float(&mut bytes, FREQ_LANES, FREQ_LANES, 1)
                },
                post: Self::dev_norm(&mut bytes, FOURIER),
            };
            block.bands = [
                Filter {
                    weight: Self::take_bytes(&mut bytes, BAND * 9 * 4),
                    bias: Self::take_bytes(&mut bytes, BAND * 4),
                },
                Filter {
                    weight: Self::take_bytes(&mut bytes, BAND * 11 * 4),
                    bias: Self::take_bytes(&mut bytes, BAND * 4),
                },
                Filter {
                    weight: Self::take_bytes(&mut bytes, BAND * 11 * 4),
                    bias: Self::take_bytes(&mut bytes, BAND * 4),
                },
            ];
            block.project = Self::dense_half(&mut bytes, HIDDEN, CHANNELS, 9);
            block.gamma = Self::take_bytes(&mut bytes, CHANNELS * 4);
        }
        let tail_expand = Self::dense_half(&mut bytes, CHANNELS, 2 * CHANNELS, 9);
        let tail_project = Self::dense_half(&mut bytes, 2 * CHANNELS, CHANNELS, 9);
        let last = Self::dense_half(
            &mut bytes,
            CHANNELS,
            3 * (SCALE as usize) * (SCALE as usize),
            9,
        );
        Self {
            bytes,
            first,
            tail_expand,
            tail_project,
            last,
            body,
        }
    }
}
