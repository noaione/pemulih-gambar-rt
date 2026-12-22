//! Padded-shape geometry, activation buffer sizing, and staging buffers.

use pemulih_gambar_common::Shape;

#[cfg(any(feature = "cuda", feature = "hip"))]
use super::BORDER;
use super::HIDDEN;
#[cfg(feature = "cuda")]
use super::{COMPACT_EXPANSION, FEATURES, FOURIER, FigsrSession, SCALE};
use crate::error::{InferError, Result, narrow};
#[cfg(feature = "cuda")]
use crate::kernels::ensure_staging;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct FigsrShape {
    pub(super) n: i32,
    pub(super) h: i32,
    pub(super) w: i32,
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl FigsrShape {
    pub(super) const fn area(self) -> i32 {
        self.h * self.w
    }

    pub(super) const fn pixels(self) -> usize {
        (self.n as usize) * (self.area() as usize)
    }

    #[cfg(feature = "cuda")]
    pub(super) const fn nchw(self) -> Shape {
        Shape::nchw(
            self.n.cast_unsigned(),
            3,
            self.h.cast_unsigned(),
            self.w.cast_unsigned(),
        )
    }

    pub(super) const fn padded(self) -> Self {
        Self {
            n: self.n,
            h: self.h + 2 * BORDER + (self.h % 2),
            w: self.w + 2 * BORDER + (self.w % 2),
        }
    }
}

pub(super) fn checked_shape(shape: Shape) -> Result<FigsrShape> {
    let d = shape.dimensions;
    let n = u64::from(d[0]);
    let h = u64::from(d[2]);
    let w = u64::from(d[3]);
    let max_pixels = (i32::MAX / (2 * HIDDEN)) as u64;
    if shape.rank != 4
        || n == 0
        || d[1] != 3
        || h < 6
        || w < 6
        || h > (i32::MAX - 9) as u64
        || w > (i32::MAX - 9) as u64
        || (h + 8 + (h % 2)) * (w + 8 + (w % 2)) > max_pixels / n
    {
        return Err(InferError::InvalidArgument(
            "FiGSR expects a supported NCHW RGB shape with height and width at least 6".into(),
        ));
    }
    // The checks above keep every dimension positive and the padded pixel count
    // within `i32`, so the rest of this kernel can use `i32` and `usize` freely.
    Ok(FigsrShape {
        n: narrow(n, "FiGSR batch size")?,
        h: narrow(h, "FiGSR height")?,
        w: narrow(w, "FiGSR width")?,
    })
}

#[cfg(feature = "cuda")]
impl FigsrSession {
    pub(super) const fn rgb_bytes(&self, shape: FigsrShape) -> usize {
        shape.pixels() * 3 * if self.fp16 { 2 } else { 4 }
    }

    pub(super) const fn element_bytes(&self) -> usize {
        if self.fp32 { 4 } else { 2 }
    }

    pub(super) fn activation_sizes(&self, padded: FigsrShape) -> [usize; 10] {
        let freq = FigsrShape {
            n: padded.n,
            h: padded.h,
            w: padded.w / 2 + 1,
        };
        let image = padded.pixels() * self.element_bytes();
        let spectrum = freq.pixels() * self.element_bytes();
        let fft_input = padded.pixels() * (FOURIER as usize) * 4;
        let fft_output = freq.pixels() * (FOURIER as usize) * 8;
        let fp32_spectral = if self.fp32 {
            2 * (FOURIER as usize) * spectrum
        } else {
            0
        };
        [
            (FEATURES as usize) * image,
            (FEATURES as usize) * image,
            (FEATURES as usize) * image,
            (FEATURES as usize) * image,
            if self.fuse_expand_gate {
                (COMPACT_EXPANSION + HIDDEN as usize) * image
            } else {
                2 * (HIDDEN as usize) * image
            },
            if self.fuse_expand_gate {
                0
            } else {
                (HIDDEN as usize) * image
            },
            if self.fp32 {
                fft_input
            } else {
                fft_input.max(fft_output)
            },
            // The half modes alias `Complex` and `Spectral` to `Normalized`.
            if self.fp32 { fft_output } else { 0 },
            fp32_spectral,
            fp32_spectral,
        ]
    }

    pub(super) fn ensure_staging(&mut self) -> Result<()> {
        let bytes = self.rgb_bytes(self.shape);
        ensure_staging(
            &self.shared.primary,
            &mut self.stage_in,
            &mut self.stage_out,
            (bytes, bytes * (SCALE as usize) * (SCALE as usize)),
            [
                "FiGSR staging buffers",
                "FiGSR staging input",
                "FiGSR staging output",
            ],
        )
    }
}
