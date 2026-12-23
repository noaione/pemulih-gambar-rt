//! Shape validation, arena buffer layout and per-shape buffer sizing and release.

use pemulih_gambar_common::Shape;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::DeviceBuffer;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::sys::cuda::CUdeviceptr;

use super::FEATURES;
#[cfg(feature = "cuda")]
use super::{SCALE, SpanSession};
use crate::error::{InferError, Result};
#[cfg(feature = "cuda")]
use crate::kernels::ensure_staging;

#[cfg(feature = "cuda")]
/// Arena channels of the Tensor Core path. The FP32 path adds `Projection`.
const HALF_CHANNELS: usize = 240;
#[cfg(feature = "cuda")]
const FULL_CHANNELS: usize = 288;

#[cfg(feature = "cuda")]
/// The first arena channel of each buffer.
#[derive(Clone, Copy)]
pub(super) enum Buffer {
    /// `conv_1`, read again by `conv_cat`.
    First = 0,
    /// The output of block 1, read again by `conv_cat`.
    Saved = 48,
    State = 96,
    Hidden = 144,
    /// Also holds the RGB input until `conv_1` has run.
    Activated = 192,
    Projection = 240,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct SpanShape {
    pub(super) n: i32,
    pub(super) h: i32,
    pub(super) w: i32,
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl SpanShape {
    pub(super) const fn pixels(self) -> usize {
        (self.n as usize) * (self.h as usize) * (self.w as usize)
    }

    pub(super) const fn nchw(self) -> Shape {
        Shape::nchw(self.n as u32, 3, self.h as u32, self.w as u32)
    }
}

/// Validates a request. On success `n`, `h` and `w` are positive, and the
/// pixel count times `2 * FEATURES` fits in `i32`, so every `i32` kernel element
/// count and every non-negative `i32` to unsigned conversion on this shape is exact.
pub(super) fn checked_shape(input: Shape) -> Result<SpanShape> {
    let d = input.dimensions;
    let (Ok(n32), Ok(h32), Ok(w32)) = (
        i32::try_from(d[0]),
        i32::try_from(d[2]),
        i32::try_from(d[3]),
    ) else {
        return Err(InferError::InvalidArgument(
            "SPAN expects a supported NCHW RGB shape".into(),
        ));
    };
    let n = u64::from(d[0]);
    let h = u64::from(d[2]);
    let w = u64::from(d[3]);
    let max_pixels = (i32::MAX / (2 * FEATURES)) as u64;
    if input.rank != 4
        || n == 0
        || d[1] != 3
        || h == 0
        || w == 0
        || h > (i32::MAX / 2) as u64
        || w > (i32::MAX / 2) as u64
        || h * w > max_pixels / n
    {
        return Err(InferError::InvalidArgument(
            "SPAN expects a supported NCHW RGB shape".into(),
        ));
    }
    Ok(SpanShape {
        n: n32,
        h: h32,
        w: w32,
    })
}

#[cfg(feature = "cuda")]
impl SpanSession {
    pub(super) const fn rgb_bytes(&self, shape: SpanShape) -> usize {
        shape.pixels() * 3 * if self.fp16 { 2 } else { 4 }
    }

    pub(super) const fn arena_bytes(&self, shape: SpanShape) -> usize {
        shape.pixels()
            * if self.fp32 {
                FULL_CHANNELS * 4
            } else {
                HALF_CHANNELS * 2
            }
    }

    pub(super) fn buffer(&self, buffer: Buffer) -> CUdeviceptr {
        let lane_bytes = self.shape.pixels() * if self.fp32 { 4 } else { 2 };
        self.arena.as_ptr() + (lane_bytes * buffer as usize) as u64
    }

    pub(super) fn release_shape(&mut self) {
        self.executable = None;
        self.variants.clear();
        self.plans.clear();
        let ctx = self.shared.primary.context;
        self.arena = DeviceBuffer::empty(ctx).into();
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.workspace = DeviceBuffer::empty(ctx);
        self.shape = SpanShape::default();
        self.activation_bytes = 0;
        self.workspace_bytes = 0;
        self.setup_ms = [0.0; 4];
        self.device_used = [0; 4];
    }

    pub(super) fn ensure_staging(&mut self) -> Result<()> {
        let bytes = self.rgb_bytes(self.shape);
        ensure_staging(
            &self.shared.primary,
            &mut self.stage_in,
            &mut self.stage_out,
            (bytes, bytes * (SCALE as usize) * (SCALE as usize)),
            [
                "SPAN staging buffers",
                "SPAN staging input",
                "SPAN staging output",
            ],
        )
    }
}
