//! Shape validation, arena buffer layout and per-shape buffer sizing and release.

use pemulih_gambar_common::Shape;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::DeviceBuffer;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::sys::cuda::CUdeviceptr;

use super::{CONTEXT_PIXELS, FEATURES};
#[cfg(feature = "cuda")]
use super::{SCALE, SmosrSession};
use crate::error::{InferError, Result};
#[cfg(feature = "cuda")]
use crate::kernels::ensure_staging;

#[cfg(feature = "cuda")]
/// Arena channels of the FP32 path.
const FULL_OFFSETS: [usize; 8] = [
    112, // RgbInput
    0,   // RgbSkip
    16,  // Saved
    64,  // State
    160, // Hidden
    112, // Activated
    160, // Projection
    16,  // Joined
];
#[cfg(feature = "cuda")]
const FULL_CHANNELS: usize = 256;

#[cfg(feature = "cuda")]
/// The Tensor Core path fuses the projection and concatenation away.
const HALF_CHANNELS: usize = 208;

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub(super) enum Buffer {
    RgbInput = 0,
    RgbSkip = 1,
    Saved = 2,
    State = 3,
    Hidden = 4,
    Activated = 5,
    Projection = 6,
    Joined = 7,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct SmosrShape {
    pub(super) n: i32,
    pub(super) h: i32,
    pub(super) w: i32,
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl SmosrShape {
    pub(super) const fn pixels(self) -> usize {
        (self.n as usize) * (self.h as usize) * (self.w as usize)
    }

    pub(super) const fn nchw(self) -> Shape {
        Shape::nchw(self.n as u32, 3, self.h as u32, self.w as u32)
    }

    pub(super) const fn padded(self) -> Self {
        Self {
            n: self.n,
            h: self.h + 2 * CONTEXT_PIXELS,
            w: self.w + 2 * CONTEXT_PIXELS,
        }
    }
}

/// Validates a request. On success `n`, `h` and `w` are positive, and the padded
/// pixel count times `2 * FEATURES` fits in `i32`, so every `i32` kernel element
/// count and every non-negative `i32` to unsigned conversion on this shape is exact.
pub(super) fn checked_shape(input: Shape) -> Result<SmosrShape> {
    let d = input.dimensions;
    let (Ok(n32), Ok(h32), Ok(w32)) = (
        i32::try_from(d[0]),
        i32::try_from(d[2]),
        i32::try_from(d[3]),
    ) else {
        return Err(InferError::InvalidArgument(
            "SMoSR expects a supported NCHW RGB shape with height and width at least 3".into(),
        ));
    };
    let n = u64::from(d[0]);
    let h = u64::from(d[2]);
    let w = u64::from(d[3]);
    let max_pixels = (i32::MAX / (2 * FEATURES)) as u64;
    if input.rank != 4
        || n == 0
        || d[1] != 3
        || h <= CONTEXT_PIXELS as u64
        || w <= CONTEXT_PIXELS as u64
        || h > (i32::MAX / 2) as u64
        || w > (i32::MAX / 2) as u64
        || (h + 4) * (w + 4) > max_pixels / n
    {
        return Err(InferError::InvalidArgument(
            "SMoSR expects a supported NCHW RGB shape with height and width at least 3".into(),
        ));
    }
    Ok(SmosrShape {
        n: n32,
        h: h32,
        w: w32,
    })
}

#[cfg(feature = "cuda")]
impl SmosrSession {
    pub(super) const fn rgb_bytes(&self, shape: SmosrShape) -> usize {
        shape.pixels() * 3 * if self.fp16 { 2 } else { 4 }
    }

    pub(super) const fn arena_bytes(&self, padded: SmosrShape) -> usize {
        padded.pixels()
            * if self.fp32 {
                FULL_CHANNELS * 4
            } else {
                HALF_CHANNELS * 2
            }
    }

    /// Both paths place the buffers they use at the same channel offsets.
    pub(super) fn buffer(&self, buffer: Buffer) -> CUdeviceptr {
        let lane_bytes = self.shape.padded().pixels() * if self.fp32 { 4 } else { 2 };
        self.arena.as_ptr() + (lane_bytes * FULL_OFFSETS[buffer as usize]) as u64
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
        self.shape = SmosrShape::default();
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
                "SMoSR staging buffers",
                "SMoSR staging input",
                "SMoSR staging output",
            ],
        )
    }
}
