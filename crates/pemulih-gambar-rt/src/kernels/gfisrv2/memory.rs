//! Shape validation, activation buffer layout and per-shape buffer release.

#[cfg(feature = "cuda")]
use super::{CHANNELS, FOURIER, FREQ_LANES, Gfisrv2Session, PLAN_SCHEMA, SCALE};
use super::{HIDDEN, THREADS};
use crate::error::{InferError, Result, narrow};
#[cfg(feature = "cuda")]
use crate::kernels::ensure_staging;
#[cfg(feature = "cuda")]
use pemulih_gambar_common::ModelFamily;
use pemulih_gambar_common::Shape;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::{CudaPlanCache, DeviceBuffer};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Gfisrv2Shape {
    pub(super) n: i32,
    pub(super) h: i32,
    pub(super) w: i32,
}

// The dimensions are positive: `checked_shape` is the only way to build a non-default shape.
#[cfg(any(feature = "cuda", feature = "hip"))]
impl Gfisrv2Shape {
    pub(super) const fn batch(self) -> usize {
        self.n.unsigned_abs() as usize
    }

    pub(super) const fn height(self) -> usize {
        self.h.unsigned_abs() as usize
    }

    pub(super) const fn width(self) -> usize {
        self.w.unsigned_abs() as usize
    }

    pub(super) const fn pixels(self) -> usize {
        self.height() * self.width()
    }

    /// Pixels per image as a kernel `int`; `checked_shape` bounds `n * h * w * 2 * HIDDEN` by `i32::MAX`.
    pub(super) const fn pixels_i32(self) -> i32 {
        self.h * self.w
    }

    /// Pixels across the whole batch as a kernel `int`.
    pub(super) const fn area_i32(self) -> i32 {
        self.n * self.pixels_i32()
    }

    pub(super) const fn rgb_bytes(self, elem_bytes: usize) -> u64 {
        (self.batch() as u64) * (self.pixels() as u64) * 3 * (elem_bytes as u64)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn rgb_len(self, elem_bytes: usize) -> Result<usize> {
        narrow(self.rgb_bytes(elem_bytes), "GFISRv2 RGB buffer bytes")
    }

    #[cfg(feature = "cuda")]
    pub(super) const fn nchw(self) -> Shape {
        Shape::nchw(
            self.n.unsigned_abs(),
            3,
            self.h.unsigned_abs(),
            self.w.unsigned_abs(),
        )
    }
}

pub(super) fn checked_shape(shape: Shape) -> Result<Gfisrv2Shape> {
    let d = shape.dimensions;
    let n = d[0];
    let h = d[2];
    let w = d[3];
    if shape.rank != 4
        || d[1] != 3
        || n == 0
        || h == 0
        || w == 0
        || n > 4096
        || h > 65536
        || w > 65536
    {
        return Err(InferError::InvalidArgument(
            "GFISRv2 expects positive RGB NCHW dimensions within the native indexing limits".into(),
        ));
    }
    let total = u64::from(n) * u64::from(h) * u64::from(w) * 2 * (HIDDEN as u64);
    // Every `n * h * w * channels` kernel element count (channels <= 2 * HIDDEN) then fits an `i32`.
    if total > (i32::MAX as u64) - (THREADS as u64) {
        return Err(InferError::InvalidArgument(
            "Requested GFISRv2 shape exceeds native tensor indexing limits".into(),
        ));
    }
    Ok(Gfisrv2Shape {
        n: narrow(n, "GFISRv2 batch size")?,
        h: narrow(h, "GFISRv2 height")?,
        w: narrow(w, "GFISRv2 width")?,
    })
}

#[cfg(feature = "cuda")]
#[derive(Default)]
pub(super) struct ActivationLayout {
    pub(super) initial: usize,
    pub(super) state: usize,
    pub(super) norm: usize,
    pub(super) projected: usize,
    pub(super) gated: usize,
    pub(super) spectrum: usize,
    pub(super) freq_a: usize,
    pub(super) freq_b: usize,
    pub(super) fft_buf: usize,
    pub(super) freq_stride: usize,
}

#[cfg(feature = "cuda")]
impl ActivationLayout {
    pub(super) const fn total(&self) -> usize {
        self.initial
            + self.state
            + self.norm
            + self.projected
            + self.gated
            + self.spectrum
            + self.freq_a
            + self.freq_b
            + self.fft_buf
    }
}

#[cfg(feature = "cuda")]
impl Gfisrv2Session {
    pub(super) fn release_shape(&mut self) {
        self.executable = None;
        self.fft = None;
        self.variants.clear();
        self.backend_plans.clear();
        self.legacy_plans.clear();
        self.plan_cache = CudaPlanCache::new(ModelFamily::GFISRv2.id(), PLAN_SCHEMA, true);
        let ctx = self.shared.primary.context;
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.cudnn_scratch = DeviceBuffer::empty(ctx);
        self.initial = DeviceBuffer::empty(ctx).into();
        self.state = DeviceBuffer::empty(ctx).into();
        self.norm = DeviceBuffer::empty(ctx).into();
        self.projected = DeviceBuffer::empty(ctx).into();
        self.gated = DeviceBuffer::empty(ctx).into();
        self.fft_buf = DeviceBuffer::empty(ctx).into();
        self.spectrum = DeviceBuffer::empty(ctx).into();
        self.freq_a_buf = DeviceBuffer::empty(ctx).into();
        self.freq_b_buf = DeviceBuffer::empty(ctx).into();
        self.freq_a_ptr = 0;
        self.freq_b_ptr = 0;
        self.shape = Gfisrv2Shape::default();
        self.bins = 0;
        self.fft_scale = 0.0;
        self.activation_bytes = 0;
        self.cudnn_workspace = 0;
        self.peak_workspace_bytes = 0;
        self.timed_plans = 0;
        self.setup_ms = [0.0; 4];
        self.device_used = [0; 4];
    }

    pub(super) fn activation_layout(&self, s: Gfisrv2Shape) -> ActivationLayout {
        let pixels = s.batch() * s.pixels();
        let b = s.height() * (s.width() / 2 + 1);
        let mut layout = ActivationLayout::default();
        if !self.reduced() {
            let frequency_bytes = s.batch() * b * 2 * FOURIER * 4;
            layout.initial = pixels * CHANNELS * 4;
            layout.state = pixels * CHANNELS * 4;
            layout.norm = pixels * CHANNELS * 4;
            layout.projected = pixels * 2 * HIDDEN * 4;
            layout.gated = pixels * HIDDEN * 4;
            layout.spectrum = frequency_bytes;
            layout.freq_a = frequency_bytes;
            layout.freq_b = frequency_bytes;
        } else {
            let state_elem = Self::element_bytes(self.half_io());
            let proj_ch = if self.fused_conv {
                2 * CHANNELS
            } else {
                2 * HIDDEN
            };
            let fft_bytes = pixels * FOURIER * 4;
            let freq_elem = Self::element_bytes(self.half_io());
            let freq_bytes = s.batch() * b * FREQ_LANES * freq_elem;
            layout.freq_stride = (freq_bytes + 255) & !255;
            layout.initial = pixels * CHANNELS * state_elem;
            layout.state = pixels * CHANNELS * state_elem;
            layout.norm = pixels * CHANNELS * 2;
            layout.projected = pixels * proj_ch * 2;
            layout.gated = pixels * HIDDEN * 2;
            layout.spectrum = s.batch() * b * 2 * FOURIER * 4;
            layout.fft_buf = fft_bytes.max(layout.freq_stride + freq_bytes);
        }
        layout
    }

    pub(super) fn ensure_staging(&mut self) -> Result<()> {
        let bytes = self.shape.rgb_len(Self::element_bytes(self.half_io()))?;
        ensure_staging(
            &self.shared.primary,
            &mut self.stage_in,
            &mut self.stage_out,
            (bytes, bytes * (SCALE as usize) * (SCALE as usize)),
            [
                "GFISRv2 staging buffers",
                "GFISRv2 staging input",
                "GFISRv2 staging output",
            ],
        )
    }
}
