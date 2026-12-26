//! Shape validation, buffer sizing, and activation/workspace allocation.

use pemulih_gambar_common::{ModelFamily, Shape};
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_cuda::{CudaPlanCache, DeviceBuffer, device_used_bytes, memset_d8_async};

use super::{GaterShape, Gaterv2Session, MAX_LEVELS, PLAN_SCHEMA, THREADS};
use crate::error::{InferError, Result, narrow};
use crate::kernels::ensure_staging;

impl Gaterv2Session {
    pub(super) const fn io_element(&self) -> u64 {
        if self.fp16 { 2 } else { 4 }
    }

    pub(super) const fn feat_element(&self) -> u64 {
        if self.fp32 { 4 } else { 2 }
    }

    pub(super) fn checked(&self, shape: Shape) -> Result<GaterShape> {
        if shape.rank != 4 || shape.dimensions[1] != 3 {
            return Err(InferError::InvalidArgument(
                "GateRV2 input requires RGB NCHW".into(),
            ));
        }
        let n = shape.dimensions[0];
        let h = shape.dimensions[2];
        let w = shape.dimensions[3];
        if n == 0 || h == 0 || w == 0 || n > 4096 || h > 65536 || w > 65536 {
            return Err(InferError::InvalidArgument(
                "Batch, height and width must be positive and fit native indexing".into(),
            ));
        }
        // Bounds above (batch <= 4096, h/w <= 65536) keep every value inside i32.
        let n: i32 = narrow(n, "GateRV2 batch")?;
        let h: i32 = narrow(h, "GateRV2 height")?;
        let w: i32 = narrow(w, "GateRV2 width")?;
        let align = self.arch.alignment;
        let pad_h = (align - h % align) % align;
        let pad_w = (align - w % align) % align;
        if pad_h >= h || pad_w >= w {
            return Err(InferError::InvalidArgument(format!(
                "GateRV2 reflection padding is invalid for {h}x{w}"
            )));
        }
        Ok(GaterShape { n, h, w })
    }

    pub(super) const fn padded(&self, shape: GaterShape) -> GaterShape {
        let align = self.arch.alignment;
        GaterShape {
            n: shape.n,
            h: (shape.h + align - 1) / align * align,
            w: (shape.w + align - 1) / align * align,
        }
    }

    pub(super) fn total_elements(&self, p: GaterShape) -> Result<u64> {
        let total = (p.n as u64) * (p.h as u64) * (p.w as u64) * 3 * self.arch.base as u64;
        if total > (i32::MAX as u64) - 256 {
            return Err(InferError::InvalidArgument(
                "Requested shape exceeds native tensor indexing limits".into(),
            ));
        }
        Ok(total)
    }

    pub(super) const fn tokens(&self) -> i32 {
        (self.prepared.h >> self.arch.levels) * (self.prepared.w >> self.arch.levels)
    }

    pub(super) const fn chunks(&self) -> i32 {
        (self.tokens() + 63) / 64
    }

    pub(super) const fn gate_grid(channels: i32, h: i32, w: i32, n: i32) -> (u32, u32, u32) {
        let columns = THREADS / (channels / 2);
        (
            ((w + columns - 1) / columns) as u32,
            ((h + 3) / 4) as u32,
            n as u32,
        )
    }

    pub(super) fn io_bytes_for(&self, s: GaterShape) -> u64 {
        (s.n as u64) * 3 * (s.h as u64) * (s.w as u64) * self.io_element()
    }

    pub(super) fn arena_bytes_for(&self, s: GaterShape) -> u64 {
        let n = s.n as u64;
        let pixels = (s.h as u64) * (s.w as u64);
        let levels = self.arch.levels;
        let aligned = |b: u64| (b + 255) & !255;
        let elem = self.feat_element();
        let features =
            |level: usize| n * (self.arch.dim(level) as u64) * (pixels >> (2 * level)) * elem;
        let mut prefix = 0u64;
        let mut skip_ends = [0u64; MAX_LEVELS + 1];
        for (level, slot) in skip_ends.iter_mut().enumerate().take(levels + 1) {
            prefix += aligned(features(level));
            *slot = prefix;
        }
        let l = self.arch.latent_dim() as u64;
        let k = self.arch.keys() as u64;
        let t = pixels >> (2 * levels);
        let c = t.div_ceil(64);
        prefix += aligned(n * t * (2 * k + l) * 4);
        prefix += aligned(n * k * 4);
        prefix += aligned(n * l * 4);
        prefix += aligned(n * k * l * 4);
        if c > 1 {
            prefix += aligned(n * c * k * 4);
            prefix += aligned(n * c * l * 4);
            prefix += aligned(n * c * k * l * 4);
        }
        let mut projection_end = prefix + aligned(3 * features(levels));
        for level in 0..levels {
            let size = features(level);
            let proj = aligned(3 * size).max(aligned(size) + aligned(2 * size));
            projection_end = projection_end
                .max(skip_ends[level] + proj)
                .max(skip_ends[level + 1] + aligned(size));
        }
        let share_norm = self.arch.base != 48;
        let gate_bytes = aligned(3 * features(0) / 2);
        let gate_offset = projection_end + if share_norm { 0 } else { aligned(features(0)) };
        gate_offset + gate_bytes
    }

    pub(super) fn local_part_bytes_for(&self, s: GaterShape) -> u64 {
        let mut parts = 0u64;
        for level in 0..self.arch.levels {
            let dim = self.arch.dim(level);
            let grid = Self::gate_grid(dim, s.h >> level, s.w >> level, 1);
            parts = parts.max(u64::from(grid.0) * u64::from(grid.1) * (dim as u64));
        }
        (s.n as u64) * parts * 4
    }

    pub(super) const fn multiplier_bytes_for(&self, s: GaterShape) -> u64 {
        (s.n as u64) * 256 * 4
    }

    pub(super) fn allocate_activations(&mut self, s: GaterShape, stream: CUstream) -> Result<()> {
        let n = s.n as u64;
        let pixels = (s.h as u64) * (s.w as u64);
        let levels = self.arch.levels;
        let aligned = |b: u64| (b + 255) & !255;
        let elem = self.feat_element();
        let features =
            |level: usize| n * (self.arch.dim(level) as u64) * (pixels >> (2 * level)) * elem;
        let mut prefix = 0u64;
        let mut skip_offsets = [0u64; MAX_LEVELS + 1];
        let mut skip_ends = [0u64; MAX_LEVELS + 1];
        let mut projection_sizes = [0u64; MAX_LEVELS + 1];
        for level in 0..=levels {
            let off = prefix;
            prefix += aligned(features(level));
            skip_offsets[level] = off;
            skip_ends[level] = prefix;
        }
        let mut reserve = |bytes: u64| -> u64 {
            let off = prefix;
            prefix += aligned(bytes);
            off
        };
        let l = self.arch.latent_dim() as u64;
        let k = self.arch.keys() as u64;
        let t = pixels >> (2 * levels);
        let c = t.div_ceil(64);
        let qkv_offset = reserve(n * t * (2 * k + l) * 4);
        let key_offset = reserve(n * k * 4);
        let value_offset = reserve(n * l * 4);
        let matrix_offset = reserve(n * k * l * 4);
        let key_part_offset = reserve(if c > 1 { n * c * k * 4 } else { 0 });
        let value_part_offset = reserve(if c > 1 { n * c * l * 4 } else { 0 });
        let matrix_part_offset = reserve(if c > 1 { n * c * k * l * 4 } else { 0 });
        projection_sizes[levels] = aligned((if self.fp32 { 3 } else { 2 }) * features(levels));
        let mut projection_end = prefix + projection_sizes[levels];
        for level in 0..levels {
            let size = features(level);
            projection_sizes[level] = aligned(3 * size).max(aligned(size) + aligned(2 * size));
            projection_end = projection_end
                .max(skip_ends[level] + projection_sizes[level])
                .max(skip_ends[level + 1] + aligned(size));
        }
        let share_norm = self.arch.base != 48;
        let gate_bytes = aligned(3 * features(0) / 2);
        let gate_offset = projection_end + if share_norm { 0 } else { aligned(features(0)) };
        let arena_bytes = gate_offset + gate_bytes;

        let arena_len: usize = narrow(arena_bytes, "GateRV2 arena bytes")?;
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;
        self.arena =
            self.shared
                .activations
                .alloc(ctx, dev, 0, arena_len.max(256), "GateRV2 arena")?;
        self.activation_bytes += arena_len;
        let arena_ptr = self.arena.as_ptr();
        memset_d8_async(arena_ptr, 0, arena_len, stream)?;

        self.norm = arena_ptr + projection_end;
        self.gated = arena_ptr + gate_offset;
        for level in 0..levels {
            self.skips[level] = arena_ptr + skip_offsets[level];
            self.projected[level] = self.norm - projection_sizes[level];
            self.downsampled[level] = self.norm - aligned(features(level + 1));
            self.upsampled[level] = self.norm - aligned(features(level));
        }
        self.projected[levels] = self.norm - projection_sizes[levels];
        self.latent_x = arena_ptr + skip_offsets[levels];
        self.qkv = arena_ptr + qkv_offset;
        self.key_sum = arena_ptr + key_offset;
        self.value_sum = arena_ptr + value_offset;
        self.matrix = arena_ptr + matrix_offset;
        self.key_part = if c > 1 {
            arena_ptr + key_part_offset
        } else {
            0
        };
        self.value_part = if c > 1 {
            arena_ptr + value_part_offset
        } else {
            0
        };
        self.matrix_part = if c > 1 {
            arena_ptr + matrix_part_offset
        } else {
            0
        };
        Ok(())
    }

    pub(super) fn release_shape(&mut self) {
        self.executable = None;
        self.convolutions.clear();
        self.fp32_variants.clear();
        self.fp32_convs.clear();
        self.gemms.clear();
        self.plan_cache = CudaPlanCache::new(ModelFamily::GateRV2.id(), PLAN_SCHEMA, self.fp32);
        let ctx = self.shared.primary.context;
        self.arena = DeviceBuffer::empty(ctx).into();
        self.local_part = DeviceBuffer::empty(ctx).into();
        self.multiplier = DeviceBuffer::empty(ctx).into();
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.scratch = DeviceBuffer::empty(ctx);
        self.prepared = GaterShape::default();
        self.request = GaterShape::default();
        self.activation_bytes = 0;
        self.workspace_bytes = 0;
        self.peak_workspace_bytes = 0;
        self.io_bytes = 0;
        self.setup_ms = [0.0; 4];
        self.startup_used = [0; 4];
        self.timed_plans = 0;
    }

    pub(super) fn resize_workspace(&mut self, bytes: usize) -> Result<()> {
        let ctx = self.shared.primary.context;
        if bytes == self.scratch.len() {
            return Ok(());
        }
        self.stream.synchronize()?;
        self.scratch = DeviceBuffer::empty(ctx);
        if bytes > 0 {
            self.scratch =
                DeviceBuffer::alloc(ctx, self.shared.primary.device, bytes, "GateRV2 workspace")?;
            self.peak_workspace_bytes = self.peak_workspace_bytes.max(bytes);
            self.startup_used[1] = self.startup_used[1].max(device_used_bytes()?);
        }
        Ok(())
    }

    pub(super) fn ensure_workspace(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.scratch.len() {
            self.resize_workspace(bytes)?;
        }
        Ok(())
    }

    pub(super) fn ensure_staging(&mut self) -> Result<()> {
        let bytes: usize = narrow(self.io_bytes, "GateRV2 staging bytes")?;
        ensure_staging(
            &self.shared.primary,
            &mut self.stage_in,
            &mut self.stage_out,
            (bytes, bytes),
            [
                "GateRV2 staging buffers",
                "GateRV2 staging input",
                "GateRV2 staging output",
            ],
        )
    }
}
