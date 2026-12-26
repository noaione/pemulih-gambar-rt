//! Shape validation, activation buffer sizing, staging buffers, and per-shape preparation.

#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(feature = "cuda")]
use pemulih_gambar_common::ModelFamily;
use pemulih_gambar_common::Shape;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::{
    CudaError, CudaGraphExec, CudaPlanCache, DeviceBuffer, device_used_bytes, memset_d8_async,
};

#[cfg(feature = "cuda")]
use super::{
    CHANNELS, KernelFn, MoesrSession, PLAN_SCHEMA, REDUCED_HIDDEN, RGB_LANES, SCALE,
    count_per_pixel, lanes,
};
use super::{FULL_HIDDEN, MoesrShape, THREADS, expand_width};
use crate::error::{InferError, Result, narrow};
#[cfg(feature = "cuda")]
use crate::kernels::ensure_staging;

pub(super) fn checked_shape(shape: Shape) -> Result<MoesrShape> {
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
            "MoESR requires positive RGB NCHW dimensions that fit native indexing".into(),
        ));
    }
    if h == 1 || w == 1 {
        return Err(InferError::InvalidArgument(
            "MoESR reflection padding requires both spatial dimensions to be at least two".into(),
        ));
    }
    let total = u64::from(n)
        * u64::from((h + 1) & !1)
        * u64::from((w + 1) & !1)
        * (expand_width(FULL_HIDDEN) as u64);
    if total > (i32::MAX as u64) - (THREADS as u64) {
        return Err(InferError::InvalidArgument(
            "Requested MoESR shape exceeds native tensor indexing limits".into(),
        ));
    }
    // Guarantees for the rest of the session: n, h and w are positive `i32`s, and the padded
    // pixel count times 344 stays below `i32::MAX`, so kernel element counts fit `int`.
    Ok(MoesrShape {
        n: narrow(n, "MoESR batch size")?,
        h: narrow(h, "MoESR height")?,
        w: narrow(w, "MoESR width")?,
    })
}

#[cfg(feature = "cuda")]
impl MoesrSession {
    pub(super) fn release_shape(&mut self) {
        self.executable = None;
        self.variants.clear();
        self.plans.clear();
        self.plan_cache = CudaPlanCache::new(ModelFamily::MoESR.id(), PLAN_SCHEMA, true);
        let ctx = self.shared.primary.context;
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.scratch = DeviceBuffer::empty(ctx);
        self.initial = DeviceBuffer::empty(ctx).into();
        self.state = DeviceBuffer::empty(ctx).into();
        self.reduced = DeviceBuffer::empty(ctx).into();
        self.normalized = DeviceBuffer::empty(ctx).into();
        self.projected = DeviceBuffer::empty(ctx).into();
        self.gated = DeviceBuffer::empty(ctx).into();
        self.shape = MoesrShape::default();
        self.padded = MoesrShape::default();
        self.activation_bytes = 0;
        self.workspace_bytes = 0;
        self.peak_workspace_bytes = 0;
        self.setup_ms = [0.0; 4];
        self.device_used = [0; 4];
        self.timed_plans = 0;
    }

    pub(super) fn activation_sizes(&self, padded: MoesrShape) -> [usize; 6] {
        let pixels = padded.pixels();
        if self.fp32 {
            return [
                pixels * CHANNELS * 4,
                pixels * CHANNELS * 4,
                (pixels / 4) * CHANNELS * 4,
                pixels * CHANNELS * 4,
                pixels
                    * if self.fused_gate {
                        CHANNELS
                    } else {
                        2 * FULL_HIDDEN
                    }
                    * 4,
                pixels * FULL_HIDDEN * 4,
            ];
        }
        [
            pixels * CHANNELS * 2,
            pixels * CHANNELS * 2,
            (pixels / 4) * CHANNELS * 2,
            pixels * CHANNELS * 2,
            pixels
                * if self.fused_gate {
                    CHANNELS
                } else {
                    expand_width(FULL_HIDDEN)
                }
                * 2,
            pixels * lanes(FULL_HIDDEN) * 2,
        ]
    }

    pub(super) fn ensure_staging(&mut self) -> Result<()> {
        let bytes = self.shape.rgb_len(self.fp16);
        ensure_staging(
            &self.shared.primary,
            &mut self.stage_in,
            &mut self.stage_out,
            (bytes, bytes * (SCALE as usize) * (SCALE as usize)),
            [
                "MoESR staging buffers",
                "MoESR staging input",
                "MoESR staging output",
            ],
        )
    }

    fn prepare_inner(&mut self, requested: MoesrShape) -> Result<()> {
        if self.shape == requested {
            return Ok(());
        }
        self.wait()?;
        self.release_shape();

        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;

        let t0 = Instant::now();
        self.device_used[0] = device_used_bytes()?;
        self.shape = requested;
        self.padded = requested.padded();
        let sizes = self.activation_sizes(self.padded);
        let total_act: usize = sizes.iter().sum();
        self.initial =
            self.shared
                .activations
                .alloc(ctx, dev, 0, sizes[0], "MoESR initial buffer")?;
        self.state = self
            .shared
            .activations
            .alloc(ctx, dev, 1, sizes[1], "MoESR state buffer")?;
        self.reduced =
            self.shared
                .activations
                .alloc(ctx, dev, 2, sizes[2], "MoESR reduced buffer")?;
        self.normalized =
            self.shared
                .activations
                .alloc(ctx, dev, 3, sizes[3], "MoESR normalized buffer")?;
        self.projected =
            self.shared
                .activations
                .alloc(ctx, dev, 4, sizes[4], "MoESR projected buffer")?;
        self.gated = self
            .shared
            .activations
            .alloc(ctx, dev, 5, sizes[5], "MoESR gated buffer")?;
        self.activation_bytes = total_act;
        self.device_used[1] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let stream_raw = self.stream.raw();
        self.bind_stream(stream_raw)?;
        if self.fp32 {
            let count = self.padded.pixels_i32() * count_per_pixel(FULL_HIDDEN)?;
            self.elementwise(
                stream_raw,
                KernelFn::FillNoiseFp32,
                count,
                &mut [(&mut self.gated.as_ptr() as *mut u64).cast()],
            )?;
            self.load_plan_cache();
            self.prepare_plans_fp32(self.padded.h, self.padded.w)?;
        } else {
            let count = self.padded.pixels_i32() * count_per_pixel(lanes(FULL_HIDDEN))?;
            self.elementwise(
                stream_raw,
                KernelFn::FillNoise,
                count,
                &mut [(&mut self.gated.as_ptr() as *mut u64).cast()],
            )?;
            self.load_plan_cache();

            let h = self.padded.h;
            let w = self.padded.w;
            self.make_plan(h, w, RGB_LANES, CHANNELS)?;
            if !self.fused_gate {
                self.make_plan(h, w, CHANNELS, expand_width(FULL_HIDDEN))?;
                self.make_plan(h, w, lanes(FULL_HIDDEN), CHANNELS)?;
            }
            self.make_plan(h, w, CHANNELS, CHANNELS / 4)?;
            if !self.fused_gate {
                self.make_plan(h / 2, w / 2, CHANNELS, expand_width(REDUCED_HIDDEN))?;
                self.make_plan(h / 2, w / 2, lanes(REDUCED_HIDDEN), CHANNELS)?;
            }
            self.make_plan(h / 2, w / 2, CHANNELS, 4 * CHANNELS)?;
            self.make_plan(h, w, CHANNELS, 3 * (SCALE as usize) * (SCALE as usize))?;
        }

        self.stream.synchronize()?;
        self.device_used[2] = device_used_bytes()?;
        self.scratch = DeviceBuffer::empty(ctx);
        if self.workspace_bytes > 0
            && !self
                .scratch
                .ensure_scratch(stream_raw, self.workspace_bytes)?
        {
            return Err(InferError::Cuda(CudaError::OutOfMemory {
                operation: "MoESR cuDNN workspace",
            }));
        }
        let plan_key = self.plan_key;
        self.plan_cache.save(&plan_key);
        self.setup_ms[1] = t1.elapsed().as_secs_f64() * 1000.0;

        if self.graph {
            let t2 = Instant::now();
            self.ensure_staging()?;
            let st_in = self.stage_in.as_ptr();
            let st_out = self.stage_out.as_ptr();
            memset_d8_async(st_in, 0, requested.rgb_len(self.fp16), stream_raw)?;
            self.run_forward(st_in, st_out, stream_raw)?;
            self.stream.synchronize()?;
            self.setup_ms[2] = t2.elapsed().as_secs_f64() * 1000.0;

            let t3 = Instant::now();
            let exec = CudaGraphExec::capture(ctx, stream_raw, || {
                self.run_forward(st_in, st_out, stream_raw)
                    .map_err(|e| CudaError::Unsupported(e.to_string()))
            })?;
            self.executable = Some(exec);
            self.setup_ms[3] = t3.elapsed().as_secs_f64() * 1000.0;
        }
        self.device_used[3] = device_used_bytes()?;
        Ok(())
    }

    pub(super) fn prepare_with_fallback(&mut self, requested: MoesrShape) -> Result<()> {
        if self.shape == requested {
            return Ok(());
        }
        match self.prepare_inner(requested) {
            Ok(()) => Ok(()),
            Err(err @ InferError::Cuda(CudaError::OutOfMemory { .. }))
            | Err(err @ InferError::OutOfMemory(_)) => {
                let _ = self.stream.synchronize();
                self.release_shape();
                Err(err)
            }
            Err(err) => {
                let _ = self.stream.synchronize();
                self.release_shape();
                if !self.fused_gate {
                    return Err(err);
                }
                if self.disable_fused_gate(&err.to_string()).is_err() {
                    return Err(err);
                }
                self.prepare_inner(requested)
            }
        }
    }
}
