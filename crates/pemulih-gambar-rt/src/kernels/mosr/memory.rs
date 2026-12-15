//! Per-shape buffer layout, staging, workspace allocation, and graph capture setup.

use super::network::{MosrShape, UpsamplerKind};
use super::{KernelFn, MosrSession, PLAN_SCHEMA, RGB_LANES, lanes};
use crate::error::{InferError, Result, narrow};
use crate::kernels::{ConvDims, ensure_staging};
use pemulih_gambar_common::ModelFamily;
use pemulih_gambar_cuda::{
    CudaError, CudaGraphExec, CudaPlanCache, DeviceBuffer, device_used_bytes, memset_d8_async,
    require_device_memory,
};
use std::time::Instant;

impl MosrSession {
    pub(super) fn arena_channels(&self) -> usize {
        let d = self.arch.d();
        let hd = self.arch.hd();
        let s = self.arch.s();
        let rgb_ch = if self.fp32 { 3 } else { RGB_LANES };
        let proj_ch = if self.fp32 { 2 * hd } else { lanes(2 * hd) };
        let gated_ch = if self.fp32 { hd } else { lanes(hd) };
        let scratch_ch = if self.fused_gate {
            hd + 2 * d
        } else {
            proj_ch + gated_ch
        };
        let body_ch = rgb_ch + d + d + scratch_ch;
        let up_ch = if self.arch.upsampler == UpsamplerKind::Dys as u32 {
            let off_ch = if self.fp32 {
                self.arch.offset_ch()
            } else {
                lanes(self.arch.offset_ch())
            };
            let end_ch = (if self.fp32 { 3 } else { RGB_LANES }) * s * s;
            d + (2 * off_ch).max(end_ch) + d * s * s
        } else {
            let up_ens = if self.fold_gps {
                1
            } else {
                self.arch.gps_ensemble()
            };
            let raw_up = 3 * s * s * up_ens;
            d + if self.fp32 { raw_up } else { lanes(raw_up) }
        };
        body_ch.max(up_ch)
    }

    pub(super) fn release_shape(&mut self) {
        self.executable = None;
        self.variants.clear();
        self.plans.clear();
        self.plan_cache = CudaPlanCache::new(ModelFamily::MoSR.id(), PLAN_SCHEMA, true);
        let ctx = self.shared.primary.context;
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.scratch = DeviceBuffer::empty(ctx);
        self.arena = DeviceBuffer::empty(ctx);
        self.rgb_buf = 0;
        self.state = 0;
        self.norm_out = 0;
        self.projected = 0;
        self.gated = 0;
        self.upsample_buf = 0;
        self.dys_off_buf = 0;
        self.dys_scp_buf = 0;
        self.dys_smp_buf = 0;
        self.dys_end_buf = 0;
        self.shape = MosrShape::default();
        self.activation_bytes = 0;
        self.workspace_bytes = 0;
        self.peak_workspace_bytes = 0;
        self.setup_ms = [0.0; 4];
        self.device_used = [0; 4];
        self.timed_plans = 0;
        self.fp16_fallback_plans = 0;
    }

    pub(super) fn ensure_staging(&mut self) -> Result<()> {
        let bytes = self.shape.rgb_bytes(self.fp16);
        let s = self.arch.s();
        ensure_staging(
            &self.shared.primary,
            &mut self.stage_in,
            &mut self.stage_out,
            (bytes, bytes * s * s),
            [
                "MoSR staging buffers",
                "MoSR staging input",
                "MoSR staging output",
            ],
        )
    }

    pub(super) fn prepare(&mut self, requested: MosrShape) -> Result<()> {
        if self.shape == requested {
            return Ok(());
        }
        self.wait()?;
        self.release_shape();
        let res = self.prepare_inner(requested);
        if res.is_err() {
            let _ = self.stream.synchronize();
            self.release_shape();
        }
        res
    }

    fn prepare_inner(&mut self, requested: MosrShape) -> Result<()> {
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;

        let t0 = Instant::now();
        self.device_used[0] = device_used_bytes()?;
        self.shape = requested;
        let pixels = requested.pixels();
        let elem = if self.fp32 { 4 } else { 2 };
        let d = self.arch.d();
        let hd = self.arch.hd();
        let s = self.arch.s();
        let rgb_ch = if self.fp32 { 3 } else { RGB_LANES };
        let proj_ch = if self.fp32 { 2 * hd } else { lanes(2 * hd) };
        let gated_ch = if self.fp32 { hd } else { lanes(hd) };
        let scratch_ch = if self.fused_gate {
            hd + 2 * d
        } else {
            proj_ch + gated_ch
        };
        let tail_proj_ch = if self.fused_gate { 2 * d } else { proj_ch };
        let total_ch = self.arena_channels();
        let activation_bytes = pixels * total_ch * elem;
        let stage_bytes = if self.graph {
            requested.rgb_bytes(self.fp16) * (1 + s * s)
        } else {
            0
        };
        require_device_memory(activation_bytes + stage_bytes, "MoSR shape buffers", dev)?;
        self.arena = DeviceBuffer::alloc(ctx, dev, activation_bytes, "MoSR arena buffer")?;
        self.activation_bytes = activation_bytes;

        let arena_ptr = self.arena.as_ptr();
        self.state = arena_ptr;
        self.norm_out = self.state + (pixels * d * elem) as u64;
        self.projected = self.norm_out + (pixels * d * elem) as u64;
        self.gated = self.projected + (pixels * tail_proj_ch * elem) as u64;
        self.rgb_buf = self.projected + (pixels * scratch_ch * elem) as u64;
        self.upsample_buf = self.state + (pixels * d * elem) as u64;

        if self.arch.upsampler == UpsamplerKind::Dys as u32 {
            let off_ch = if self.fp32 {
                self.arch.offset_ch()
            } else {
                lanes(self.arch.offset_ch())
            };
            let end_ch = (if self.fp32 { 3 } else { RGB_LANES }) * s * s;
            let off_bytes = (pixels * off_ch * elem) as u64;
            let off_region = (pixels * (2 * off_ch).max(end_ch) * elem) as u64;
            self.dys_off_buf = self.state + (pixels * d * elem) as u64;
            self.dys_scp_buf = self.dys_off_buf + off_bytes;
            self.dys_smp_buf = self.dys_off_buf + off_region;
            self.dys_end_buf = self.dys_off_buf;
        }
        self.device_used[1] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let stream_raw = self.stream.raw();
        self.bind_stream(stream_raw)?;
        let mut a_ptr = arena_ptr;
        // The arena can hold more elements than `checked_shape` bounds, and the kernel takes `int`.
        let noise_count = narrow(pixels * total_ch, "MoSR arena element count")?;
        self.elementwise(
            stream_raw,
            if self.fp32 {
                KernelFn::FillNoiseF32
            } else {
                KernelFn::FillNoiseF16
            },
            noise_count,
            &mut [(&mut a_ptr as *mut u64).cast()],
        )?;

        self.load_plan_cache();
        let h = self.shape.h;
        let w = self.shape.w;
        self.make_plan(
            ConvDims {
                h,
                w,
                cin: rgb_ch,
                cout: d,
            },
            3,
            self.rgb_buf,
            self.state,
        )?;
        if !self.fused_gate {
            self.make_plan(
                ConvDims {
                    h,
                    w,
                    cin: d,
                    cout: proj_ch,
                },
                3,
                self.norm_out,
                self.projected,
            )?;
            self.make_plan(
                ConvDims {
                    h,
                    w,
                    cin: gated_ch,
                    cout: d,
                },
                3,
                self.gated,
                self.norm_out,
            )?;
        }
        self.make_plan(
            ConvDims {
                h,
                w,
                cin: d,
                cout: 2 * d,
            },
            3,
            self.state,
            self.projected,
        )?;
        self.make_plan(
            ConvDims {
                h,
                w,
                cin: 2 * d,
                cout: d,
            },
            3,
            self.projected,
            self.gated,
        )?;
        self.make_plan(
            ConvDims {
                h,
                w,
                cin: d,
                cout: d,
            },
            1,
            self.gated,
            self.state,
        )?;
        self.make_plan(
            ConvDims {
                h,
                w,
                cin: d,
                cout: d,
            },
            3,
            self.norm_out,
            self.gated,
        )?;
        self.make_plan(
            ConvDims {
                h,
                w,
                cin: rgb_ch,
                cout: d,
            },
            1,
            self.rgb_buf,
            self.projected,
        )?;
        if self.arch.upsampler == UpsamplerKind::Dys as u32 {
            let off_ch = if self.fp32 {
                self.arch.offset_ch()
            } else {
                lanes(self.arch.offset_ch())
            };
            let end_out = if self.fp32 { 3 } else { RGB_LANES };
            self.make_plan(
                ConvDims {
                    h,
                    w,
                    cin: d,
                    cout: off_ch,
                },
                1,
                self.state,
                self.dys_off_buf,
            )?;
            self.make_plan(
                ConvDims {
                    h: self.arch.scale * h,
                    w: self.arch.scale * w,
                    cin: d,
                    cout: end_out,
                },
                1,
                self.dys_smp_buf,
                self.dys_end_buf,
            )?;
        } else {
            let up_ens = if self.fold_gps {
                1
            } else {
                self.arch.gps_ensemble()
            };
            let up_raw = 3 * s * s * up_ens;
            let up_ch = if self.fp32 { up_raw } else { lanes(up_raw) };
            self.make_plan(
                ConvDims {
                    h,
                    w,
                    cin: d,
                    cout: up_ch,
                },
                3,
                self.state,
                self.upsample_buf,
            )?;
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
                operation: "MoSR cuDNN workspace",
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
            memset_d8_async(st_in, 0, requested.rgb_bytes(self.fp16), stream_raw)?;
            self.forward(st_in, st_out, stream_raw)?;
            self.stream.synchronize()?;
            self.setup_ms[2] = t2.elapsed().as_secs_f64() * 1000.0;

            let t3 = Instant::now();
            let exec = CudaGraphExec::capture(ctx, stream_raw, || {
                self.forward(st_in, st_out, stream_raw)
                    .map_err(|e| CudaError::Unsupported(e.to_string()))
            })?;
            self.executable = Some(exec);
            self.setup_ms[3] = t3.elapsed().as_secs_f64() * 1000.0;
        }
        self.device_used[3] = device_used_bytes()?;
        Ok(())
    }
}
