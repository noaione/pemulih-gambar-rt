//! Per-shape buffer layout, staging, workspace allocation, and graph capture setup for ESRGAN.

use super::network::EsrganShape;
use super::plan::PlanKind;
use super::{EsrganSession, KernelFn, PLAN_SCHEMA, lanes};
use crate::error::{InferError, Result, narrow};
use crate::kernels::{ConvDims, ensure_staging};
use pemulih_gambar_common::ModelFamily;
use pemulih_gambar_cuda::{
    CudaError, CudaGraphExec, CudaPlanCache, DeviceBuffer, device_used_bytes, memset_d8_async,
    require_device_memory,
};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RdbPath {
    StridedXyFused = 0,
    StridedXFused = 1,
    StridedXUnfused = 2,
    PackedFused = 3,
    PackedUnfused = 4,
}

/// Shortest tail strip; its halo adds about 14% to the tail.
const MIN_STRIP_ROWS: i32 = 32;

/// Byte offsets into the activation arena.
pub(super) struct ArenaLayout {
    rgb: usize,
    fea: usize,
    rrdb: usize,
    cat: usize,
    growth: usize,
    conv5: usize,
    tmp_gc: usize,
    packed_in: usize,
    tail_a: usize,
    tail_b: usize,
    window: i32,
    pub(super) bytes: usize,
}

impl EsrganSession {
    pub(super) fn arena_layout(&self, shape: EsrganShape) -> ArenaLayout {
        let elem = if self.fp32 { 4 } else { 2 };
        let pb = shape.body_pixels();
        let iscale = self.arch.internal_scale() as usize;
        let po = pb * iscale * iscale;
        let nf = self.arch.nf();
        let gc = self.arch.gc();
        let s_cat = self.arch.cat_channels();
        let packed = nf + 3 * gc;

        if self.use_fast_tail() {
            // The body output replaces `fea`; everything after it is free for the tail strips.
            let fea = 0;
            let rrdb = fea + pb * nf * elem;
            let cat = rrdb + pb * nf * elem;
            let mut tmp_gc = cat + pb * s_cat * elem;
            let packed_in = tmp_gc + pb * gc * elem;
            let conv5 = packed_in + pb * packed * elem;
            let (growth, body) = if self.use_direct_c5() {
                // Two residual buffers take turns at `cat` and `tmp_gc`; they share the growth.
                tmp_gc = cat + pb * nf * elem;
                let growth = tmp_gc + pb * nf * elem;
                (growth, growth + pb * 4 * gc * elem)
            } else {
                (cat + nf * elem, conv5 + pb * nf * elem)
            };
            let row = shape.wb as usize * iscale * iscale * nf * elem;
            let fit = ((body - rrdb) / (2 * row)) as i32 / 8 * 8;
            let window = fit.max(MIN_STRIP_ROWS).min(shape.hb);
            let strip = window as usize * row;
            return ArenaLayout {
                rgb: cat,
                fea,
                rrdb,
                cat,
                growth,
                conv5,
                tmp_gc,
                packed_in,
                tail_a: rrdb,
                tail_b: rrdb + strip,
                window,
                bytes: body.max(rrdb + 2 * strip),
            };
        }

        let in_ch = if self.fp32 {
            self.arch.in_nc_internal()
        } else {
            lanes(self.arch.in_nc_internal())
        };
        let rgb_out_ch = if self.fp32 { 3 } else { lanes(3) };
        // Buffer A holds rgb_buf initially, then tail ping-pong A (`po * nf` or `po * rgb_out_ch`).
        // Buffer B holds body activations OR tail ping-pong B (`po * nf`).
        let tail_b = (po * nf).max(po * rgb_out_ch).max(pb * in_ch) * elem;
        let fea = tail_b;
        let rrdb = fea + pb * nf * elem;
        let conv5 = rrdb + pb * nf * elem;
        let cat = conv5 + pb * nf * elem;
        let tmp_gc = cat + pb * s_cat * elem;
        let packed_in = tmp_gc + pb * gc * elem;
        // The planar trunk's second residual buffer is at `tmp_gc`, so `cat` has room for growth.
        let growth = if self.use_direct_c5() {
            cat + pb * nf * elem
        } else {
            cat + nf * elem
        };
        ArenaLayout {
            rgb: 0,
            fea,
            rrdb,
            cat,
            growth,
            conv5,
            tmp_gc,
            packed_in,
            tail_a: 0,
            tail_b,
            window: shape.hb,
            bytes: (packed_in + pb * packed * elem).max(tail_b + po * nf * elem),
        }
    }

    pub(super) fn release_shape(&mut self) {
        self.executable = None;
        self.variants.clear();
        self.plans.clear();
        self.plan_cache = CudaPlanCache::new(ModelFamily::ESRGAN.id(), PLAN_SCHEMA, true);
        let ctx = self.shared.primary.context;
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.scratch = DeviceBuffer::empty(ctx);
        self.arena = DeviceBuffer::empty(ctx);
        self.rgb_buf = 0;
        self.fea_buf = 0;
        self.rrdb_buf = 0;
        self.cat_buf = 0;
        self.growth_buf = 0;
        self.conv5_buf = 0;
        self.tmp_gc_buf = 0;
        self.packed_in_buf = 0;
        self.tail_a = 0;
        self.tail_b = 0;
        self.tail_window = 0;
        self.shape = EsrganShape::default();
        self.activation_bytes = 0;
        self.workspace_bytes = 0;
        self.peak_workspace_bytes = 0;
        self.setup_ms = [0.0; 4];
        self.device_used = [0; 4];
        self.timed_plans = 0;
        self.fp16_fallback_plans = 0;
    }

    pub(super) fn ensure_staging(&mut self) -> Result<()> {
        let in_bytes = self.shape.rgb_in_bytes(self.fp16);
        let out_bytes = self.shape.rgb_out_bytes(self.arch.scale, self.fp16);
        ensure_staging(
            &self.shared.primary,
            &mut self.stage_in,
            &mut self.stage_out,
            (in_bytes, out_bytes),
            [
                "ESRGAN staging buffers",
                "ESRGAN staging input",
                "ESRGAN staging output",
            ],
        )
    }

    pub(super) fn prepare(&mut self, requested: EsrganShape) -> Result<()> {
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

    fn bias_ptr(
        &self,
        offset_f32: usize,
        offset_f16: usize,
    ) -> pemulih_gambar_cuda::sys::cuda::CUdeviceptr {
        self.weights
            + if self.fp16 {
                offset_f16 as u64
            } else {
                offset_f32 as u64
            }
    }

    fn prepare_inner(&mut self, requested: EsrganShape) -> Result<()> {
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;

        let t0 = Instant::now();
        self.device_used[0] = device_used_bytes()?;
        self.shape = requested;
        let elem = if self.fp32 { 4 } else { 2 };
        let pb = requested.body_pixels();
        let nf = self.arch.nf();
        let gc = self.arch.gc();
        let s_cat = self.arch.cat_channels();
        let in_ch = if self.fp32 {
            self.arch.in_nc_internal()
        } else {
            lanes(self.arch.in_nc_internal())
        };
        let rgb_out_ch = if self.fp32 { 3 } else { lanes(3) };

        let layout = self.arena_layout(requested);
        let activation_bytes = layout.bytes;
        let stage_bytes = if self.graph {
            requested.rgb_in_bytes(self.fp16) + requested.rgb_out_bytes(self.arch.scale, self.fp16)
        } else {
            0
        };
        require_device_memory(activation_bytes + stage_bytes, "ESRGAN shape buffers", dev)?;
        self.arena = DeviceBuffer::alloc(ctx, dev, activation_bytes, "ESRGAN arena buffer")?;
        self.activation_bytes = activation_bytes;

        let arena_ptr = self.arena.as_ptr();
        self.rgb_buf = arena_ptr + layout.rgb as u64;
        self.fea_buf = arena_ptr + layout.fea as u64;
        self.rrdb_buf = arena_ptr + layout.rrdb as u64;
        self.cat_buf = arena_ptr + layout.cat as u64;
        self.growth_buf = arena_ptr + layout.growth as u64;
        self.conv5_buf = arena_ptr + layout.conv5 as u64;
        self.tmp_gc_buf = arena_ptr + layout.tmp_gc as u64;
        self.packed_in_buf = arena_ptr + layout.packed_in as u64;
        self.tail_a = arena_ptr + layout.tail_a as u64;
        self.tail_b = arena_ptr + layout.tail_b as u64;
        self.tail_window = layout.window;

        self.device_used[1] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let stream_raw = self.stream.raw();
        self.bind_stream(stream_raw)?;
        let mut a_ptr = arena_ptr;
        let total_elems = narrow(activation_bytes / elem, "ESRGAN arena element count")?;
        self.elementwise(
            stream_raw,
            if self.fp32 {
                KernelFn::FillNoiseF32
            } else {
                KernelFn::FillNoiseF16
            },
            total_elems,
            &mut [(&mut a_ptr as *mut u64).cast()],
        )?;

        self.load_plan_cache();
        let hb = self.shape.hb;
        let wb = self.shape.wb;

        // 1. Stem: conv_first
        let stem = self.device_model.conv_first;
        self.make_plan(
            ConvDims {
                h: hb,
                w: wb,
                cin: in_ch,
                cout: nf,
            },
            PlanKind::Unfused,
            self.rgb_buf,
            self.fea_buf,
            self.weights + stem.weight as u64,
            0,
        )?;

        // 2. RDB, body shortcut, upconvs, hr_conv0: skipped when Winograd executes them directly.
        self.tail_fused = vec![false; self.arch.upsample_stages + 1];
        if self.use_winograd() {
            self.rdb_path = RdbPath::StridedXyFused;
            let scale = self.arch.internal_scale();
            let cur_h = hb * scale;
            let cur_w = wb * scale;
            let is_odd_stages = self.arch.upsample_stages % 2 == 1;
            let hr1_in = if is_odd_stages {
                self.tail_a
            } else {
                self.tail_b
            };
            let hr1_out = if is_odd_stages {
                self.tail_b
            } else {
                self.tail_a
            };
            let hr1 = self.device_model.hr_conv1;
            self.make_plan(
                ConvDims {
                    h: cur_h,
                    w: cur_w,
                    cin: nf,
                    cout: rgb_out_ch,
                },
                PlanKind::Unfused,
                hr1_in,
                hr1_out,
                self.weights + hr1.weight as u64,
                0,
            )?;
        } else {
            let rdb0 = self.device_model.blocks[0].rdbs[0];
            let mut chosen_rdb = None;
            if self.fp32 {
                // FP32 NCHW: if N == 1, RDB inputs/outputs in cat_buf are contiguous planes!
                let kind = PlanKind::Unfused;
                for (i, &c) in rdb0.convs.iter().enumerate().take(4) {
                    let in_ptr = if self.shape.n == 1 {
                        self.cat_buf
                    } else {
                        self.packed_in_buf
                    };
                    let out_ptr = if self.shape.n == 1 {
                        self.cat_buf + (pb * (nf + i * gc) * 4) as u64
                    } else {
                        self.tmp_gc_buf
                    };
                    self.make_plan(
                        ConvDims {
                            h: hb,
                            w: wb,
                            cin: nf + i * gc,
                            cout: gc,
                        },
                        kind,
                        in_ptr,
                        out_ptr,
                        self.weights + c.weight as u64,
                        0,
                    )?;
                }
                chosen_rdb = Some(RdbPath::PackedUnfused);
            } else if self.use_direct_rdb() {
                chosen_rdb = Some(RdbPath::StridedXyFused);
            } else {
                let candidates = match self.rdb_mode {
                    1 => &[
                        (RdbPath::StridedXFused, PlanKind::StridedXLeaky),
                        (RdbPath::StridedXUnfused, PlanKind::StridedXUnfused),
                        (RdbPath::PackedFused, PlanKind::FusedLeaky),
                        (RdbPath::PackedUnfused, PlanKind::Unfused),
                    ][..],
                    2 => &[
                        (RdbPath::PackedFused, PlanKind::FusedLeaky),
                        (RdbPath::PackedUnfused, PlanKind::Unfused),
                    ][..],
                    _ => &[
                        (RdbPath::StridedXyFused, PlanKind::StridedXyLeaky),
                        (RdbPath::StridedXFused, PlanKind::StridedXLeaky),
                        (RdbPath::StridedXUnfused, PlanKind::StridedXUnfused),
                        (RdbPath::PackedFused, PlanKind::FusedLeaky),
                        (RdbPath::PackedUnfused, PlanKind::Unfused),
                    ][..],
                };
                for &(path, kind) in candidates {
                    let mut ok = true;
                    for (i, &c) in rdb0.convs.iter().enumerate().take(4) {
                        let in_ptr = if matches!(
                            kind,
                            PlanKind::StridedXyLeaky
                                | PlanKind::StridedXLeaky
                                | PlanKind::StridedXUnfused
                        ) {
                            self.cat_buf
                        } else {
                            self.packed_in_buf
                        };
                        let out_ptr = if kind == PlanKind::StridedXyLeaky {
                            self.cat_buf + ((nf + i * gc) * elem) as u64
                        } else {
                            self.tmp_gc_buf
                        };
                        let b_ptr = self.bias_ptr(c.bias, c.bias_half);
                        if !self.try_make_plan(
                            ConvDims {
                                h: hb,
                                w: wb,
                                cin: nf + i * gc,
                                cout: gc,
                            },
                            kind,
                            in_ptr,
                            out_ptr,
                            self.weights + c.weight as u64,
                            b_ptr,
                        )? {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        chosen_rdb = Some(path);
                        break;
                    }
                }
            }
            self.rdb_path = chosen_rdb.ok_or_else(|| {
                InferError::InvalidArgument(
                    "No cuDNN convolution plan available for ESRGAN RDB".into(),
                )
            })?;

            if !self.use_direct_c5() {
                // 3. RDB conv5 (192 -> 64)
                let c5 = rdb0.convs[4];
                self.make_plan(
                    ConvDims {
                        h: hb,
                        w: wb,
                        cin: s_cat,
                        cout: nf,
                    },
                    PlanKind::Unfused,
                    self.cat_buf,
                    self.conv5_buf,
                    self.weights + c5.weight as u64,
                    0,
                )?;

                // 4. conv_body (nf -> nf)
                let cb = self.device_model.conv_body;
                self.make_plan(
                    ConvDims {
                        h: hb,
                        w: wb,
                        cin: nf,
                        cout: nf,
                    },
                    PlanKind::Unfused,
                    self.rrdb_buf,
                    self.conv5_buf,
                    self.weights + cb.weight as u64,
                    0,
                )?;
            }

            // 5. upconvs: skipped when use_fast_tail() runs fused Nearest2x + Conv3x3(2x2 LR) + LeakyReLU.
            let mut cur_h = self.tail_window;
            let mut cur_w = wb;
            let fast_tail = self.use_fast_tail();
            let mut cur_ptr = self.tail_a;
            let mut other_ptr = self.tail_b;
            for (stage, up) in self.device_model.upconvs.clone().into_iter().enumerate() {
                cur_h *= 2;
                cur_w *= 2;
                if fast_tail {
                    std::mem::swap(&mut cur_ptr, &mut other_ptr);
                    continue;
                }
                let (in_buf, out_buf) = (self.tail_b, self.tail_a);
                let b_ptr = self.bias_ptr(up.bias, up.bias_half);
                let fused = !self.fp32
                    && self.try_make_plan(
                        ConvDims {
                            h: cur_h,
                            w: cur_w,
                            cin: nf,
                            cout: nf,
                        },
                        PlanKind::FusedLeaky,
                        in_buf,
                        out_buf,
                        self.weights + up.weight as u64,
                        b_ptr,
                    )?;
                self.tail_fused[stage] = fused;
                if !fused {
                    self.make_plan(
                        ConvDims {
                            h: cur_h,
                            w: cur_w,
                            cin: nf,
                            cout: nf,
                        },
                        PlanKind::Unfused,
                        in_buf,
                        out_buf,
                        self.weights + up.weight as u64,
                        0,
                    )?;
                }
            }

            let (hr0_in, hr0_out) = (cur_ptr, other_ptr);
            let (leaky, unfused) = if fast_tail {
                (PlanKind::StripLeaky, PlanKind::StripUnfused)
            } else {
                (PlanKind::FusedLeaky, PlanKind::Unfused)
            };
            let hr0 = self.device_model.hr_conv0;
            let hr0_bias = self.bias_ptr(hr0.bias, hr0.bias_half);
            let hr0_fused = !self.fp32
                && self.try_make_plan(
                    ConvDims {
                        h: cur_h,
                        w: cur_w,
                        cin: nf,
                        cout: nf,
                    },
                    leaky,
                    hr0_in,
                    hr0_out,
                    self.weights + hr0.weight as u64,
                    hr0_bias,
                )?;
            self.tail_fused[self.arch.upsample_stages] = hr0_fused;
            if !hr0_fused {
                self.make_plan(
                    ConvDims {
                        h: cur_h,
                        w: cur_w,
                        cin: nf,
                        cout: nf,
                    },
                    unfused,
                    hr0_in,
                    hr0_out,
                    self.weights + hr0.weight as u64,
                    0,
                )?;
            }

            if !fast_tail {
                let hr1 = self.device_model.hr_conv1;
                let hr1_out = hr0_in;
                self.make_plan(
                    ConvDims {
                        h: cur_h,
                        w: cur_w,
                        cin: nf,
                        cout: rgb_out_ch,
                    },
                    PlanKind::Unfused,
                    hr0_out,
                    hr1_out,
                    self.weights + hr1.weight as u64,
                    0,
                )?;
            }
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
                operation: "ESRGAN cuDNN workspace",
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
            memset_d8_async(st_in, 0, requested.rgb_in_bytes(self.fp16), stream_raw)?;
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
