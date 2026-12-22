//! Shape preparation, cuDNN plan selection and tuning, and the `.umplan` plan cache.

use std::time::Instant;

use pemulih_gambar_cuda::sys::cudnn::{
    CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_TENSOR_NCHW, CUDNN_TENSOR_NHWC,
};
use pemulih_gambar_cuda::sys::cufft::{CUFFT_C2R, CUFFT_R2C};
use pemulih_gambar_cuda::{
    ConvGraphSpec, ConvShape, CudaError, CudaGraphExec, CudnnBackendPlan, CudnnConvGraph,
    CudnnConvRun, CufftPlan, DeviceBuffer, JsonPlanChoice, PlanShape, SiluFusion,
    device_used_bytes, device_vram_info, finalize_cudnn_plan_json, memset_d8_async,
    require_device_memory, run_cudnn_backend_plan, time_cudnn_backend_plan,
};
use sha2::{Digest as Sha2Digest, Sha256};

use super::forward::Buffer;
use super::memory::FigsrShape;
use super::network::Filter;
use super::{COMPACT_EXPANSION, FOURIER, FigsrSession, SAVED_PLAN_MARKER, SCALE};
use crate::error::{InferError, Result};

impl FigsrSession {
    fn prepare_fft(&mut self, padded: FigsrShape) -> Result<()> {
        let dims = [padded.h, padded.w];
        let batch = padded.n * FOURIER;
        let (r2c_plan, r2c_bytes) = CufftPlan::make_2d(dims, CUFFT_R2C, batch)?;
        let (c2r_plan, c2r_bytes) = CufftPlan::make_2d(dims, CUFFT_C2R, batch)?;
        self.fft_bytes = r2c_bytes.max(c2r_bytes);
        if self.fft_bytes > 0 {
            self.fft_workspace = DeviceBuffer::alloc(
                self.shared.primary.context,
                self.shared.primary.device,
                self.fft_bytes,
                "FiGSR cuFFT workspace",
            )?;
            r2c_plan.set_work_area(self.fft_workspace.as_ptr())?;
            c2r_plan.set_work_area(self.fft_workspace.as_ptr())?;
        }
        self.fft_plans = Some([r2c_plan, c2r_plan]);
        Ok(())
    }

    pub(super) const fn plan_key(shape: FigsrShape, filter: Filter) -> [i32; 7] {
        [
            shape.h,
            shape.w,
            filter.cin,
            filter.cout,
            filter.kh,
            filter.kw,
            filter.groups,
        ]
    }

    const fn cache_shape_key(shape: FigsrShape, filter: Filter) -> PlanShape {
        [
            shape.h,
            shape.w,
            filter.cin,
            filter.cout,
            filter.kh * 256 + filter.kw,
        ]
    }

    fn prepare_conv(
        &mut self,
        shape: FigsrShape,
        filter: Filter,
        limit: usize,
        allow_cache: bool,
    ) -> Result<()> {
        let index = Self::plan_key(shape, filter);
        if self.plans.contains_key(&index) {
            return Ok(());
        }
        if allow_cache
            && self.tune_convolutions
            && let Some(choice) = self
                .plan_cache
                .json_plans
                .get(&Self::cache_shape_key(shape, filter))
            && choice.math == SAVED_PLAN_MARKER
            && let Ok(saved_workspace) = usize::try_from(choice.workspace)
            && saved_workspace <= limit
            && let Some((plan, workspace)) =
                finalize_cudnn_plan_json(self.cudnn_raw(), &choice.json, limit)
            && workspace == saved_workspace
        {
            self.conv_bytes = self.conv_bytes.max(workspace);
            self.plans.insert(
                index,
                CudnnBackendPlan {
                    graph: None,
                    plan,
                    workspace,
                },
            );
            return Ok(());
        }

        let body = self.net.blocks[0];
        let is_body_expand = filter.cin == body.expand.cin
            && filter.cout == body.expand.cout
            && filter.kh == body.expand.kh
            && filter.kw == body.expand.kw
            && filter.groups == body.expand.groups;
        let is_body_project = filter.cin == body.project.cin
            && filter.cout == body.project.cout
            && filter.kh == body.project.kh
            && filter.kw == body.project.kw
            && filter.groups == body.project.groups;
        let layout = if self.fp32_nchw && (is_body_expand || is_body_project) {
            CUDNN_TENSOR_NCHW
        } else {
            CUDNN_TENSOR_NHWC
        };
        // The RGB head and tail keep FP32 compute in FP16 sessions: +0.6 dB raw PSNR for
        // about 0.2% more GPU time on an RTX 3050.
        let rgb_bookend = filter == self.net.head || filter == self.net.tail;
        let prefer_half =
            (self.fp16 && !rgb_bookend) || (self.fp16_expand_accumulation && is_body_expand);

        for half_compute in [true, false] {
            if half_compute && !prefer_half {
                continue;
            }
            let graph = CudnnConvGraph::new(
                self.cudnn_raw(),
                &ConvGraphSpec {
                    shape: ConvShape {
                        n: shape.n,
                        h: shape.h,
                        w: shape.w,
                        cin: filter.cin,
                        cout: filter.cout,
                        kh: filter.kh,
                        kw: filter.kw,
                    },
                    groups: filter.groups,
                    io_type: if self.fp32 {
                        CUDNN_DATA_FLOAT
                    } else {
                        CUDNN_DATA_HALF
                    },
                    fp16_compute: half_compute,
                    layout,
                    silu: SiluFusion::None,
                },
            )?;
            let mut candidates = graph.candidates(self.cudnn_raw(), limit, true, false)?;
            if candidates.is_empty() {
                continue;
            }
            let chosen = candidates.swap_remove(0);
            self.conv_bytes = self.conv_bytes.max(chosen.workspace);
            if prefer_half && !half_compute {
                self.fp32_fallbacks += 1;
            }
            self.plans.insert(
                index,
                CudnnBackendPlan {
                    graph: Some(graph),
                    plan: chosen.plan,
                    workspace: chosen.workspace,
                },
            );
            return Ok(());
        }

        Err(InferError::InvalidArgument(format!(
            "No cuDNN FiGSR plan for {} to {} channels, {}x{} kernel",
            filter.cin, filter.cout, filter.kh, filter.kw
        )))
    }

    fn tune_conv(
        &mut self,
        padded: FigsrShape,
        filter: Filter,
        input: Buffer,
        output: Buffer,
        cap: usize,
    ) -> Result<()> {
        let key = Self::plan_key(padded, filter);
        let in_ptr = self.buffer_ptrs[input as usize];
        let out_ptr = self.buffer_ptrs[output as usize];
        let weight_ptr = self.shared.weights.as_ptr() + filter.weight as u64;
        let zero_bytes = padded.pixels() * (filter.cin as usize) * self.element_bytes();
        memset_d8_async(in_ptr, 0, zero_bytes, self.stream.raw())?;

        if self.plans[&key].graph.is_none() {
            let plan_ref = &self.plans[&key];
            let ok = run_cudnn_backend_plan(
                &CudnnConvRun {
                    cudnn: self.cudnn_raw(),
                    stream: self.stream.raw(),
                    input: in_ptr,
                    weight: weight_ptr,
                    output: out_ptr,
                    bias: 0,
                },
                &plan_ref.plan,
                plan_ref.workspace,
                &mut self.conv_workspace,
            )?;
            self.conv_bytes = self.conv_bytes.max(self.conv_workspace.len());
            if ok {
                return Ok(());
            }
            self.plans.remove(&key);
            self.prepare_conv(padded, filter, cap, false)?;
            if self.conv_bytes > self.conv_workspace.len()
                && !self
                    .conv_workspace
                    .ensure_scratch(self.stream.raw(), self.conv_bytes)?
            {
                return Err(InferError::OutOfMemory(
                    "FiGSR cuDNN workspace: CUDA out of memory".into(),
                ));
            }
        }

        self.plan_cache.record_tuning();
        let cudnn_raw = self.cudnn_raw();
        let stream_raw = self.stream.raw();
        let mut candidates = self.plans[&key]
            .graph
            .as_ref()
            .expect("cached plans without a graph were rebuilt above")
            .candidates_matching(cudnn_raw, cap, 0, |_, _| true, true)?;

        if candidates.len() >= 2 {
            let timing = self
                .tuning_events
                .as_ref()
                .ok_or_else(|| InferError::InvalidArgument("Missing FiGSR timing events".into()))?;
            let control = {
                let active = &self.plans[&key];
                self.timed_candidates += 1;
                time_cudnn_backend_plan(
                    &CudnnConvRun {
                        cudnn: cudnn_raw,
                        stream: stream_raw,
                        input: in_ptr,
                        weight: weight_ptr,
                        output: out_ptr,
                        bias: 0,
                    },
                    timing,
                    &active.plan,
                    active.workspace,
                    &mut self.conv_workspace,
                    f32::INFINITY,
                )?
            };
            let mut fastest = control;
            let mut best_idx = None;
            for (i, cand) in candidates.iter().enumerate() {
                self.timed_candidates += 1;
                let elapsed_ms = time_cudnn_backend_plan(
                    &CudnnConvRun {
                        cudnn: cudnn_raw,
                        stream: stream_raw,
                        input: in_ptr,
                        weight: weight_ptr,
                        output: out_ptr,
                        bias: 0,
                    },
                    timing,
                    &cand.plan,
                    cand.workspace,
                    &mut self.conv_workspace,
                    fastest,
                )?;
                if elapsed_ms < fastest {
                    fastest = elapsed_ms;
                    best_idx = Some(i);
                }
            }
            self.conv_bytes = self.conv_bytes.max(self.conv_workspace.len());
            if let Some(idx) = best_idx
                && fastest < 0.97 * control
            {
                let winner = candidates.swap_remove(idx);
                let active = self
                    .plans
                    .get_mut(&key)
                    .expect("the plan being tuned stays in the map");
                active.plan = winner.plan;
                active.workspace = winner.workspace;
                self.changed_plans += 1;
            }
        }

        if let Some(json) = CudnnConvGraph::plan_json(&self.plans[&key].plan)
            && !json.is_empty()
        {
            let ws = self.plans[&key].workspace as u64;
            self.plan_cache.json_plans.insert(
                Self::cache_shape_key(padded, filter),
                JsonPlanChoice {
                    math: SAVED_PLAN_MARKER,
                    workspace: ws,
                    json,
                },
            );
        }
        Ok(())
    }

    fn load_plan_cache(&mut self, requested: FigsrShape) {
        if !self.cache_environment_error.is_empty() {
            self.plan_cache
                .unavailable(self.cache_environment_error.clone());
            return;
        }
        let Some(dir) = &self.cache_dir else {
            return;
        };
        let mut hasher = Sha256::new();
        hasher.update(self.cache_environment);
        for v in [requested.n, requested.h, requested.w] {
            hasher.update(v.to_le_bytes());
        }
        self.plan_key = hasher.finalize().into();
        self.plan_cache.open(dir, "figsr", &self.plan_key);
    }

    fn prepare_inner(&mut self, requested: FigsrShape) -> Result<()> {
        if self.shape == requested {
            return Ok(());
        }
        self.wait()?;
        self.release_shape();

        let padded = requested.padded();
        let freq = FigsrShape {
            n: padded.n,
            h: padded.h,
            w: padded.w / 2 + 1,
        };
        let image = padded.pixels() * self.element_bytes();
        let sizes = self.activation_sizes(padded);
        let total_act: usize = sizes.iter().sum();
        let stage_bytes = if self.graph {
            self.rgb_bytes(requested) * (1 + (SCALE as usize) * (SCALE as usize))
        } else {
            0
        };

        let t0 = Instant::now();
        self.device_used[0] = device_used_bytes()?;
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;
        require_device_memory(total_act + stage_bytes, "FiGSR shape buffers", dev)?;
        for (i, &sz) in sizes.iter().enumerate() {
            if sz == 0 {
                continue;
            }
            let buf = DeviceBuffer::alloc_unchecked(ctx, sz, "FiGSR activation")?;
            self.buffer_ptrs[i] = buf.as_ptr();
            self.activation_bytes += sz;
            self.buffers.push(buf);
        }
        if !self.fp32 {
            // Nothing holds `Normalized` between the expansion and the projection.
            let normalized = self.buffer_ptrs[Buffer::Normalized as usize];
            self.buffer_ptrs[Buffer::Complex as usize] = normalized;
            self.buffer_ptrs[Buffer::Spectral as usize] = normalized;
        }
        if self.fuse_expand_gate {
            self.buffer_ptrs[Buffer::Values as usize] =
                self.buffer_ptrs[Buffer::Expanded as usize] + (COMPACT_EXPANSION * image) as u64;
        }
        self.device_used[1] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        if self.tune_convolutions {
            self.load_plan_cache(requested);
        }
        self.prepare_fft(padded)?;
        self.bind_stream(self.stream.raw())?;

        let available = device_vram_info(dev)?.free_bytes;
        let cap = (available / 2).min(256usize << 20);
        for filter in [self.net.head, self.net.end, self.net.combine, self.net.tail] {
            self.prepare_conv(padded, filter, cap, true)?;
        }
        let body = self.net.blocks[0];
        for (is_row, is_exp, is_spatial, filter) in [
            (false, true, false, body.expand),
            (false, false, true, body.square),
            (true, false, true, body.row),
            (false, false, true, body.column),
            (false, false, false, body.project),
        ] {
            let skip = if is_exp {
                self.fuse_expand_gate
            } else if is_spatial {
                self.fuse_spatial_branch || (is_row && self.fuse_row_gate)
            } else {
                !self.fp32
            };
            if !skip {
                self.prepare_conv(padded, filter, cap, true)?;
            }
        }
        if self.fp32 {
            self.prepare_conv(freq, body.fpe, cap, true)?;
            self.prepare_conv(freq, body.fdc, cap, true)?;
        }

        if self.conv_bytes > 0 {
            self.conv_workspace =
                DeviceBuffer::alloc(ctx, dev, self.conv_bytes, "FiGSR cuDNN workspace")?;
        }
        if self.tune_convolutions {
            if !self.fuse_expand_gate {
                self.tune_conv(
                    padded,
                    body.expand,
                    Buffer::Normalized,
                    Buffer::Expanded,
                    cap,
                )?;
            }
            if self.fp32 {
                self.tune_conv(
                    padded,
                    body.project,
                    Buffer::Values,
                    Buffer::Normalized,
                    cap,
                )?;
            }
            if !self.fuse_spatial_branch {
                for (is_row, filter) in
                    [(false, body.square), (true, body.row), (false, body.column)]
                {
                    if !self.fuse_row_gate || !is_row {
                        self.tune_conv(padded, filter, Buffer::Spectral, Buffer::Fourier, cap)?;
                    }
                }
            }
            // Timing grew the workspace for every candidate; keep what the chosen plans need.
            let needed = self.plans.values().map(|p| p.workspace).max().unwrap_or(0);
            self.conv_bytes = needed;
            if self.conv_workspace.len() != needed {
                self.stream.synchronize()?;
                // Variant packs hold the workspace address.
                self.variants.clear();
                self.conv_workspace = DeviceBuffer::empty(ctx);
                if needed > 0 {
                    self.conv_workspace =
                        DeviceBuffer::alloc(ctx, dev, needed, "FiGSR cuDNN workspace")?;
                }
            }
            let key = self.plan_key;
            self.plan_cache.save(&key);
        }
        self.device_used[2] = device_used_bytes()?;
        self.setup_ms[1] = t1.elapsed().as_secs_f64() * 1000.0;

        self.shape = requested;
        if self.graph {
            let t2 = Instant::now();
            self.ensure_staging()?;
            memset_d8_async(
                self.stage_in.as_ptr(),
                0,
                self.rgb_bytes(requested),
                self.stream.raw(),
            )?;
            let st_in = self.stage_in.as_ptr();
            let st_out = self.stage_out.as_ptr();
            let stream_raw = self.stream.raw();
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

    pub(super) fn prepare_with_fallback(&mut self, requested: FigsrShape) -> Result<()> {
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
                if !self.fuse_row_gate && !self.fuse_expand_gate && !self.fuse_spatial_branch {
                    return Err(err);
                }
                self.fuse_row_gate = false;
                self.fuse_expand_gate = false;
                self.fuse_spatial_branch = false;
                self.warnings
                    .push(format!("Disabled FiGSR gate fusion: {err}"));
                self.prepare_inner(requested)
            }
        }
    }
}
