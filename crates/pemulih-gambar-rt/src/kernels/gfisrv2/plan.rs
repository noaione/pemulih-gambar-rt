//! Per-shape setup: cuFFT and cuDNN plans, the `.umplan` cache, and fused-conv fallback.

use super::memory::Gfisrv2Shape;
use super::weights::build_device_weights;
use super::{
    CHANNELS, CHANNELS_I32, FOURIER_I32, FftPair, Gfisrv2Session, HIDDEN, HIDDEN_I32, KernelFn,
    RGB_LANES, SAVED_PLAN_MARKER, SCALE, SharedWeightBuffer, conv_channels,
};
use crate::error::{InferError, Result};
use crate::kernels::ConvDims;
use pemulih_gambar_common::ModelPackage;
use pemulih_gambar_cuda::sys::cuda::CUdeviceptr;
use pemulih_gambar_cuda::sys::cudnn::{
    CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD,
    CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_FMA_MATH, CUDNN_TENSOR_NCHW,
};
use pemulih_gambar_cuda::sys::cufft::{CUFFT_C2R, CUFFT_R2C};
use pemulih_gambar_cuda::{
    ConvGraphSpec, ConvShape, CudaError, CudaGraphExec, CudnnBackendPlan, CudnnConvGraph,
    CudnnConvRun, CudnnLegacyConv, CufftPlan, DeviceBuffer, JsonPlanChoice, PlanShape, SiluFusion,
    device_used_bytes, memset_d8_async, restore_cudnn_plan_json, select_fastest_cudnn_plan,
};
use sha2::{Digest as Sha2Digest, Sha256};
use std::sync::Arc;
use std::time::Instant;

impl Gfisrv2Session {
    fn load_plan_cache(&mut self) {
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
        hasher.update(self.shape.n.to_le_bytes());
        hasher.update(self.shape.h.to_le_bytes());
        hasher.update(self.shape.w.to_le_bytes());
        self.plan_key = hasher.finalize().into();
        self.plan_cache.open(dir, "gfisrv2", &self.plan_key);
    }

    fn make_legacy_conv(&mut self, h: i32, w: i32, cin: i32, cout: i32, k: i32) -> Result<()> {
        let preferred = if k == 1 || cin == 3 {
            CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM
        } else {
            CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD
        };
        let conv = CudnnLegacyConv::new(
            self.cudnn_raw(),
            ConvShape {
                n: self.shape.n,
                h,
                w,
                cin,
                cout,
                kh: k,
                kw: k,
            },
            CUDNN_DATA_FLOAT,
            CUDNN_TENSOR_NCHW,
            CUDNN_FMA_MATH,
            preferred,
        )?;
        self.cudnn_workspace = self.cudnn_workspace.max(conv.workspace);
        self.legacy_plans.insert([h, w, cin, cout, k], conv);
        Ok(())
    }

    fn make_backend_plan(
        &mut self,
        dims: ConvDims,
        k: i32,
        io_type: i32,
        fp16_compute: bool,
        in_buf: CUdeviceptr,
        out_buf: CUdeviceptr,
    ) -> Result<()> {
        let ConvDims { h, w, .. } = dims;

        let (cin_arg, cout_arg) = conv_channels(dims)?;
        let key: PlanShape = [self.shape.n, h, w, cin_arg, cout_arg];
        let limit = self.workspace_limit;
        let cudnn = self.cudnn_raw();
        let stream = self.stream.raw();
        let weight_buf = self.weights;

        if let Some(choice) = self.plan_cache.json_plans.get(&key)
            && choice.math == SAVED_PLAN_MARKER
        {
            let before = self.cudnn_scratch.len();
            if let Some((plan, workspace)) = restore_cudnn_plan_json(
                &CudnnConvRun {
                    cudnn,
                    stream,
                    input: in_buf,
                    weight: weight_buf,
                    output: out_buf,
                    bias: 0,
                },
                &choice.json,
                choice.workspace,
                limit,
                &mut self.cudnn_scratch,
            )? {
                self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.cudnn_scratch.len());
                if self.cudnn_scratch.len() > before {
                    self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
                }
                self.cudnn_workspace = self.cudnn_workspace.max(workspace);
                self.backend_plans.insert(
                    key,
                    CudnnBackendPlan {
                        graph: None,
                        plan,
                        workspace,
                    },
                );
                return Ok(());
            }
        }

        let graph = CudnnConvGraph::new(
            cudnn,
            &ConvGraphSpec {
                shape: ConvShape {
                    n: self.shape.n,
                    h,
                    w,
                    cin: cin_arg,
                    cout: cout_arg,
                    kh: k,
                    kw: k,
                },
                groups: 1,
                io_type,
                fp16_compute,
                layout: pemulih_gambar_cuda::sys::cudnn::CUDNN_TENSOR_NHWC,
                silu: SiluFusion::None,
            },
        )?;
        let mut candidates = graph.candidates_matching(cudnn, limit, 0, |_, _| true, true)?;
        self.plan_cache.record_tuning();

        let before = self.cudnn_scratch.len();
        let selected = select_fastest_cudnn_plan(
            &CudnnConvRun {
                cudnn,
                stream,
                input: in_buf,
                weight: weight_buf,
                output: out_buf,
                bias: 0,
            },
            &self.timing,
            &mut candidates,
            &mut self.cudnn_scratch,
        )?;
        self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.cudnn_scratch.len());
        if self.cudnn_scratch.len() > before {
            self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
        }

        let Some((plan, workspace, _)) = selected else {
            return Err(InferError::InvalidArgument(format!(
                "No cuDNN convolution for GFISRv2 {cin_arg} to {cout_arg} channels within the workspace limit"
            )));
        };

        self.cudnn_workspace = self.cudnn_workspace.max(workspace);
        self.timed_plans += 1;
        if let Some(json) = CudnnConvGraph::plan_json(&plan)
            && !json.is_empty()
        {
            self.plan_cache.json_plans.insert(
                key,
                JsonPlanChoice {
                    math: SAVED_PLAN_MARKER,
                    workspace: workspace as u64,
                    json,
                },
            );
        }
        self.backend_plans.insert(
            key,
            CudnnBackendPlan {
                graph: Some(graph),
                plan,
                workspace,
            },
        );
        Ok(())
    }

    fn prepare_inner(&mut self, requested: Gfisrv2Shape) -> Result<()> {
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
        self.bins = requested.h * (requested.w / 2 + 1);
        self.fft_scale = (1.0f64 / ((requested.pixels() as f64).sqrt())) as f32;
        let layout = self.activation_layout(requested);
        let total_act = layout.total();

        self.initial =
            self.shared
                .activations
                .alloc(ctx, dev, 0, layout.initial, "GFISRv2 initial buffer")?;
        self.state =
            self.shared
                .activations
                .alloc(ctx, dev, 1, layout.state, "GFISRv2 state buffer")?;
        self.norm =
            self.shared
                .activations
                .alloc(ctx, dev, 2, layout.norm, "GFISRv2 norm buffer")?;
        self.projected = self.shared.activations.alloc(
            ctx,
            dev,
            3,
            layout.projected,
            "GFISRv2 projected buffer",
        )?;
        self.gated =
            self.shared
                .activations
                .alloc(ctx, dev, 4, layout.gated, "GFISRv2 gated buffer")?;
        self.spectrum = self.shared.activations.alloc(
            ctx,
            dev,
            5,
            layout.spectrum,
            "GFISRv2 spectrum buffer",
        )?;
        if !self.reduced() {
            self.freq_a_buf = self.shared.activations.alloc(
                ctx,
                dev,
                6,
                layout.freq_a,
                "GFISRv2 freq_a buffer",
            )?;
            self.freq_b_buf = self.shared.activations.alloc(
                ctx,
                dev,
                7,
                layout.freq_b,
                "GFISRv2 freq_b buffer",
            )?;
            self.freq_a_ptr = self.freq_a_buf.as_ptr();
            self.freq_b_ptr = self.freq_b_buf.as_ptr();
        } else {
            self.fft_buf =
                self.shared
                    .activations
                    .alloc(ctx, dev, 8, layout.fft_buf, "GFISRv2 fft buffer")?;
            self.freq_a_ptr = self.fft_buf.as_ptr();
            self.freq_b_ptr = self.fft_buf.as_ptr() + (layout.freq_stride as u64);
        }
        self.activation_bytes = total_act;
        self.device_used[1] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let h = requested.h;
        let w = requested.w;
        let w_freq = w / 2 + 1;
        let batch = requested.n * FOURIER_I32;
        let (r2c_plan, r2c_bytes) = CufftPlan::make_2d([h, w], CUFFT_R2C, batch)?;
        let (c2r_plan, c2r_bytes) = CufftPlan::make_2d([h, w], CUFFT_C2R, batch)?;
        let workspace_bytes = r2c_bytes.max(c2r_bytes);
        let workspace = if workspace_bytes > 0 {
            let ws = self.shared.activations.alloc(
                ctx,
                dev,
                9,
                workspace_bytes,
                "GFISRv2 cuFFT workspace",
            )?;
            r2c_plan.set_work_area(ws.as_ptr())?;
            c2r_plan.set_work_area(ws.as_ptr())?;
            ws
        } else {
            DeviceBuffer::empty(ctx).into()
        };
        self.fft = Some(FftPair {
            r2c_plan,
            c2r_plan,
            _workspace: workspace,
            workspace_bytes,
        });
        let stream_raw = self.stream.raw();
        self.bind_stream(stream_raw)?;

        if !self.reduced() {
            self.make_legacy_conv(h, w, 3, CHANNELS_I32, 3)?;
            self.make_legacy_conv(h, w, CHANNELS_I32, 2 * HIDDEN_I32, 3)?;
            self.make_legacy_conv(h, w, HIDDEN_I32, CHANNELS_I32, 3)?;
            self.make_legacy_conv(h, w, CHANNELS_I32, 2 * CHANNELS_I32, 3)?;
            self.make_legacy_conv(h, w, 2 * CHANNELS_I32, CHANNELS_I32, 3)?;
            self.make_legacy_conv(h, w, CHANNELS_I32, 3 * SCALE * SCALE, 3)?;
            self.make_legacy_conv(h, w_freq, 2 * FOURIER_I32, 2 * FOURIER_I32, 1)?;
            if self.cudnn_workspace > 0 {
                if !self
                    .cudnn_scratch
                    .ensure_scratch(stream_raw, self.cudnn_workspace)?
                {
                    return Err(InferError::Cuda(CudaError::OutOfMemory {
                        operation: "GFISRv2 cuDNN workspace",
                    }));
                }
                self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.cudnn_scratch.len());
                self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
            }
            self.device_used[2] = device_used_bytes()?;
        } else {
            let mut g_ptr = self.gated.as_ptr();
            self.launch(
                stream_raw,
                KernelFn::FillNoiseF16,
                requested.area_i32() * HIDDEN_I32,
                &mut [(&mut g_ptr as *mut u64).cast()],
            )?;
            self.load_plan_cache();
            let fp16_acc = self.half_io() && !self.fp32_accum && !self.fp32_project_accum;
            let gated_ptr = self.gated.as_ptr();
            let proj_ptr = self.projected.as_ptr();
            self.make_backend_plan(
                ConvDims {
                    h,
                    w,
                    cin: RGB_LANES,
                    cout: CHANNELS,
                },
                3,
                CUDNN_DATA_HALF,
                false,
                gated_ptr,
                proj_ptr,
            )?;
            if !self.fused_conv {
                self.make_backend_plan(
                    ConvDims {
                        h,
                        w,
                        cin: CHANNELS,
                        cout: 2 * HIDDEN,
                    },
                    3,
                    CUDNN_DATA_HALF,
                    fp16_acc,
                    gated_ptr,
                    proj_ptr,
                )?;
                self.make_backend_plan(
                    ConvDims {
                        h,
                        w,
                        cin: HIDDEN,
                        cout: CHANNELS,
                    },
                    3,
                    CUDNN_DATA_HALF,
                    fp16_acc,
                    gated_ptr,
                    proj_ptr,
                )?;
            }
            self.make_backend_plan(
                ConvDims {
                    h,
                    w,
                    cin: CHANNELS,
                    cout: 2 * CHANNELS,
                },
                3,
                CUDNN_DATA_HALF,
                false,
                gated_ptr,
                proj_ptr,
            )?;
            self.make_backend_plan(
                ConvDims {
                    h,
                    w,
                    cin: 2 * CHANNELS,
                    cout: CHANNELS,
                },
                3,
                CUDNN_DATA_HALF,
                false,
                gated_ptr,
                proj_ptr,
            )?;
            self.make_backend_plan(
                ConvDims {
                    h,
                    w,
                    cin: CHANNELS,
                    cout: 3 * (SCALE as usize) * (SCALE as usize),
                },
                3,
                CUDNN_DATA_HALF,
                false,
                gated_ptr,
                proj_ptr,
            )?;
            self.stream.synchronize()?;
            self.device_used[2] = device_used_bytes()?;
            self.cudnn_scratch = DeviceBuffer::empty(ctx);
            if self.cudnn_workspace > 0
                && !self
                    .cudnn_scratch
                    .ensure_scratch(stream_raw, self.cudnn_workspace)?
            {
                return Err(InferError::Cuda(CudaError::OutOfMemory {
                    operation: "GFISRv2 cuDNN workspace",
                }));
            }
            let plan_key = self.plan_key;
            self.plan_cache.save(&plan_key);
        }
        self.setup_ms[1] = t1.elapsed().as_secs_f64() * 1000.0;

        if self.graph {
            let t2 = Instant::now();
            self.ensure_staging()?;
            let st_in = self.stage_in.as_ptr();
            let st_out = self.stage_out.as_ptr();
            memset_d8_async(
                st_in,
                0,
                requested.rgb_len(Self::element_bytes(self.half_io()))?,
                stream_raw,
            )?;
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

    fn disable_fused_conv(&mut self, reason: &str) -> Result<()> {
        let Some(path) = &self.model_path else {
            return Err(InferError::InvalidArgument(
                "GFISRv2 model path is unavailable for unfused fallback".into(),
            ));
        };
        let pkg = ModelPackage::open(path)?;
        if pkg.digest != self.model_digest {
            return Err(InferError::InvalidArgument(
                "The pemulih-gambar model package changed while the GFISRv2 session was open"
                    .into(),
            ));
        }
        let packed = build_device_weights(
            &self.model,
            &self.dev_model,
            pkg.section(3),
            self.half_io(),
            false,
        );
        let raw_buf = DeviceBuffer::alloc(
            self.shared.primary.context,
            self.shared.primary.device,
            packed.len(),
            "GFISRv2 unfused device weights",
        )?;
        raw_buf.upload(&packed)?;
        self.weights = raw_buf.as_ptr();
        self.weight_bytes = packed.len();
        self.unfused_weights = Some(Arc::new(SharedWeightBuffer { _buf: raw_buf }));
        self.fused_conv = false;
        if self.cache_environment_error.is_empty() && self.cache_dir.is_some() {
            let mut hasher = Sha256::new();
            hasher.update(self.cache_environment);
            hasher.update(0u32.to_le_bytes());
            self.cache_environment = hasher.finalize().into();
        }
        self.warnings
            .push(format!("Disabled GFISRv2 fused_conv: {reason}"));
        Ok(())
    }

    pub(super) fn prepare_with_fallback(&mut self, requested: Gfisrv2Shape) -> Result<()> {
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
                if !self.fused_conv || !self.reduced() {
                    return Err(err);
                }
                if self.disable_fused_conv(&err.to_string()).is_err() {
                    return Err(err);
                }
                self.prepare_inner(requested)
            }
        }
    }
}
