//! Per-layer launches: GEMM, 3x3 convolution, and fused pixel norm.

use std::ffi::c_void;

use pemulih_gambar_cuda::sys::cublaslt::{CUBLAS_STATUS_SUCCESS, CUDA_R_16F, CUDA_R_32F};
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::sys::cudnn::{
    CUDNN_CONVOLUTION_FWD_ALGO_COUNT, CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_FMA_MATH,
    CUDNN_STATUS_SUCCESS, CUDNN_TENSOR_NHWC, CUDNN_TENSOR_OP_MATH,
};
use pemulih_gambar_cuda::{
    ConvChoice, ConvShape, CublasLtGemmPlan, CudnnLegacyConv, GemmChoice, GemmDesc, GemmIo,
    MatrixShape, PlanShape, launch_kernel,
};

use super::{BAD_TIMING, Gaterv2Session, KernelFn, THREADS};
use crate::error::{InferError, Result, narrow};
use crate::kernels::ConvDims;

impl Gaterv2Session {
    pub(super) fn launch3(
        &self,
        stream: CUstream,
        id: KernelFn,
        grid: (u32, u32, u32),
        block: u32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        launch_kernel(
            self.shared.functions[id as usize],
            stream,
            grid,
            (block, 1, 1),
            0,
            params,
        )?;
        Ok(())
    }

    pub(super) fn elementwise(
        &self,
        stream: CUstream,
        id: KernelFn,
        total: i32,
        prefix: &mut [*mut c_void],
    ) -> Result<()> {
        let mut tot = total;
        let mut params = Vec::with_capacity(prefix.len() + 1);
        params.extend_from_slice(prefix);
        params.push((&mut tot as *mut i32).cast());
        let grid_x = ((total + THREADS - 1) / THREADS) as u32;
        self.launch3(stream, id, (grid_x, 1, 1), THREADS as u32, &mut params)
    }

    pub(super) fn gemm(&mut self, stream: CUstream, proj: &Projection) -> Result<()> {
        let Projection {
            out,
            input,
            input_stride,
            cin,
            cout,
            rows,
            weight_idx,
            bias_idx,
            fp32_output,
            fp32_compute,
        } = *proj;

        let modes = i32::from(fp32_output) | i32::from(fp32_compute) << 1;
        let key: PlanShape = [cin, cout, rows, input_stride, modes];
        let bias_ptr = if fp32_output {
            self.param(bias_idx)?
        } else {
            self.filter(bias_idx)?
        };
        let weight_ptr = self.filter(weight_idx)?;
        let blas = self.blas_raw();
        let io = GemmIo {
            out,
            input,
            weight: weight_ptr,
            bias: Some(bias_ptr),
            accumulate: false,
        };

        if !self.gemms.contains_key(&key) {
            let half_compute = self.fp16 && !fp32_output && !fp32_compute;
            let bias_type = if fp32_output { CUDA_R_32F } else { CUDA_R_16F };
            let out_type = if fp32_output { CUDA_R_32F } else { CUDA_R_16F };
            let mut plan = CublasLtGemmPlan::new(&GemmDesc {
                half_compute,
                with_bias: true,
                bias_type: Some(bias_type),
                input_type: CUDA_R_16F,
                weight: MatrixShape {
                    rows: cin as u64,
                    cols: cout as u64,
                    ld: i64::from(cin),
                },
                input: MatrixShape {
                    rows: cin as u64,
                    cols: rows as u64,
                    ld: i64::from(input_stride),
                },
                output_type: out_type,
                output: MatrixShape {
                    rows: cout as u64,
                    cols: rows as u64,
                    ld: i64::from(cout),
                },
            })?;

            let mut restored = false;
            if let Some(&choice) = self.plan_cache.gemms.get(&key) {
                plan.set_bias_pointer(bias_ptr)?;
                if choice.workspace <= self.workspace_limit
                    && let Some(checked) = plan.check_algo(blas, &choice.algorithm)?
                    && checked.workspace_size as u64 == choice.workspace
                {
                    plan.algorithm = choice.algorithm;
                    plan.workspace = checked.workspace_size;
                    self.ensure_workspace(plan.workspace)?;
                    if plan.matmul_status(
                        blas,
                        &plan.algorithm,
                        self.scratch.as_ptr(),
                        plan.workspace,
                        io,
                        stream,
                    )? == CUBLAS_STATUS_SUCCESS
                    {
                        self.workspace_bytes = self.workspace_bytes.max(plan.workspace);
                        restored = true;
                    }
                }
                if !restored {
                    plan.set_bias_pointer(0)?;
                }
            }

            if !restored {
                self.plan_cache.record_tuning();
                let results = plan.heuristics(blas, self.workspace_limit, 8)?;
                if results.is_empty() {
                    return Err(InferError::InvalidArgument(
                        "No cuBLASLt plan for a GateRV2 projection".into(),
                    ));
                }
                let mut best = BAD_TIMING;
                let mut chosen: Option<(
                    pemulih_gambar_cuda::sys::cublaslt::CublasLtMatmulAlgo,
                    usize,
                )> = None;
                for cand in &results {
                    if cand.state != CUBLAS_STATUS_SUCCESS
                        || (cand.workspace_size as u64) > self.workspace_limit
                    {
                        continue;
                    }
                    if !self.tune_plans {
                        chosen = Some((cand.algo, cand.workspace_size));
                        break;
                    }
                    self.ensure_workspace(cand.workspace_size)?;
                    let scratch_ptr = self.scratch.as_ptr();
                    let ws = cand.workspace_size;
                    let algo = cand.algo;
                    let elapsed = self.measure_candidate(stream, || {
                        let st = plan.matmul_status(blas, &algo, scratch_ptr, ws, io, stream)?;
                        Ok(st == CUBLAS_STATUS_SUCCESS)
                    })?;
                    if elapsed < best {
                        best = elapsed;
                        chosen = Some((algo, ws));
                    }
                }
                let Some((algo, ws)) = chosen else {
                    return Err(InferError::InvalidArgument(
                        "No working cuBLASLt plan for a GateRV2 projection".into(),
                    ));
                };
                plan.algorithm = algo;
                plan.workspace = ws;
                self.ensure_workspace(ws)?;
                self.workspace_bytes = self.workspace_bytes.max(ws);
                self.plan_cache.gemms.insert(
                    key,
                    GemmChoice {
                        algorithm: algo,
                        workspace: ws as u64,
                    },
                );
                if self.tune_plans {
                    self.timed_plans += 1;
                }
            }
            self.gemms.insert(key, plan);
        }

        self.gemms[&key].execute(blas, io, self.scratch.as_ptr(), stream)?;
        Ok(())
    }

    pub(super) fn conv3x3(
        &mut self,
        stream: CUstream,
        out: CUdeviceptr,
        input: CUdeviceptr,
        dims: ConvDims,
        weight_idx: usize,
    ) -> Result<()> {
        let ConvDims { h, w, cin, cout } = dims;
        let cin: i32 = narrow(cin, "GateRV2 convolution input channels")?;
        let cout: i32 = narrow(cout, "GateRV2 convolution output channels")?;

        let key: PlanShape = [cin, cout, h, w, self.prepared.n];
        let weight_ptr = self.filter(weight_idx)?;
        let cudnn = self.cudnn_raw();

        if !self.convolutions.contains_key(&key) {
            let compute_type = if self.fp16 {
                CUDNN_DATA_HALF
            } else {
                CUDNN_DATA_FLOAT
            };
            let mut conv = CudnnLegacyConv::new_unselected(
                ConvShape {
                    n: self.prepared.n,
                    h,
                    w,
                    cin,
                    cout,
                    kh: 3,
                    kw: 3,
                },
                CUDNN_DATA_HALF,
                compute_type,
                CUDNN_TENSOR_NHWC,
            )?;

            let mut restored = false;
            // Cached values come from disk: anything outside i32 is just a stale entry.
            if let Some(&choice) = self.plan_cache.convolutions.get(&key)
                && (choice.algorithm as usize) < CUDNN_CONVOLUTION_FWD_ALGO_COUNT
                && let Ok(cached_algo) = i32::try_from(choice.algorithm)
                && let Ok(cached_math) = i32::try_from(choice.math)
                && cached_math <= CUDNN_FMA_MATH
                && choice.workspace <= self.workspace_limit
                && let Some(required) = conv.try_configure_algo(cudnn, cached_algo, cached_math)
                && (required as u64) == choice.workspace
            {
                self.ensure_workspace(required)?;
                if conv.forward_status(
                    cudnn,
                    input,
                    weight_ptr,
                    self.scratch.as_ptr(),
                    required,
                    out,
                )? == CUDNN_STATUS_SUCCESS
                {
                    self.workspace_bytes = self.workspace_bytes.max(required);
                    restored = true;
                }
            }

            if !restored {
                self.plan_cache.record_tuning();
                conv.set_math_type(CUDNN_TENSOR_OP_MATH)?;
                let results = conv.heuristic_algorithms(cudnn)?;
                let mut best = BAD_TIMING;
                let mut chosen: Option<(i32, i32, usize)> = None;
                for cand in &results {
                    if cand.status != CUDNN_STATUS_SUCCESS
                        || (cand.memory as u64) > self.workspace_limit
                    {
                        continue;
                    }
                    if !self.tune_plans {
                        chosen = Some((cand.algo, cand.math_type, cand.memory));
                        best = 0.0;
                        break;
                    }
                    conv.set_math_type(cand.math_type)?;
                    conv.algorithm = cand.algo;
                    conv.workspace = cand.memory;
                    self.ensure_workspace(cand.memory)?;
                    let scratch_ptr = self.scratch.as_ptr();
                    let elapsed = self.measure_candidate(stream, || {
                        let st = conv.forward_status(
                            cudnn,
                            input,
                            weight_ptr,
                            scratch_ptr,
                            cand.memory,
                            out,
                        )?;
                        Ok(st == CUDNN_STATUS_SUCCESS)
                    })?;
                    if elapsed < best {
                        best = elapsed;
                        chosen = Some((cand.algo, cand.math_type, cand.memory));
                    }
                }
                let Some((algo, math, ws)) = chosen else {
                    return Err(InferError::InvalidArgument(
                        "No cuDNN convolution algorithm for GateRV2".into(),
                    ));
                };
                if best >= BAD_TIMING {
                    return Err(InferError::InvalidArgument(
                        "No cuDNN convolution algorithm for GateRV2".into(),
                    ));
                }
                conv.set_math_type(math)?;
                conv.algorithm = algo;
                conv.workspace = ws;
                self.ensure_workspace(ws)?;
                self.workspace_bytes = self.workspace_bytes.max(ws);
                self.plan_cache.convolutions.insert(
                    key,
                    ConvChoice {
                        algorithm: narrow(algo, "cuDNN algorithm")?,
                        math: narrow(math, "cuDNN math type")?,
                        workspace: ws as u64,
                    },
                );
                if self.tune_plans {
                    self.timed_plans += 1;
                }
            }
            self.convolutions.insert(key, conv);
        }

        self.convolutions[&key].forward(
            cudnn,
            input,
            weight_ptr,
            self.scratch.as_ptr(),
            self.convolutions[&key].workspace,
            out,
        )?;
        Ok(())
    }

    pub(super) fn pixel_norm(&self, stream: CUstream, args: &PixelNorm) -> Result<()> {
        let PixelNorm {
            mode,
            mut out_x,
            mut out_norm,
            mut a,
            mut b,
            mut vec,
            scale_idx,
            offset_idx,
            channels,
            pixels,
            width,
        } = *args;

        let vectors = channels / 8;
        let mut lanes = 1i32;
        while vectors > 4 * lanes {
            lanes *= 2;
        }
        if channels % 8 != 0 || vectors % lanes != 0 || lanes > 32 {
            return Err(InferError::InvalidArgument(format!(
                "GateRV2 cannot normalize {channels} channels"
            )));
        }
        let mut total = self.prepared.n * pixels;
        let mut scale_ptr = if out_norm != 0 {
            self.param(scale_idx)?
        } else {
            0
        };
        let mut offset_ptr = if out_norm != 0 {
            self.param(offset_idx)?
        } else {
            0
        };
        let mut ch = channels;
        let mut l_arg = lanes;
        let mut px = pixels;
        let mut w_arg = width;
        let mut inv_sqrt = (1.0f64 / (f64::from(channels).sqrt())) as f32;
        let grid_x: u32 = narrow(
            (u64::from(total as u32) * u64::from(lanes as u32)).div_ceil(THREADS as u64),
            "GateRV2 normalization grid",
        )?;

        self.launch3(
            stream,
            mode,
            (grid_x, 1, 1),
            THREADS as u32,
            &mut [
                (&mut out_x as *mut u64).cast(),
                (&mut out_norm as *mut u64).cast(),
                (&mut a as *mut u64).cast(),
                (&mut b as *mut u64).cast(),
                (&mut vec as *mut u64).cast(),
                (&mut scale_ptr as *mut u64).cast(),
                (&mut offset_ptr as *mut u64).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut l_arg as *mut i32).cast(),
                (&mut px as *mut i32).cast(),
                (&mut w_arg as *mut i32).cast(),
                (&mut inv_sqrt as *mut f32).cast(),
                (&mut total as *mut i32).cast(),
            ],
        )
    }
}

/// One cuBLASLt projection: operands, extents, and parameter-table indices.
#[derive(Clone, Copy)]
pub(super) struct Projection {
    pub(super) out: CUdeviceptr,
    pub(super) input: CUdeviceptr,
    pub(super) input_stride: i32,
    pub(super) cin: i32,
    pub(super) cout: i32,
    pub(super) rows: i32,
    pub(super) weight_idx: usize,
    pub(super) bias_idx: usize,
    /// Writes FP32 output with an FP32 bias instead of FP16.
    pub(super) fp32_output: bool,
    /// Accumulates in FP32 even in FP16 sessions.
    pub(super) fp32_compute: bool,
}

/// Operands and extents of one fused per-pixel normalization launch.
#[derive(Clone, Copy)]
pub(super) struct PixelNorm {
    pub(super) mode: KernelFn,
    pub(super) out_x: CUdeviceptr,
    pub(super) out_norm: CUdeviceptr,
    pub(super) a: CUdeviceptr,
    pub(super) b: CUdeviceptr,
    pub(super) vec: CUdeviceptr,
    pub(super) scale_idx: usize,
    pub(super) offset_idx: usize,
    pub(super) channels: i32,
    pub(super) pixels: i32,
    pub(super) width: i32,
}
