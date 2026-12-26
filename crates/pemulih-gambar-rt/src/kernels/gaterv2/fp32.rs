//! GateRV2 strict FP32 forward pass (no TF32, no half activations or weights).
//! Uses cuBLASLt `CUBLAS_COMPUTE_32F` for 1x1 projections and `CudnnConvGraph`
//! with `strict_float` numerical-note filtering for 3x3 convolutions.

use std::collections::hash_map::Entry;

use pemulih_gambar_cuda::sys::cublaslt::{CUBLAS_STATUS_SUCCESS, CUDA_R_32F};
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::sys::cudnn::{CUDNN_DATA_FLOAT, CUDNN_TENSOR_NHWC};
use pemulih_gambar_cuda::{
    ConvGraphSpec, ConvShape, CublasLtGemmPlan, CudnnBackendPlan, CudnnConvGraph, CudnnConvRun,
    GemmChoice, GemmDesc, GemmIo, JsonPlanChoice, MatrixShape, PlanShape, SiluFusion,
    bind_conv_variant, cudnn_backend_execute, restore_cudnn_plan_json, select_fastest_cudnn_plan,
};

use super::layers::{PixelNorm, Projection};
use super::network::{Latent, Level, Meta};
use super::{BAD_TIMING, Gaterv2Session, KernelFn, THREADS};
use crate::error::{InferError, Result, narrow};
use crate::kernels::ConvDims;

const FP32_CONV_CANDIDATES: usize = 4;
const SAVED_PLAN_MARKER: u32 = 0x4732; // "G2"

#[derive(Clone, Copy, Default)]
struct NextNorm {
    scale: usize,
    offset: usize,
    present: bool,
}

#[derive(Clone, Copy)]
struct BlockIo {
    x: CUdeviceptr,
    expanded: CUdeviceptr,
    h: i32,
    w: i32,
}

impl Gaterv2Session {
    fn first_norm_fp32(level: &Level) -> NextNorm {
        match level.blocks.first() {
            Some(m) => NextNorm {
                scale: m.norm_scale,
                offset: m.norm_offset,
                present: true,
            },
            None => NextNorm::default(),
        }
    }

    fn gemm_fp32(&mut self, stream: CUstream, proj: &Projection) -> Result<()> {
        let Projection {
            out,
            input,
            input_stride,
            cin,
            cout,
            rows,
            weight_idx,
            bias_idx,
            ..
        } = *proj;

        // Distinct key namespace from FP16/mixed (mode bit 2 marks strict FP32).
        let key: PlanShape = [cin, cout, rows, input_stride, 4];
        let bias_ptr = self.param(bias_idx)?;
        let weight_ptr = self.param(weight_idx)?;
        let blas = self.blas_raw();
        let io = GemmIo {
            out,
            input,
            weight: weight_ptr,
            bias: Some(bias_ptr),
            accumulate: false,
        };

        if !self.gemms.contains_key(&key) {
            let mut plan = CublasLtGemmPlan::new(&GemmDesc {
                half_compute: false,
                with_bias: true,
                bias_type: Some(CUDA_R_32F),
                input_type: CUDA_R_32F,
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
                output_type: CUDA_R_32F,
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
                        "No strict FP32 cuBLASLt plan for a GateRV2 projection".into(),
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
                        "No working strict FP32 cuBLASLt plan for a GateRV2 projection".into(),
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

    fn conv3x3_fp32(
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
        let weight_ptr = self.param(weight_idx)?;
        let cudnn = self.cudnn_raw();
        let limit = narrow::<u64, usize>(self.workspace_limit, "GateRV2 workspace limit")?;

        if !self.fp32_convs.contains_key(&key) {
            let mut restored = false;
            if let Some(choice) = self.plan_cache.json_plans.get(&key)
                && choice.math == SAVED_PLAN_MARKER
            {
                let run = CudnnConvRun {
                    cudnn,
                    stream,
                    input,
                    weight: weight_ptr,
                    output: out,
                    bias: 0,
                };
                if let Some((plan, workspace)) = restore_cudnn_plan_json(
                    &run,
                    &choice.json,
                    choice.workspace,
                    limit,
                    &mut self.scratch,
                )? {
                    self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.scratch.len());
                    self.workspace_bytes = self.workspace_bytes.max(workspace);
                    self.fp32_convs.insert(
                        key,
                        CudnnBackendPlan {
                            graph: None,
                            plan,
                            workspace,
                        },
                    );
                    restored = true;
                }
            }

            if !restored {
                self.plan_cache.record_tuning();
                let graph = CudnnConvGraph::new(
                    cudnn,
                    &ConvGraphSpec {
                        shape: ConvShape {
                            n: self.prepared.n,
                            h,
                            w,
                            cin,
                            cout,
                            kh: 3,
                            kw: 3,
                        },
                        groups: 1,
                        io_type: CUDNN_DATA_FLOAT,
                        fp16_compute: false,
                        layout: CUDNN_TENSOR_NHWC,
                        silu: SiluFusion::None,
                    },
                )?;
                let max_results = if self.tune_plans {
                    FP32_CONV_CANDIDATES
                } else {
                    1
                };
                let mut candidates =
                    graph.candidates_matching(cudnn, limit, max_results, |_, _| true, false)?;
                let run = CudnnConvRun {
                    cudnn,
                    stream,
                    input,
                    weight: weight_ptr,
                    output: out,
                    bias: 0,
                };
                let selected = select_fastest_cudnn_plan(
                    &run,
                    &self.timing,
                    &mut candidates,
                    &mut self.scratch,
                )?;
                self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.scratch.len());
                let Some((plan, workspace, _)) = selected else {
                    return Err(InferError::InvalidArgument(format!(
                        "No strict FP32 cuDNN plan for GateRV2 {cin}->{cout} at {h}x{w}"
                    )));
                };
                self.workspace_bytes = self.workspace_bytes.max(workspace);
                if self.tune_plans {
                    self.timed_plans += 1;
                }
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
                self.fp32_convs.insert(
                    key,
                    CudnnBackendPlan {
                        graph: Some(graph),
                        plan,
                        workspace,
                    },
                );
            }
        }

        let scratch_ptr = self.scratch.as_ptr();
        let binding = [out, input, weight_ptr, scratch_ptr];
        let variant = match self.fp32_variants.entry(binding) {
            Entry::Occupied(slot) => slot.into_mut(),
            Entry::Vacant(slot) => {
                slot.insert(bind_conv_variant(input, weight_ptr, out, scratch_ptr, 0)?)
            }
        };
        cudnn_backend_execute(cudnn, &self.fp32_convs[&key].plan, variant)?;
        Ok(())
    }

    fn meta_fp32(&mut self, stream: CUstream, m: Meta, io: BlockIo, next: NextNorm) -> Result<()> {
        let BlockIo { x, expanded, h, w } = io;
        let n = self.prepared.n;
        let dim = m.dim;
        let pixels = h * w;
        let rows = n * pixels;
        let hidden = 3 * dim / 2;

        self.gemm_fp32(
            stream,
            &Projection {
                out: expanded,
                input: self.norm,
                input_stride: dim,
                cin: dim,
                cout: 2 * dim,
                rows,
                weight_idx: m.expand_w,
                bias_idx: m.expand_b,
                fp32_output: true,
                fp32_compute: true,
            },
        )?;

        let grid = Self::gate_grid(dim, h, w, n);
        let mut tiles: i32 = narrow(grid.0 * grid.1, "GateRV2 gate tile count")?;
        {
            let mut g_ptr = self.gated;
            let mut lp_ptr = self.local_part.as_ptr();
            let mut ex_ptr = expanded;
            let mut lw = self.param(m.local_w)?;
            let mut lb = self.param(m.local_b)?;
            let mut dim_arg = dim;
            let mut h_arg = h;
            let mut w_arg = w;
            self.launch3(
                stream,
                if dim == 32 {
                    KernelFn::LocalGate32Fp32
                } else {
                    KernelFn::LocalGateFp32
                },
                grid,
                THREADS as u32,
                &mut [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut lp_ptr as *mut u64).cast(),
                    (&mut ex_ptr as *mut u64).cast(),
                    (&mut lw as *mut u64).cast(),
                    (&mut lb as *mut u64).cast(),
                    (&mut dim_arg as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                ],
            )?;
        }
        {
            let mut mul_ptr = self.multiplier.as_ptr();
            let mut lp_ptr = self.local_part.as_ptr();
            let mut sw = self.param(m.sca_w)?;
            let mut sb = self.param(m.sca_b)?;
            let mut g0 = self.param(m.gamma0)?;
            let mut dim_arg = dim;
            let mut px_arg = pixels;
            self.launch3(
                stream,
                KernelFn::PoolProject,
                (n as u32, ((dim + 7) / 8) as u32, 1),
                THREADS as u32,
                &mut [
                    (&mut mul_ptr as *mut u64).cast(),
                    (&mut lp_ptr as *mut u64).cast(),
                    (&mut sw as *mut u64).cast(),
                    (&mut sb as *mut u64).cast(),
                    (&mut g0 as *mut u64).cast(),
                    (&mut dim_arg as *mut i32).cast(),
                    (&mut tiles as *mut i32).cast(),
                    (&mut px_arg as *mut i32).cast(),
                ],
            )?;
        }
        self.pixel_norm(
            stream,
            &PixelNorm {
                mode: KernelFn::NormScaledFp32,
                out_x: x,
                out_norm: self.norm,
                a: self.gated,
                b: x,
                vec: self.multiplier.as_ptr(),
                scale_idx: m.glob_scale,
                offset_idx: m.glob_offset,
                channels: dim,
                pixels,
                width: w,
            },
        )?;

        self.gemm_fp32(
            stream,
            &Projection {
                out: expanded,
                input: self.norm,
                input_stride: dim,
                cin: dim,
                cout: 2 * hidden,
                rows,
                weight_idx: m.fc1_w,
                bias_idx: m.fc1_b,
                fp32_output: true,
                fp32_compute: true,
            },
        )?;

        {
            let mut g_ptr = self.gated;
            let mut ex_ptr = expanded;
            let mut sq_w = self.param(m.square_w)?;
            let mut sq_b = self.param(m.square_b)?;
            let mut rw_w = self.param(m.row_w)?;
            let mut rw_b = self.param(m.row_b)?;
            let mut cl_w = self.param(m.column_w)?;
            let mut cl_b = self.param(m.column_b)?;
            let mut dim_arg = dim;
            let mut h_arg = h;
            let mut w_arg = w;
            if dim % 64 == 0 {
                let branch_vecs = u64::from(rows as u32) * u64::from((dim / 32) as u32);
                let mut direct: u32 = narrow(
                    (9 * branch_vecs).div_ceil(THREADS as u64),
                    "GateRV2 FP32 inception grid",
                )?;
                let mut branch: u32 = narrow(
                    branch_vecs.div_ceil(THREADS as u64),
                    "GateRV2 FP32 inception grid",
                )?;
                let mut rows_arg = rows;
                self.launch3(
                    stream,
                    KernelFn::InceptionGateAlignedFp32,
                    (direct + 3 * branch, 1, 1),
                    THREADS as u32,
                    &mut [
                        (&mut g_ptr as *mut u64).cast(),
                        (&mut ex_ptr as *mut u64).cast(),
                        (&mut sq_w as *mut u64).cast(),
                        (&mut sq_b as *mut u64).cast(),
                        (&mut rw_w as *mut u64).cast(),
                        (&mut rw_b as *mut u64).cast(),
                        (&mut cl_w as *mut u64).cast(),
                        (&mut cl_b as *mut u64).cast(),
                        (&mut dim_arg as *mut i32).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut w_arg as *mut i32).cast(),
                        (&mut rows_arg as *mut i32).cast(),
                        (&mut direct as *mut u32).cast(),
                        (&mut branch as *mut u32).cast(),
                    ],
                )?;
            } else {
                self.elementwise(
                    stream,
                    KernelFn::InceptionGateFp32,
                    rows * hidden,
                    &mut [
                        (&mut g_ptr as *mut u64).cast(),
                        (&mut ex_ptr as *mut u64).cast(),
                        (&mut sq_w as *mut u64).cast(),
                        (&mut sq_b as *mut u64).cast(),
                        (&mut rw_w as *mut u64).cast(),
                        (&mut rw_b as *mut u64).cast(),
                        (&mut cl_w as *mut u64).cast(),
                        (&mut cl_b as *mut u64).cast(),
                        (&mut dim_arg as *mut i32).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut w_arg as *mut i32).cast(),
                    ],
                )?;
            }
        }

        self.gemm_fp32(
            stream,
            &Projection {
                out: expanded,
                input: self.gated,
                input_stride: hidden,
                cin: hidden,
                cout: dim,
                rows,
                weight_idx: m.fc2_w,
                bias_idx: m.fc2_b,
                fp32_output: true,
                fp32_compute: true,
            },
        )?;
        let gamma1 = self.param(m.gamma1)?;
        self.pixel_norm(
            stream,
            &PixelNorm {
                mode: KernelFn::NormMishFp32,
                out_x: x,
                out_norm: if next.present { self.norm } else { 0 },
                a: expanded,
                b: x,
                vec: gamma1,
                scale_idx: next.scale,
                offset_idx: next.offset,
                channels: dim,
                pixels,
                width: w,
            },
        )
    }

    fn latent_fp32(&mut self, stream: CUstream, block: Latent, next: NextNorm) -> Result<()> {
        let expanded = self.projected[self.arch.levels];
        let n = self.prepared.n;
        let dim = self.arch.latent_dim();
        let keys = self.arch.keys();
        let t = self.tokens();
        let rows = n * t;
        let hidden = 3 * dim / 2;
        let stride = 2 * keys + dim;

        self.gemm_fp32(
            stream,
            &Projection {
                out: expanded,
                input: self.norm,
                input_stride: dim,
                cin: dim,
                cout: 3 * dim,
                rows,
                weight_idx: block.fc1_w,
                bias_idx: block.fc1_b,
                fp32_output: true,
                fp32_compute: true,
            },
        )?;
        self.gemm_fp32(
            stream,
            &Projection {
                out: self.qkv,
                input: expanded + (2 * dim as u64) * 4,
                input_stride: 3 * dim,
                cin: dim,
                cout: stride,
                rows,
                weight_idx: block.qkv_w,
                bias_idx: block.qkv_b,
                fp32_output: true,
                fp32_compute: true,
            },
        )?;

        let parts = self.chunks();
        let slices = ((dim + 63) / 64) as u32;
        if parts == 1 {
            let mut qkv = self.qkv;
            let mut ks = self.key_sum;
            let mut vs = self.value_sum;
            let mut mat = self.matrix;
            let mut k_arg = keys;
            let mut v_arg = dim;
            let mut t_arg = t;
            let mut eps = self.arch.eps;
            let mut final_sums = 1i32;
            self.launch3(
                stream,
                KernelFn::AttentionPrepare,
                (1, n as u32, slices),
                THREADS as u32,
                &mut [
                    (&mut qkv as *mut u64).cast(),
                    (&mut ks as *mut u64).cast(),
                    (&mut vs as *mut u64).cast(),
                    (&mut mat as *mut u64).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut v_arg as *mut i32).cast(),
                    (&mut t_arg as *mut i32).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut final_sums as *mut i32).cast(),
                ],
            )?;
        } else {
            {
                let mut qkv = self.qkv;
                let mut kp = self.key_part;
                let mut vp = self.value_part;
                let mut mp = self.matrix_part;
                let mut k_arg = keys;
                let mut v_arg = dim;
                let mut t_arg = t;
                let mut eps = self.arch.eps;
                let mut final_sums = 0i32;
                self.launch3(
                    stream,
                    KernelFn::AttentionPrepare,
                    (parts as u32, n as u32, slices),
                    THREADS as u32,
                    &mut [
                        (&mut qkv as *mut u64).cast(),
                        (&mut kp as *mut u64).cast(),
                        (&mut vp as *mut u64).cast(),
                        (&mut mp as *mut u64).cast(),
                        (&mut k_arg as *mut i32).cast(),
                        (&mut v_arg as *mut i32).cast(),
                        (&mut t_arg as *mut i32).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut final_sums as *mut i32).cast(),
                    ],
                )?;
            }
            let mut ks = self.key_sum;
            let mut vs = self.value_sum;
            let mut mat = self.matrix;
            let mut kp = self.key_part;
            let mut vp = self.value_part;
            let mut mp = self.matrix_part;
            let mut k_arg = keys;
            let mut v_arg = dim;
            let mut c_arg = parts;
            let mut eps = self.arch.eps;
            self.launch3(
                stream,
                KernelFn::AttentionReduce,
                (n as u32, 1, 1),
                THREADS as u32,
                &mut [
                    (&mut ks as *mut u64).cast(),
                    (&mut vs as *mut u64).cast(),
                    (&mut mat as *mut u64).cast(),
                    (&mut kp as *mut u64).cast(),
                    (&mut vp as *mut u64).cast(),
                    (&mut mp as *mut u64).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut v_arg as *mut i32).cast(),
                    (&mut c_arg as *mut i32).cast(),
                    (&mut eps as *mut f32).cast(),
                ],
            )?;
        }

        {
            let mut g = self.gated;
            let mut ex = expanded;
            let mut qkv = self.qkv;
            let mut ks = self.key_sum;
            let mut vs = self.value_sum;
            let mut mat = self.matrix;
            let mut k_arg = keys;
            let mut v_arg = dim;
            let mut t_arg = t;
            let mut proj_stride = 3 * dim;
            self.elementwise(
                stream,
                KernelFn::AttentionGateFp32,
                rows * (hidden / 8),
                &mut [
                    (&mut g as *mut u64).cast(),
                    (&mut ex as *mut u64).cast(),
                    (&mut qkv as *mut u64).cast(),
                    (&mut ks as *mut u64).cast(),
                    (&mut vs as *mut u64).cast(),
                    (&mut mat as *mut u64).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut v_arg as *mut i32).cast(),
                    (&mut t_arg as *mut i32).cast(),
                    (&mut proj_stride as *mut i32).cast(),
                ],
            )?;
        }

        self.gemm_fp32(
            stream,
            &Projection {
                out: expanded,
                input: self.gated,
                input_stride: hidden,
                cin: hidden,
                cout: dim,
                rows,
                weight_idx: block.fc2_w,
                bias_idx: block.fc2_b,
                fp32_output: true,
                fp32_compute: true,
            },
        )?;
        self.pixel_norm(
            stream,
            &PixelNorm {
                mode: KernelFn::NormMishFp32,
                out_x: self.latent_x,
                out_norm: if next.present { self.norm } else { 0 },
                a: expanded,
                b: 0,
                vec: 0,
                scale_idx: next.scale,
                offset_idx: next.offset,
                channels: dim,
                pixels: t,
                width: 1,
            },
        )
    }

    fn run_blocks_fp32(
        &mut self,
        stream: CUstream,
        blocks: &[Meta],
        io: BlockIo,
        after: NextNorm,
    ) -> Result<()> {
        let BlockIo { x, expanded, h, w } = io;
        for i in 0..blocks.len() {
            let next = if i + 1 < blocks.len() {
                NextNorm {
                    scale: blocks[i + 1].norm_scale,
                    offset: blocks[i + 1].norm_offset,
                    present: true,
                }
            } else {
                after
            };
            self.meta_fp32(stream, blocks[i], BlockIo { x, expanded, h, w }, next)?;
        }
        Ok(())
    }

    pub(super) fn forward_fp32(&mut self, stream: CUstream) -> Result<()> {
        let n = self.prepared.n;
        let height = self.prepared.h;
        let width = self.prepared.w;
        let mut h0 = self.request.h;
        let mut w0 = self.request.w;
        let mut ph = height;
        let mut pw = width;
        let mut base = self.arch.base;
        let level0 = Self::first_norm_fp32(&self.network.encoder[0]);

        {
            let mut s0 = self.skips[0];
            let mut n_ptr = if level0.present { self.norm } else { 0 };
            let mut in_ptr = self.input_rgb;
            let mut iw = self.param(self.network.in_w)?;
            let mut ib = self.param(self.network.in_b)?;
            let mut l0s = if level0.present {
                self.param(level0.scale)?
            } else {
                0
            };
            let mut l0o = if level0.present {
                self.param(level0.offset)?
            } else {
                0
            };
            let mut inv_sqrt = (1.0f64 / f64::from(base).sqrt()) as f32;
            self.elementwise(
                stream,
                KernelFn::InputF32ToF32,
                n * height * width,
                &mut [
                    (&mut s0 as *mut u64).cast(),
                    (&mut n_ptr as *mut u64).cast(),
                    (&mut in_ptr as *mut u64).cast(),
                    (&mut iw as *mut u64).cast(),
                    (&mut ib as *mut u64).cast(),
                    (&mut l0s as *mut u64).cast(),
                    (&mut l0o as *mut u64).cast(),
                    (&mut base as *mut i32).cast(),
                    (&mut h0 as *mut i32).cast(),
                    (&mut w0 as *mut i32).cast(),
                    (&mut ph as *mut i32).cast(),
                    (&mut pw as *mut i32).cast(),
                    (&mut inv_sqrt as *mut f32).cast(),
                ],
            )?;
        }

        let levels = self.arch.levels;
        for level in 0..levels {
            let item = self.network.encoder[level].clone();
            let h = height >> level;
            let w = width >> level;
            let dim = item.dim;
            self.run_blocks_fp32(
                stream,
                &item.blocks,
                BlockIo {
                    x: self.skips[level],
                    expanded: self.projected[level],
                    h,
                    w,
                },
                NextNorm::default(),
            )?;
            self.conv3x3_fp32(
                stream,
                self.downsampled[level],
                self.skips[level],
                ConvDims {
                    h,
                    w,
                    cin: dim as usize,
                    cout: (dim / 2) as usize,
                },
                item.scale_w,
            )?;
            let deepest = level + 1 == levels;
            let next = if deepest {
                NextNorm {
                    scale: self.network.latent[0].scale,
                    offset: self.network.latent[0].offset,
                    present: true,
                }
            } else {
                Self::first_norm_fp32(&self.network.encoder[level + 1])
            };
            self.pixel_norm(
                stream,
                &PixelNorm {
                    mode: KernelFn::NormUnshuffleFp32,
                    out_x: if deepest {
                        self.latent_x
                    } else {
                        self.skips[level + 1]
                    },
                    out_norm: if next.present { self.norm } else { 0 },
                    a: self.downsampled[level],
                    b: 0,
                    vec: 0,
                    scale_idx: next.scale,
                    offset_idx: next.offset,
                    channels: 2 * dim,
                    pixels: (h / 2) * (w / 2),
                    width: w / 2,
                },
            )?;
        }

        let num_latent = self.network.latent.len();
        for i in 0..num_latent {
            let block = self.network.latent[i];
            let next = if i + 1 < num_latent {
                NextNorm {
                    scale: self.network.latent[i + 1].scale,
                    offset: self.network.latent[i + 1].offset,
                    present: true,
                }
            } else {
                NextNorm::default()
            };
            self.latent_fp32(stream, block, next)?;
        }

        let low_h = height >> levels;
        let low_w = width >> levels;
        for i in 0..levels {
            let level = levels - 1 - i;
            let item = self.network.decoder[i].clone();
            let half = item.dim;
            let dim = 2 * half;
            let h = low_h << i;
            let w = low_w << i;
            let source = if i > 0 {
                self.skips[level + 1]
            } else {
                self.latent_x
            };
            let skip = self.skips[level];
            let up = self.upsampled[level];
            let concat = self.projected[level];
            self.conv3x3_fp32(
                stream,
                up,
                source,
                ConvDims {
                    h,
                    w,
                    cin: dim as usize,
                    cout: (2 * dim) as usize,
                },
                item.scale_w,
            )?;
            let pixels = 4 * h * w;
            {
                let mut c_ptr = concat;
                let mut u_ptr = up;
                let mut s_ptr = skip;
                let mut half_arg = half;
                let mut h2 = 2 * h;
                let mut w2 = 2 * w;
                self.elementwise(
                    stream,
                    KernelFn::ShuffleConcatFp32,
                    n * pixels * (dim / 4),
                    &mut [
                        (&mut c_ptr as *mut u64).cast(),
                        (&mut u_ptr as *mut u64).cast(),
                        (&mut s_ptr as *mut u64).cast(),
                        (&mut half_arg as *mut i32).cast(),
                        (&mut h2 as *mut i32).cast(),
                        (&mut w2 as *mut i32).cast(),
                    ],
                )?;
            }
            self.gemm_fp32(
                stream,
                &Projection {
                    out: skip,
                    input: concat,
                    input_stride: dim,
                    cin: dim,
                    cout: half,
                    rows: n * pixels,
                    weight_idx: item.shor_w,
                    bias_idx: item.shor_b,
                    fp32_output: true,
                    fp32_compute: true,
                },
            )?;
            let first = Self::first_norm_fp32(&item);
            if first.present {
                self.pixel_norm(
                    stream,
                    &PixelNorm {
                        mode: KernelFn::NormCopyFp32,
                        out_x: 0,
                        out_norm: self.norm,
                        a: skip,
                        b: 0,
                        vec: 0,
                        scale_idx: first.scale,
                        offset_idx: first.offset,
                        channels: half,
                        pixels,
                        width: 2 * w,
                    },
                )?;
            }
            self.run_blocks_fp32(
                stream,
                &item.blocks,
                BlockIo {
                    x: skip,
                    expanded: concat,
                    h: 2 * h,
                    w: 2 * w,
                },
                NextNorm::default(),
            )?;
        }

        let mut out_ptr = self.output_rgb;
        let mut s0 = self.skips[0];
        let mut ow = self.param(self.network.out_w)?;
        let mut ob = self.param(self.network.out_b)?;
        let mut in_ptr = self.input_rgb;
        self.elementwise(
            stream,
            KernelFn::OutputF32ToF32,
            n * h0 * w0,
            &mut [
                (&mut out_ptr as *mut u64).cast(),
                (&mut s0 as *mut u64).cast(),
                (&mut ow as *mut u64).cast(),
                (&mut ob as *mut u64).cast(),
                (&mut in_ptr as *mut u64).cast(),
                (&mut base as *mut i32).cast(),
                (&mut h0 as *mut i32).cast(),
                (&mut w0 as *mut i32).cast(),
                (&mut ph as *mut i32).cast(),
                (&mut pw as *mut i32).cast(),
            ],
        )
    }
}
