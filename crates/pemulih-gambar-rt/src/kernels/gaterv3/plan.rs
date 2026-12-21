//! GateRV3 plan building: cache key, cuBLASLt/cuDNN tuning, per-op kernel preparation and SiLU fusion setup.

use std::ffi::c_void;

use pemulih_gambar_common::plan_cache::PLAN_FORMAT_VERSION;
use pemulih_gambar_common::{Digest, ModelFamily};
use pemulih_gambar_cuda::sys::cublaslt::{CUBLAS_STATUS_SUCCESS, CUDA_R_16F, CUDA_R_32F};
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_cuda::sys::cudnn::{
    CUDNN_CONVOLUTION_FWD_ALGO_COUNT, CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_FMA_MATH,
    CUDNN_STATUS_SUCCESS, CUDNN_TENSOR_NHWC, CUDNN_TENSOR_OP_MATH,
};
use pemulih_gambar_cuda::{
    ConvChoice, ConvGraphSpec, ConvShape, CublasLtGemmPlan, CudaError, CudaGraphExec,
    CudnnBackendPlan, CudnnConvGraph, CudnnLegacyConv, DeviceBuffer, GemmChoice, GemmDesc, GemmIo,
    MatrixShape, PlanShape, SiluFusion, bind_conv_variant, cublaslt_version, cudnn_backend_execute,
    device_used_bytes, func_num_regs, hash_driver_version, memset_d8_async,
};
use sha2::{Digest as Sha2Digest, Sha256};

use super::network::{GateShape, Op, OpKind, TensorGeom};
use super::runner::ActiveRunner;
use super::{
    BAD_TIMING, GATE_POOL_CHUNK, PLAN_SCHEMA, STAT_FP16_QKV_PROJECTIONS,
    STAT_FUSED_GATE_POOL_SITES, STAT_FUSED_GATE_REGISTERS, STAT_REPLAY_TUNED_SHAPES,
    STAT_SPLIT_GATE_REGISTERS, SharedResources,
};
use crate::error::{InferError, Result, narrow};
use pemulih_gambar_cuda::{cudnn_version, device_uuid};

pub(super) struct MatmulPlan {
    pub(super) plan: CublasLtGemmPlan,
    pub(super) input_tensor: i32,
    pub(super) weight_offset: usize,
    pub(super) accumulate: bool,
}

/// Extents, operands and tuning options of one cuBLASLt projection plan.
#[derive(Clone, Copy)]
pub(super) struct MatmulSpec {
    cin: i32,
    cout: i32,
    pub(super) count: i32,
    pub(super) ld_in: i32,
    ld_w: i32,
    /// Bias weight offset, or negative for no bias.
    bias_offset: i32,
    cache_tag: i32,
    pub(super) input_tensor: i32,
    pub(super) weight_offset: usize,
    pub(super) accumulate: bool,
    /// Runs this projection in FP16 inside an FP32 session.
    selective: bool,
    /// Times candidates by CUDA graph replay instead of direct launches.
    replay: bool,
}

impl ActiveRunner {
    pub(super) fn compute_plan_key(
        shared: &SharedResources,
        shape: GateShape,
        fp16: bool,
        fp32: bool,
        tune_projections: bool,
        fp16_qkv: bool,
    ) -> Result<Digest> {
        let device = shared.primary.device;
        let build = &shared.build;
        let content_digest = &shared.model.content_digest;
        let scratch_limit_bytes = shared.workspace_limit;

        let uuid = device_uuid(device)?;
        let algo_size = narrow::<usize, u32>(
            std::mem::size_of::<pemulih_gambar_cuda::sys::cublaslt::CublasLtMatmulAlgo>(),
            "cuBLASLt algorithm size",
        )?;
        let opt_flags = u32::from(fp16)
            | (u32::from(tune_projections) << 1)
            | (u32::from(fp16_qkv) << 2)
            | (u32::from(fp32) << 3);
        let mut hasher = Sha256::new();
        hasher.update(build);
        hasher.update(content_digest);
        hasher.update(shape.n.to_le_bytes());
        hasher.update(shape.h.to_le_bytes());
        hasher.update(shape.w.to_le_bytes());
        hasher.update(PLAN_FORMAT_VERSION.to_le_bytes());
        hasher.update(ModelFamily::GateRV3.id().to_le_bytes());
        hasher.update(PLAN_SCHEMA.to_le_bytes());
        hasher.update(
            narrow::<usize, u32>(std::mem::size_of::<*const c_void>(), "pointer size")?
                .to_le_bytes(),
        );
        hasher.update(algo_size.to_le_bytes());
        // At most 2048 MiB (checked when the session opens), so it fits in a u32.
        hasher.update(
            narrow::<usize, u32>(scratch_limit_bytes, "GateRV3 workspace limit")?.to_le_bytes(),
        );
        hasher.update(opt_flags.to_le_bytes());
        hasher.update(uuid.bytes);
        hash_driver_version(&mut hasher)?;
        hasher.update(cudnn_version()?.to_le_bytes());
        hasher.update(cublaslt_version()?.to_le_bytes());
        Ok(hasher.finalize().into())
    }

    fn ensure_tuning_workspace(&mut self) -> Result<()> {
        if !self.tuning_arena_cleared {
            memset_d8_async(
                self.arena.as_ptr(),
                0x28,
                self.arena_bytes,
                self.stream.raw(),
            )?;
            self.tuning_arena_cleared = true;
        }
        if self.scratch.as_ptr() != 0 || self.scratch_limit_bytes == 0 {
            return Ok(());
        }
        self.scratch = DeviceBuffer::alloc_unchecked(
            self.context,
            self.scratch_limit_bytes,
            "tuning workspace",
        )?;
        self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.scratch_limit_bytes);
        self.startup_used[1] = device_used_bytes()?;
        Ok(())
    }

    fn measure_direct<F>(&self, stream: CUstream, mut run: F) -> Result<f32>
    where
        F: FnMut() -> Result<bool>,
    {
        if !run()? {
            return Ok(BAD_TIMING);
        }
        self.timing[0].record(stream)?;
        for _ in 0..5 {
            if !run()? {
                return Ok(BAD_TIMING);
            }
        }
        self.timing[1].record(stream)?;
        self.timing[1].synchronize()?;
        self.timing[1]
            .elapsed_ms_since(&self.timing[0])
            .map_err(Into::into)
    }

    fn measure_replay<F>(&self, stream: CUstream, mut run: F) -> Result<f32>
    where
        F: FnMut() -> Result<bool>,
    {
        if !run()? {
            return Ok(BAD_TIMING);
        }
        self.stream.synchronize()?;
        let launches = 8usize;
        let Ok(exec) = CudaGraphExec::capture(self.context, stream, || {
            for _ in 0..launches {
                let ok = run().map_err(|e| CudaError::Unsupported(e.to_string()))?;
                if !ok {
                    return Err(CudaError::Unsupported(
                        "Candidate returned error during graph capture".into(),
                    ));
                }
            }
            Ok(())
        }) else {
            return Ok(BAD_TIMING);
        };
        if exec.launch(stream).is_err() || self.stream.synchronize().is_err() {
            return Ok(BAD_TIMING);
        }
        let mut elapsed = [0.0f32; 3];
        for ms in &mut elapsed {
            self.timing[0].record(stream)?;
            exec.launch(stream)?;
            self.timing[1].record(stream)?;
            self.timing[1].synchronize()?;
            *ms = self.timing[1].elapsed_ms_since(&self.timing[0])?;
        }
        elapsed.sort_by(|a, b| a.total_cmp(b));
        Ok(elapsed[1] / (launches as f32))
    }

    fn build_matmul(&mut self, index: usize, spec: &MatmulSpec, op: &Op) -> Result<MatmulPlan> {
        let MatmulSpec {
            cin,
            cout,
            count,
            ld_in,
            ld_w,
            bias_offset,
            cache_tag,
            input_tensor,
            weight_offset,
            accumulate,
            selective,
            replay,
        } = *spec;

        if selective {
            self.optimization_stats[STAT_FP16_QKV_PROJECTIONS] += 1;
        }
        let half_compute = (self.fp16 || selective) && !self.fp32;
        let io_type = if self.fp32 { CUDA_R_32F } else { CUDA_R_16F };
        let mut plan = CublasLtGemmPlan::new(&GemmDesc {
            half_compute,
            with_bias: bias_offset >= 0,
            bias_type: None,
            input_type: io_type,
            weight: MatrixShape {
                rows: cin as u64,
                cols: cout as u64,
                ld: i64::from(ld_w),
            },
            input: MatrixShape {
                rows: cin as u64,
                cols: count as u64,
                ld: i64::from(ld_in),
            },
            output_type: io_type,
            output: MatrixShape {
                rows: cout as u64,
                cols: count as u64,
                ld: i64::from(cout),
            },
        })?;
        if bias_offset >= 0 {
            plan.set_bias_pointer(self.weight_ptr(bias_offset))?;
        }
        let key: PlanShape = [cin, cout, count, ld_in, cache_tag];
        if let Some(&cached) = self.gemm_algorithms.get(&key) {
            plan.algorithm = cached.algorithm;
            plan.workspace = narrow(cached.workspace, "cached cuBLASLt workspace")?;
            return Ok(MatmulPlan {
                plan,
                input_tensor,
                weight_offset,
                accumulate,
            });
        }
        if let Some(&saved) = self.plan_cache.gemms.get(&key)
            && saved.workspace <= self.scratch_limit_bytes as u64
            && let Some(checked) = plan.check_algo(self.blas, &saved.algorithm)?
            && checked.workspace_size as u64 == saved.workspace
        {
            plan.algorithm = saved.algorithm;
            plan.workspace = checked.workspace_size;
            self.workspace_bytes = self.workspace_bytes.max(plan.workspace);
            self.gemm_algorithms.insert(key, saved);
            return Ok(MatmulPlan {
                plan,
                input_tensor,
                weight_offset,
                accumulate,
            });
        }

        self.ensure_tuning_workspace()?;
        self.plan_cache.record_tuning();
        let baseline_candidates = 8usize;
        let max_cands = if replay { 24 } else { baseline_candidates };
        let results = plan.heuristics(self.blas, self.scratch_limit_bytes as u64, max_cands)?;
        let out_ptr = self.tensor_ptr(op.out);
        let element = if self.fp32 { 4 } else { 2 };
        let in_ptr = self.tensor_ptr(input_tensor) + ((element * op.y) as u64);
        let weight_ptr = self.weight_ptr(op.weight[0]) + (weight_offset as u64);
        let scratch_ptr = self.scratch.as_ptr();
        let stream_raw = self.stream.raw();
        let blas = self.blas;

        let mut best = BAD_TIMING;
        let mut chosen: Option<(
            pemulih_gambar_cuda::sys::cublaslt::CublasLtMatmulAlgo,
            usize,
        )> = None;
        let try_candidates =
            |runner: &Self,
             slice: &[pemulih_gambar_cuda::sys::cublaslt::CublasLtMatmulHeuristicResult],
             graph_replay: bool,
             best: &mut f32,
             chosen: &mut Option<(
                pemulih_gambar_cuda::sys::cublaslt::CublasLtMatmulAlgo,
                usize,
            )>|
             -> Result<()> {
                for cand in slice {
                    if cand.state != CUBLAS_STATUS_SUCCESS
                        || cand.workspace_size > runner.scratch_limit_bytes
                    {
                        continue;
                    }
                    let algo = cand.algo;
                    let ws = cand.workspace_size;
                    let run = || {
                        let io = GemmIo {
                            out: out_ptr,
                            input: in_ptr,
                            weight: weight_ptr,
                            bias: None,
                            accumulate,
                        };
                        let st =
                            plan.matmul_status(blas, &algo, scratch_ptr, ws, io, stream_raw)?;
                        Ok(st == CUBLAS_STATUS_SUCCESS)
                    };
                    let elapsed = if graph_replay {
                        runner.measure_replay(stream_raw, run)?
                    } else {
                        runner.measure_direct(stream_raw, run)?
                    };
                    if elapsed < *best {
                        *best = elapsed;
                        *chosen = Some((algo, ws));
                    }
                }
                Ok(())
            };

        if replay {
            try_candidates(self, &results, true, &mut best, &mut chosen)?;
            if best != BAD_TIMING {
                self.optimization_stats[STAT_REPLAY_TUNED_SHAPES] += 1;
            }
        }
        if best == BAD_TIMING {
            let limit = results.len().min(baseline_candidates);
            try_candidates(self, &results[..limit], false, &mut best, &mut chosen)?;
        }
        let Some((algo, ws)) = chosen else {
            return Err(InferError::InvalidArgument(format!(
                "No working cuBLASLt plan for operation {index}"
            )));
        };
        plan.algorithm = algo;
        plan.workspace = ws;
        self.workspace_bytes = self.workspace_bytes.max(ws);
        self.timed_plans += 1;
        let selected = GemmChoice {
            algorithm: algo,
            workspace: ws as u64,
        };
        self.gemm_algorithms.insert(key, selected);
        self.plan_cache.gemms.insert(key, selected);
        Ok(MatmulPlan {
            plan,
            input_tensor,
            weight_offset,
            accumulate,
        })
    }

    pub(super) fn prepare_matmul(
        &mut self,
        index: usize,
        a: TensorGeom,
        out: TensorGeom,
        op: &Op,
    ) -> Result<()> {
        let selective = self.fp16_qkv && a.c == 512 && out.c == 2560;
        let replay = self.tune_projections && (a.pixels() >= 4096 || a.c >= 512);
        let cin = a.c - op.y;
        let count = out.pixels() * self.batch;
        let ld_in = self.conv_ld_in[index];
        let plan = self.build_matmul(
            index,
            &MatmulSpec {
                cin,
                cout: out.c,
                count,
                ld_in,
                ld_w: cin,
                bias_offset: op.weight[1],
                cache_tag: i32::from(op.weight[1] >= 0),
                input_tensor: op.input[0],
                weight_offset: 0,
                accumulate: false,
                selective,
                replay,
            },
            op,
        )?;
        self.matmuls[index].push(plan);
        Ok(())
    }

    fn prepare_concat_matmul(
        &mut self,
        index: usize,
        cat: Op,
        cat_out: TensorGeom,
        out: TensorGeom,
        op: &Op,
    ) -> Result<()> {
        let selective = self.fp16_qkv && cat_out.c == 512 && out.c == 2560;
        let replay = self.tune_projections && (cat_out.pixels() >= 4096 || cat_out.c >= 512);
        let count = out.pixels() * self.batch;
        let ld_w = cat_out.c;
        let mut ch_off = 0usize;
        for (k, &cid) in cat.input.iter().enumerate().take(4) {
            if cid < 0 {
                break;
            }
            let part = self.tensors[cid as usize];
            let bias_off = if k == 0 { op.weight[1] } else { -1 };
            let base_tag = if k == 0 {
                if op.weight[1] >= 0 { 2 } else { 6 }
            } else {
                4
            };
            let tag = base_tag | (ld_w << 3);
            let plan = self.build_matmul(
                index,
                &MatmulSpec {
                    cin: part.c,
                    cout: out.c,
                    count,
                    ld_in: part.c,
                    ld_w,
                    bias_offset: bias_off,
                    cache_tag: tag,
                    input_tensor: cid,
                    weight_offset: ch_off * 2,
                    accumulate: k > 0,
                    selective,
                    replay,
                },
                op,
            )?;
            self.matmuls[index].push(plan);
            ch_off += part.c as usize;
        }
        Ok(())
    }

    fn prepare_conv(
        &mut self,
        index: usize,
        in_t: TensorGeom,
        out_t: TensorGeom,
        op: &Op,
    ) -> Result<()> {
        let key: PlanShape = [in_t.h, in_t.w, in_t.c, out_t.c, op.x];
        if !self.convolutions.contains_key(&key) {
            // The 8-channel RGB stem and tail accumulate in FP32 even in FP16 sessions:
            // +0.3 to +0.6 dB page PSNR for under 1% of batch-16 time.
            let rgb_bookend = in_t.c == 8 || out_t.c == 8;
            let compute_type = if self.fp16 && !rgb_bookend {
                CUDNN_DATA_HALF
            } else {
                CUDNN_DATA_FLOAT
            };
            let mut conv = CudnnLegacyConv::new_unselected(
                ConvShape {
                    n: self.batch,
                    h: in_t.h,
                    w: in_t.w,
                    cin: in_t.c,
                    cout: out_t.c,
                    kh: op.x,
                    kw: op.x,
                },
                CUDNN_DATA_HALF,
                compute_type,
                CUDNN_TENSOR_NHWC,
            )?;
            let mut restored = false;
            if let Some(&saved) = self.plan_cache.convolutions.get(&key)
                && (saved.algorithm as usize) < CUDNN_CONVOLUTION_FWD_ALGO_COUNT
                && let Ok(saved_algorithm) = i32::try_from(saved.algorithm)
                && let Ok(saved_math) = i32::try_from(saved.math)
                && saved_math <= CUDNN_FMA_MATH
                && saved.workspace <= self.scratch_limit_bytes as u64
                && let Some(required) =
                    conv.try_configure_algo(self.cudnn, saved_algorithm, saved_math)
                && (required as u64) == saved.workspace
            {
                self.workspace_bytes = self.workspace_bytes.max(required);
                restored = true;
            }
            if !restored {
                self.ensure_tuning_workspace()?;
                self.plan_cache.record_tuning();
                conv.set_math_type(CUDNN_TENSOR_OP_MATH)?;
                let results = conv.heuristic_algorithms(self.cudnn)?;
                let in_ptr = self.tensor_ptr(op.input[0]);
                let w_ptr = self.weight_ptr(op.weight[0]);
                let out_ptr = self.tensor_ptr(op.out);
                let scratch_ptr = self.scratch.as_ptr();
                let cudnn = self.cudnn;
                let stream_raw = self.stream.raw();
                let mut best = BAD_TIMING;
                let mut chosen: Option<(i32, i32, usize)> = None;
                for cand in &results {
                    if cand.status != CUDNN_STATUS_SUCCESS || cand.memory > self.scratch_limit_bytes
                    {
                        continue;
                    }
                    conv.set_math_type(cand.math_type)?;
                    conv.algorithm = cand.algo;
                    conv.workspace = cand.memory;
                    let elapsed = self.measure_direct(stream_raw, || {
                        let st = conv.forward_status(
                            cudnn,
                            in_ptr,
                            w_ptr,
                            scratch_ptr,
                            cand.memory,
                            out_ptr,
                        )?;
                        Ok(st == CUDNN_STATUS_SUCCESS)
                    })?;
                    if elapsed < best {
                        best = elapsed;
                        chosen = Some((cand.algo, cand.math_type, cand.memory));
                    }
                }
                let Some((algo, math, ws)) = chosen else {
                    return Err(InferError::InvalidArgument(format!(
                        "No cuDNN plan for operation {index}"
                    )));
                };
                conv.algorithm = algo;
                conv.workspace = ws;
                conv.set_math_type(math)?;
                self.workspace_bytes = self.workspace_bytes.max(ws);
                self.timed_plans += 1;
                self.plan_cache.convolutions.insert(
                    key,
                    ConvChoice {
                        algorithm: narrow(algo, "cuDNN algorithm")?,
                        math: narrow(math, "cuDNN math type")?,
                        workspace: ws as u64,
                    },
                );
            }
            self.convolutions.insert(key, conv);
        }
        self.conv_key_by_op[index] = Some(key);
        Ok(())
    }

    pub(super) fn prepare(&mut self) -> Result<()> {
        let ops_len = self.ops.len();
        self.conv_key_by_op = vec![None; ops_len];
        self.matmuls = (0..ops_len).map(|_| Vec::new()).collect();
        self.kernel_by_op = vec![None; ops_len];
        self.pool_fused = vec![false; ops_len];
        self.conv3x3_fused = vec![0; ops_len];

        let mut tensor_uses = vec![0i32; self.tensors.len()];
        for op in &self.ops {
            for &id in &op.input {
                if id >= 0 {
                    tensor_uses[id as usize] += 1;
                }
            }
        }
        let distinct_storage = |a_id: i32, b_id: i32| -> bool {
            if a_id == b_id {
                return false;
            }
            let pa = self.addresses[a_id as usize];
            let pb = self.addresses[b_id as usize];
            if pa == 0 || pb == 0 {
                return true;
            }
            let ea = pa + (self.tensors[a_id as usize].elements() as u64) * 2 * (self.batch as u64);
            let eb = pb + (self.tensors[b_id as usize].elements() as u64) * 2 * (self.batch as u64);
            pa.max(pb) >= ea.min(eb)
        };

        for i in 0..ops_len.saturating_sub(1) {
            if self.fused_concat[i] {
                continue;
            }
            let op = self.ops[i];
            let next = self.ops[i + 1];
            if op.kind != OpKind::Conv
                || op.x != 3
                || op.y != 0
                || op.weight[1] >= 0
                || tensor_uses[op.out as usize] != 1
            {
                continue;
            }
            let in_t = self.tensors[op.input[0] as usize];
            let conv_out = self.tensors[op.out as usize];
            if in_t.c != 32
                || conv_out.c != 32
                || in_t.h != conv_out.h
                || in_t.w != conv_out.w
                || self.batch > 65535
            {
                continue;
            }
            if next.kind == OpKind::Silu
                && next.input[0] == op.out
                && distinct_storage(op.input[0], next.out)
            {
                self.conv3x3_fused[i] = 1;
                self.conv3x3_fused[i + 1] = 3;
            } else if next.kind == OpKind::Span
                && next.input[0] == op.out
                && next.input[1] >= 0
                && distinct_storage(op.input[0], next.out)
                && distinct_storage(next.input[1], next.out)
            {
                self.conv3x3_fused[i] = 2;
                self.conv3x3_fused[i + 1] = 3;
            }
        }

        self.add_bias = self.lookup(if self.fp16 { "bias16" } else { "bias" })?;
        self.mean_project = self.lookup(if self.fp16 {
            "mean_project16_split"
        } else {
            "mean_project_split"
        })?;
        if self.fp16 && self.variable_pool() {
            self.dynamic_mean_project = Some(self.lookup("mean_project16_dynamic_split")?);
        }
        if self.fuse_gate_pool {
            let base = if self.fp16 {
                "gate_pool16_32"
            } else {
                "gate_pool32"
            };
            let name = if self.variable_pool() {
                format!("{base}_dynamic")
            } else {
                base.to_string()
            };
            self.gate_pool_kernel = Some(self.lookup(&name)?);
        }

        let op_names: [Option<&str>; 18] = [
            Some("pack"),
            None,
            None,
            None,
            Some("mean_partial"),
            Some("local_skip"),
            None,
            Some("global_skip"),
            Some("shuffle"),
            Some("concat"),
            Some("silu"),
            Some("span_gate"),
            Some("depthwise"),
            Some("attention"),
            Some("gate"),
            Some("add"),
            Some("rgb"),
            Some("shuffle_concat"),
        ];

        for i in 0..ops_len {
            if self.fused_concat[i] || self.conv3x3_fused[i] == 3 {
                continue;
            }
            let op = self.ops[i];
            let out = self.tensors[op.out as usize];
            if op.kind == OpKind::MeanProject {
                let gated = self.tensors[op.input[0] as usize];
                let pixels = gated.pixels();
                let fused = self.fuse_gate_pool
                    && i > 0
                    && self.ops[i - 1].kind == OpKind::Local
                    && self.ops[i - 1].out == op.input[0]
                    && gated.h == self.height
                    && gated.w == self.width
                    && gated.c == 32
                    && out.c == 32;
                self.pool_fused[i] = fused;
                let chunk = if fused { GATE_POOL_CHUNK } else { 256 };
                let partial_bytes = ((pixels + chunk - 1) / chunk) as usize
                    * (self.batch as usize)
                    * (out.c as usize)
                    * if self.fp16 { 2 } else { 4 };
                self.workspace_bytes = self.workspace_bytes.max(partial_bytes);
                if fused {
                    self.optimization_stats[STAT_FUSED_GATE_POOL_SITES] += 1;
                    if let Some(split_fn) = self.kernel_by_op[i - 1] {
                        self.optimization_stats[STAT_SPLIT_GATE_REGISTERS] =
                            func_num_regs(split_fn)?;
                    }
                    if let Some(gp_fn) = self.gate_pool_kernel {
                        self.optimization_stats[STAT_FUSED_GATE_REGISTERS] = func_num_regs(gp_fn)?;
                    }
                }
            }

            if op.kind == OpKind::Conv {
                let in_t = self.tensors[op.input[0] as usize];
                if op.x == 1 {
                    if i > 0 && self.fused_concat[i - 1] {
                        let cat = self.ops[i - 1];
                        if in_t.c == 128
                            && out.c == 32
                            && cat.input[0] >= 0
                            && cat.input[1] >= 0
                            && cat.input[2] >= 0
                            && cat.input[3] >= 0
                            && self.tensors[cat.input[0] as usize].c == 32
                            && self.tensors[cat.input[1] as usize].c == 32
                            && self.tensors[cat.input[2] as usize].c == 32
                            && self.tensors[cat.input[3] as usize].c == 32
                        {
                            let k = self.lookup(if self.fp16 {
                                "concat_conv1x1_32_16"
                            } else {
                                "concat_conv1x1_32"
                            })?;
                            self.kernel_by_op[i] = Some(k);
                        } else {
                            self.prepare_concat_matmul(i, cat, in_t, out, &op)?;
                        }
                    } else if self.conv_ld_in[i] == 96 && in_t.c == 48 && out.c == 32 && op.y == 0 {
                        // L0 fc2 reads 48 of the 96 channels per pixel of the in-place inception buffer.
                        let k = self.lookup(if self.fp16 {
                            "strided_conv1x1_48_32_16"
                        } else {
                            "strided_conv1x1_48_32"
                        })?;
                        self.kernel_by_op[i] = Some(k);
                    } else {
                        self.prepare_matmul(i, in_t, out, &op)?;
                    }
                } else if self.conv3x3_fused[i] == 1 {
                    let name = if self.fp16_conv_accum {
                        "conv3x3_32_silu_16"
                    } else {
                        "conv3x3_32_silu"
                    };
                    self.kernel_by_op[i] = Some(self.lookup(name)?);
                } else if self.conv3x3_fused[i] == 2 {
                    let name = if self.fp16_conv_accum {
                        "conv3x3_32_span_16"
                    } else {
                        "conv3x3_32_span"
                    };
                    self.kernel_by_op[i] = Some(self.lookup(name)?);
                } else {
                    self.prepare_conv(i, in_t, out, &op)?;
                }
            } else if op.kind == OpKind::Attention && op.weight[0] >= 0 {
                if out.pixels() == 64 {
                    self.kernel_by_op[i] = Some(self.lookup("attention_channels")?);
                } else {
                    self.kernel_by_op[i] = Some(self.lookup("channel_attention_probabilities")?);
                    self.apply_channel_attention = Some(self.lookup("channel_attention_apply")?);
                    let prob_bytes = (self.batch as usize) * 16 * 32 * 32 * 2;
                    self.workspace_bytes = self.workspace_bytes.max(prob_bytes);
                }
            } else if op.kind == OpKind::Rms {
                let mut name = if self.fp16 { "rms16_" } else { "rms" }.to_string();
                if self.fused_norm(i) {
                    if i == 0
                        || !matches!(self.ops[i - 1].kind, OpKind::LocalSkip | OpKind::GlobalSkip)
                    {
                        return Err(InferError::InvalidArgument(
                            "Invalid fused RMS operation".into(),
                        ));
                    }
                    name = if self.ops[i - 1].kind == OpKind::LocalSkip {
                        "local_norm"
                    } else {
                        "global_norm"
                    }
                    .to_string();
                    if self.fp16 {
                        name.push_str("16_");
                    }
                }
                name.push_str(&out.c.to_string());
                self.kernel_by_op[i] = Some(self.lookup(&name)?);
            } else if matches!(op.kind, OpKind::Local | OpKind::Inception) {
                let channels = if op.kind == OpKind::Local {
                    out.c
                } else {
                    2 * out.c / 3
                };
                let base = if op.kind == OpKind::Local {
                    if self.fp16 {
                        "local_gate16_"
                    } else {
                        "local_gate"
                    }
                } else if self.fp16 {
                    "inception16_"
                } else {
                    "inception"
                };
                let mut name = format!("{base}{channels}");
                if Self::variable_spatial(channels, out) {
                    name.push_str("_dynamic");
                }
                self.kernel_by_op[i] = Some(self.lookup(&name)?);
            } else {
                let Some(base) = op_names[op.kind as usize] else {
                    return Err(InferError::InvalidArgument(format!(
                        "GateRV3 operation {i} has no kernel"
                    )));
                };
                let mut name = base.to_string();
                if self.fp16
                    && !matches!(
                        op.kind,
                        OpKind::Shuffle | OpKind::Concat | OpKind::ShuffleConcat
                    )
                {
                    name.push_str("16");
                }
                if (op.kind == OpKind::MeanProject && self.variable_pool())
                    || (op.kind == OpKind::Depthwise && (out.h != 8 || out.w != 8))
                    || (op.kind == OpKind::Attention && out.pixels() != 64)
                {
                    name.push_str("_dynamic");
                }
                self.kernel_by_op[i] = Some(self.lookup(&name)?);
            }
        }
        Ok(())
    }

    pub(super) fn disable_fusion(&mut self, diagnostic: String) {
        self.silu_bindings.clear();
        self.silu_plan = None;
        self.fused_silu_count = 0;
        self.fusion_diagnostic = diagnostic;
    }

    pub(super) fn prepare_silu(&mut self) {
        let mut uses = vec![0i32; self.tensors.len()];
        for op in &self.ops {
            for &id in &op.input {
                if id >= 0 {
                    uses[id as usize] += 1;
                }
            }
        }
        for i in 0..self.ops.len().saturating_sub(1) {
            if self.conv3x3_fused[i] != 0 {
                continue;
            }
            let conv = self.ops[i];
            let silu = self.ops[i + 1];
            if conv.kind != OpKind::Conv
                || conv.x != 3
                || conv.weight[1] >= 0
                || silu.kind != OpKind::Silu
                || silu.input[0] != conv.out
                || uses[conv.out as usize] != 1
            {
                continue;
            }
            let x = self.tensors[conv.input[0] as usize];
            let y = self.tensors[silu.out as usize];
            if x.h != self.height
                || x.w != self.width
                || x.c != 32
                || y.h != self.height
                || y.w != self.width
                || y.c != 32
            {
                continue;
            }
            let x_start = x.offset as usize;
            let y_start = y.offset as usize;
            let x_end = x_start + (x.elements() as usize) * 2;
            let y_end = y_start + (y.elements() as usize) * 2;
            if x_start.max(y_start) < x_end.min(y_end) {
                continue;
            }
            self.silu_sites.push(i);
        }
        if self.silu_sites.is_empty() {
            self.fusion_diagnostic =
                "Schedule has no compatible non-aliasing convolution/SiLU sites".into();
            return;
        }
        let graph = match CudnnConvGraph::new(
            self.cudnn,
            &ConvGraphSpec {
                shape: ConvShape {
                    n: self.batch,
                    h: self.height,
                    w: self.width,
                    cin: 32,
                    cout: 32,
                    kh: 3,
                    kw: 3,
                },
                groups: 1,
                io_type: CUDNN_DATA_HALF,
                fp16_compute: self.fp16,
                layout: CUDNN_TENSOR_NHWC,
                silu: SiluFusion::BiasFree,
            },
        ) {
            Ok(graph) => graph,
            Err(e) => {
                self.disable_fusion(e.to_string());
                return;
            }
        };
        match graph.candidates(self.cudnn, self.scratch_limit_bytes, true, false) {
            Ok(mut candidates) if !candidates.is_empty() => {
                let chosen = candidates.swap_remove(0);
                self.workspace_bytes = self.workspace_bytes.max(chosen.workspace);
                self.silu_plan = Some(CudnnBackendPlan {
                    graph: Some(graph),
                    plan: chosen.plan,
                    workspace: chosen.workspace,
                });
            }
            Ok(_) => {
                self.disable_fusion("No supported cuDNN convolution/SiLU graph plan".into());
            }
            Err(e) => self.disable_fusion(e.to_string()),
        }
    }

    pub(super) fn bind_silu(&mut self) {
        if self.silu_plan.is_none() {
            return;
        }
        if let Err(e) = self.try_bind_silu() {
            self.disable_fusion(e.to_string());
        }
    }

    fn try_bind_silu(&mut self) -> Result<()> {
        self.silu_bindings.clear();
        self.silu_bindings.resize_with(self.ops.len(), || None);
        for &i in &self.silu_sites {
            let conv = self.ops[i];
            let desc = bind_conv_variant(
                self.tensor_ptr(conv.input[0]),
                self.weight_ptr(conv.weight[0]),
                self.tensor_ptr(self.ops[i + 1].out),
                self.scratch.as_ptr(),
                0,
            )?;
            self.silu_bindings[i] = Some(desc);
        }
        // A trial run on the first site checks the bindings before graph capture.
        if let (Some(silu), Some(&first)) = (&self.silu_plan, self.silu_sites.first())
            && let Some(binding) = &self.silu_bindings[first]
        {
            cudnn_backend_execute(self.cudnn, &silu.plan, binding)?;
        }
        self.stream.synchronize()?;
        self.fused_silu_count = narrow(self.silu_sites.len(), "GateRV3 SiLU site count")?;
        Ok(())
    }
}
