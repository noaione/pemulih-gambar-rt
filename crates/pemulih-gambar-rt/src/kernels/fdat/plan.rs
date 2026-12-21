//! cuDNN and cuBLASLt plan selection for FDAT.

use pemulih_gambar_cuda::sys::cublaslt::{CUBLAS_STATUS_SUCCESS, CUDA_R_32F};
use pemulih_gambar_cuda::sys::cuda::CUdeviceptr;
use pemulih_gambar_cuda::sys::cudnn::{CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_TENSOR_NHWC};
use pemulih_gambar_cuda::{
    ConvGraphSpec, ConvShape, CublasLtGemmPlan, CudnnBackendPlan, CudnnConvGraph, CudnnConvRun,
    GemmChoice, GemmDesc, JsonPlanChoice, MatrixShape, PlanShape, SiluFusion, device_used_bytes,
    restore_cudnn_plan_json, select_fastest_cudnn_plan,
};
use sha2::{Digest as Sha2Digest, Sha256};

use super::{FdatSession, RGB_LANES};
use crate::error::{InferError, Result, narrow};

const SAVED_PLAN_MARKER: u32 = 0x4644;

impl FdatSession {
    pub(super) fn load_plan_cache(&mut self) {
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
        self.plan_cache.open(dir, "fdat", &self.plan_key);
    }

    pub(super) fn make_conv_plan(
        &mut self,
        key: PlanShape,
        in_buf: CUdeviceptr,
        out_buf: CUdeviceptr,
        weight_ptr: CUdeviceptr,
    ) -> Result<()> {
        let [n, h, w, cin, cout] = key;
        if self.plans.contains_key(&key) {
            return Ok(());
        }
        let limit = narrow(self.workspace_limit, "FDAT workspace limit")?;
        let cudnn = self.cudnn_raw();
        let stream = self.stream.raw();
        let run = CudnnConvRun {
            cudnn,
            stream,
            input: in_buf,
            weight: weight_ptr,
            output: out_buf,
            bias: 0,
        };

        if let Some(choice) = self.plan_cache.json_plans.get(&key)
            && choice.math == SAVED_PLAN_MARKER
        {
            let before = self.scratch.len();
            if let Some((plan, workspace)) = restore_cudnn_plan_json(
                &run,
                &choice.json,
                choice.workspace,
                limit,
                &mut self.scratch,
            )? {
                self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.scratch.len());
                if self.scratch.len() > before {
                    self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
                }
                self.workspace_bytes = self.workspace_bytes.max(workspace);
                self.plans.insert(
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

        let io_type = if self.fp32 {
            CUDNN_DATA_FLOAT
        } else {
            CUDNN_DATA_HALF
        };
        // FP32 sums in the RGB tail gain 4 dB in `fp16` for little time; `upsample_rgb` has them too.
        // conv_first (8 or 16 packed input lanes) too: +1.6 dB on FDAT-M 2x at no measurable cost.
        // The body convs stay FP16: FP32 there adds 0.2 dB for 3-4% more time.
        let half_compute = self.fp16 && cin > 16 && cout > RGB_LANES as i32;
        let make_graph = |fp16_comp: bool| -> Result<CudnnConvGraph> {
            Ok(CudnnConvGraph::new(
                cudnn,
                &ConvGraphSpec {
                    shape: ConvShape {
                        n,
                        h,
                        w,
                        cin,
                        cout,
                        kh: 3,
                        kw: 3,
                    },
                    groups: 1,
                    io_type,
                    fp16_compute: fp16_comp,
                    layout: CUDNN_TENSOR_NHWC,
                    silu: SiluFusion::None,
                },
            )?)
        };
        let mut graph = make_graph(half_compute)?;
        let mut candidates = graph.candidates_matching(cudnn, limit, 8, |_, _| true, true)?;
        if candidates.is_empty() && half_compute {
            graph = make_graph(false)?;
            candidates = graph.candidates_matching(cudnn, limit, 8, |_, _| true, true)?;
        }
        if candidates.is_empty() {
            return Err(InferError::InvalidArgument(format!(
                "No cuDNN convolution for FDAT {} to {} ({}x{}) within workspace limit",
                cin, cout, h, w
            )));
        }
        self.plan_cache.record_tuning();
        let before = self.scratch.len();
        let selected =
            select_fastest_cudnn_plan(&run, &self.timing, &mut candidates, &mut self.scratch)?;
        self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.scratch.len());
        if self.scratch.len() > before {
            self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
        }
        let Some((plan, workspace, _)) = selected else {
            return Err(InferError::InvalidArgument(format!(
                "No cuDNN convolution for FDAT {} to {} ({}x{}) within workspace limit",
                cin, cout, h, w
            )));
        };
        self.workspace_bytes = self.workspace_bytes.max(workspace);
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
        self.plans.insert(
            key,
            CudnnBackendPlan {
                graph: Some(graph),
                plan,
                workspace,
            },
        );
        Ok(())
    }

    /// The FP32 linear layers all run as square products over one token plane.
    pub(super) fn make_gemm_plan(&mut self, count: i32) -> Result<()> {
        let slots = self.net.slots as u64;
        let key: PlanShape = [slots as i32, slots as i32, count, 0, 0];
        if self.gemms.contains_key(&key) {
            return Ok(());
        }
        let mut plan = CublasLtGemmPlan::new(&GemmDesc {
            half_compute: false,
            with_bias: false,
            bias_type: None,
            input_type: CUDA_R_32F,
            weight: MatrixShape {
                rows: slots,
                cols: slots,
                ld: slots as i64,
            },
            input: MatrixShape {
                rows: slots,
                cols: count as u64,
                ld: slots as i64,
            },
            output_type: CUDA_R_32F,
            output: MatrixShape {
                rows: slots,
                cols: count as u64,
                ld: slots as i64,
            },
        })?;
        let limit = self.workspace_limit;
        if let Some(saved) = self.plan_cache.gemms.get(&key).copied()
            && saved.workspace <= limit
            && let Some(checked) = plan.check_algo(self.blas.raw(), &saved.algorithm)?
            && checked.workspace_size as u64 == saved.workspace
        {
            plan.algorithm = saved.algorithm;
            plan.workspace = checked.workspace_size;
            self.workspace_bytes = self.workspace_bytes.max(plan.workspace);
            self.gemms.insert(key, plan);
            return Ok(());
        }
        self.plan_cache.record_tuning();
        let results = plan.heuristics(self.blas.raw(), limit, 8)?;
        let mut chosen = None;
        for cand in results {
            if cand.state != CUBLAS_STATUS_SUCCESS || cand.workspace_size as u64 > limit {
                continue;
            }
            if let Some(checked) = plan.check_algo(self.blas.raw(), &cand.algo)? {
                chosen = Some((cand.algo, checked.workspace_size));
                break;
            }
        }
        let Some((algo, ws)) = chosen else {
            return Err(InferError::InvalidArgument(
                "No cuBLASLt plan for FDAT FP32 linear within workspace limit".into(),
            ));
        };
        plan.algorithm = algo;
        plan.workspace = ws;
        self.workspace_bytes = self.workspace_bytes.max(ws);
        self.timed_plans += 1;
        self.plan_cache.gemms.insert(
            key,
            GemmChoice {
                algorithm: algo,
                workspace: ws as u64,
            },
        );
        self.gemms.insert(key, plan);
        Ok(())
    }
}
