//! cuDNN convolution plan selection, tuning, and `.umplan` cache handling.

use super::{MosrSession, lanes};
use crate::error::{InferError, Result, narrow};
use crate::kernels::ConvDims;
use pemulih_gambar_cuda::sys::cuda::CUdeviceptr;
use pemulih_gambar_cuda::sys::cudnn::{
    CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_TENSOR_NCHW, CUDNN_TENSOR_NHWC,
};
use pemulih_gambar_cuda::{
    ConvGraphSpec, ConvShape, CudnnBackendPlan, CudnnConvGraph, CudnnConvRun, JsonPlanChoice,
    PlanShape, SiluFusion, device_used_bytes, restore_cudnn_plan_json, select_fastest_cudnn_plan,
};
use sha2::{Digest as Sha2Digest, Sha256};

const SAVED_PLAN_MARKER: u32 = 0x4d4f;
const SAVED_FALLBACK_MARKER: u32 = 0x4d46;

impl MosrSession {
    pub(super) fn shape_key(
        h: i32,
        w: i32,
        cin: usize,
        cout: usize,
        k: usize,
    ) -> Result<PlanShape> {
        Ok([
            h,
            w,
            narrow(cin, "MoSR input channels")?,
            narrow(cout, "MoSR output channels")?,
            narrow(k, "MoSR kernel size")?,
        ])
    }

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
        self.plan_cache.open(dir, "mosr", &self.plan_key);
    }

    pub(super) fn make_plan(
        &mut self,
        dims: ConvDims,
        k: usize,
        in_buf: CUdeviceptr,
        out_buf: CUdeviceptr,
    ) -> Result<()> {
        let ConvDims { h, w, cin, cout } = dims;

        let key = Self::shape_key(h, w, cin, cout, k)?;
        let [_, _, cin_i32, cout_i32, k_i32] = key;
        if self.plans.contains_key(&key) {
            return Ok(());
        }
        let limit = narrow(self.workspace_limit, "MoSR workspace limit")?;
        let cudnn = self.cudnn_raw();
        let stream = self.stream.raw();
        let weight_buf = self.weights;

        if let Some(choice) = self.plan_cache.json_plans.get(&key)
            && (choice.math == SAVED_PLAN_MARKER
                || (self.fp16 && choice.math == SAVED_FALLBACK_MARKER))
        {
            let before = self.scratch.len();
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
                &mut self.scratch,
            )? {
                self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.scratch.len());
                if self.scratch.len() > before {
                    self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
                }
                if choice.math == SAVED_FALLBACK_MARKER {
                    self.fp16_fallback_plans += 1;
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
        let layout = if self.fp32 {
            CUDNN_TENSOR_NCHW
        } else {
            CUDNN_TENSOR_NHWC
        };
        // The folded GPS tail keeps FP32 compute: folding the 8 heads loses their cancellation of
        // FP16 rounding (-3.5 dB in FP16). In FP32 it takes 1.5 ms per 512 px tile on an RTX 3050,
        // against 4.7 ms for the unfolded FP16 tail.
        let s = self.arch.s();
        let folded_tail =
            self.fold_gps && k == 3 && cin == self.arch.d() && cout == lanes(3 * s * s);
        let wants_half = self.fp16 && !folded_tail;
        let mut half_compute = wants_half;
        let mut graph = CudnnConvGraph::new(
            cudnn,
            &ConvGraphSpec {
                shape: ConvShape {
                    n: self.shape.n,
                    h,
                    w,
                    cin: cin_i32,
                    cout: cout_i32,
                    kh: k_i32,
                    kw: k_i32,
                },
                groups: 1,
                io_type,
                fp16_compute: half_compute,
                layout,
                silu: SiluFusion::None,
            },
        )?;
        let mut candidates = graph.candidates_matching(cudnn, limit, 0, |_, _| true, true)?;
        if candidates.is_empty() && half_compute {
            half_compute = false;
            graph = CudnnConvGraph::new(
                cudnn,
                &ConvGraphSpec {
                    shape: ConvShape {
                        n: self.shape.n,
                        h,
                        w,
                        cin: cin_i32,
                        cout: cout_i32,
                        kh: k_i32,
                        kw: k_i32,
                    },
                    groups: 1,
                    io_type,
                    fp16_compute: false,
                    layout,
                    silu: SiluFusion::None,
                },
            )?;
            candidates = graph.candidates_matching(cudnn, limit, 0, |_, _| true, true)?;
            self.fp16_fallback_plans += 1;
        }
        self.plan_cache.record_tuning();

        let before = self.scratch.len();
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
            &mut self.scratch,
        )?;
        self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.scratch.len());
        if self.scratch.len() > before {
            self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
        }

        let Some((plan, workspace, _)) = selected else {
            return Err(InferError::InvalidArgument(format!(
                "No cuDNN convolution for MoSR {cin} to {cout} ({k}x{k}) within the workspace limit"
            )));
        };

        self.workspace_bytes = self.workspace_bytes.max(workspace);
        self.timed_plans += 1;
        if let Some(json) = CudnnConvGraph::plan_json(&plan)
            && !json.is_empty()
        {
            let marker = if half_compute == wants_half {
                SAVED_PLAN_MARKER
            } else {
                SAVED_FALLBACK_MARKER
            };
            self.plan_cache.json_plans.insert(
                key,
                JsonPlanChoice {
                    math: marker,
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
}
