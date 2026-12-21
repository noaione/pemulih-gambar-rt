//! cuDNN convolution plan selection, tuning, and `.umplan` cache handling for ESRGAN.

use super::{EsrganSession, lanes_i32};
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

const SAVED_PLAN_MARKER: u32 = 0x4553;
const SAVED_FALLBACK_MARKER: u32 = 0x4546;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PlanKind {
    Unfused = 0,
    FusedLeaky = 1,
    StridedXyLeaky = 2,
    StridedXLeaky = 3,
    StridedXUnfused = 4,
    /// Single-image plans for one tail strip.
    StripLeaky = 5,
    StripUnfused = 6,
}

impl PlanKind {
    pub(super) const fn is_fused(self) -> bool {
        matches!(
            self,
            Self::FusedLeaky | Self::StridedXyLeaky | Self::StridedXLeaky | Self::StripLeaky
        )
    }

    const fn batch(self, n: i32) -> i32 {
        match self {
            Self::StripLeaky | Self::StripUnfused => 1,
            _ => n,
        }
    }

    pub(super) const fn x_stride(self, cat_ch: i64) -> Option<i64> {
        match self {
            Self::StridedXyLeaky | Self::StridedXLeaky | Self::StridedXUnfused => Some(cat_ch),
            _ => None,
        }
    }

    pub(super) const fn y_stride(self, cat_ch: i64) -> Option<i64> {
        match self {
            Self::StridedXyLeaky => Some(cat_ch),
            _ => None,
        }
    }
}

impl EsrganSession {
    pub(super) fn shape_key(
        h: i32,
        w: i32,
        cin: usize,
        cout: usize,
        kind: PlanKind,
    ) -> Result<PlanShape> {
        Ok([
            h,
            w,
            narrow(cin, "ESRGAN input channels")?,
            narrow(cout, "ESRGAN output channels")?,
            kind as i32,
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
        hasher.update(self.rdb_mode.to_le_bytes());
        hasher.update([
            u8::from(self.use_winograd()),
            u8::from(self.use_fast_tail()),
            u8::from(self.use_direct_rdb()),
            u8::from(self.use_direct_c5()),
        ]);
        self.plan_key = hasher.finalize().into();
        self.plan_cache.open(dir, "esrgan", &self.plan_key);
    }

    pub(super) fn try_make_plan(
        &mut self,
        dims: ConvDims,
        kind: PlanKind,
        in_buf: CUdeviceptr,
        out_buf: CUdeviceptr,
        weight_ptr: CUdeviceptr,
        bias_ptr: CUdeviceptr,
    ) -> Result<bool> {
        let ConvDims { h, w, cin, cout } = dims;
        let key = Self::shape_key(h, w, cin, cout, kind)?;
        let [_, _, cin_i32, cout_i32, _] = key;
        if self.plans.contains_key(&key) {
            return Ok(true);
        }
        let limit = narrow(self.workspace_limit, "ESRGAN workspace limit")?;
        let cudnn = self.cudnn_raw();
        let stream = self.stream.raw();
        let run_bias = if kind.is_fused() { bias_ptr } else { 0 };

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
                    weight: weight_ptr,
                    output: out_buf,
                    bias: run_bias,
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
                return Ok(true);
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
        let cat_ch = self.arch.cat_channels() as i64;
        let x_stride = kind.x_stride(cat_ch);
        let y_stride = kind.y_stride(cat_ch);
        let silu = if kind.is_fused() {
            SiluFusion::LeakyReluWithBias {
                float_bias: !self.fp16,
            }
        } else {
            SiluFusion::None
        };

        // conv_first keeps FP32 compute in FP16 sessions: +0.7 dB raw PSNR for about 0.2% more
        // batch-1 time on an RTX 3050 (4x model).
        let stem = cin_i32 == lanes_i32(self.arch.in_nc_internal() as i32);
        let mut half_compute = self.fp16 && !stem;
        let make_graph = |fp16_comp: bool| -> Result<CudnnConvGraph> {
            Ok(CudnnConvGraph::new_strided(
                cudnn,
                &ConvGraphSpec {
                    shape: ConvShape {
                        n: kind.batch(self.shape.n),
                        h,
                        w,
                        cin: cin_i32,
                        cout: cout_i32,
                        kh: 3,
                        kw: 3,
                    },
                    groups: 1,
                    io_type,
                    fp16_compute: fp16_comp,
                    layout,
                    silu,
                },
                x_stride,
                y_stride,
            )?)
        };

        let mut graph = make_graph(half_compute)?;
        let mut candidates = graph.candidates_matching(cudnn, limit, 0, |_, _| true, true)?;
        if candidates.is_empty() && half_compute {
            half_compute = false;
            graph = make_graph(false)?;
            candidates = graph.candidates_matching(cudnn, limit, 0, |_, _| true, true)?;
            if !candidates.is_empty() {
                self.fp16_fallback_plans += 1;
            }
        }
        if candidates.is_empty() {
            return Ok(false);
        }
        self.plan_cache.record_tuning();

        let before = self.scratch.len();
        let selected = select_fastest_cudnn_plan(
            &CudnnConvRun {
                cudnn,
                stream,
                input: in_buf,
                weight: weight_ptr,
                output: out_buf,
                bias: run_bias,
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
            return Ok(false);
        };

        self.workspace_bytes = self.workspace_bytes.max(workspace);
        self.timed_plans += 1;
        if let Some(json) = CudnnConvGraph::plan_json(&plan)
            && !json.is_empty()
        {
            let marker = if half_compute == (self.fp16 && !stem) {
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
        Ok(true)
    }

    pub(super) fn make_plan(
        &mut self,
        dims: ConvDims,
        kind: PlanKind,
        in_buf: CUdeviceptr,
        out_buf: CUdeviceptr,
        weight_ptr: CUdeviceptr,
        bias_ptr: CUdeviceptr,
    ) -> Result<()> {
        if self.try_make_plan(dims, kind, in_buf, out_buf, weight_ptr, bias_ptr)? {
            return Ok(());
        }
        Err(InferError::InvalidArgument(format!(
            "No cuDNN convolution for ESRGAN {} to {} ({}x{}) within workspace limit",
            dims.cin, dims.cout, dims.h, dims.w
        )))
    }
}
