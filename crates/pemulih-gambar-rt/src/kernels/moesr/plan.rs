//! cuDNN plan selection, tuning, and the `.umplan` cache key/load/store path.

use pemulih_gambar_common::{Digest, ModelFamily};
use pemulih_gambar_cuda::sys::cudnn::{CUDNN_DATA_HALF, CUDNN_TENSOR_NHWC};
use pemulih_gambar_cuda::{
    ConvGraphSpec, ConvShape, CudnnBackendPlan, CudnnConvGraph, CudnnConvRun, JsonPlanChoice,
    KernelImage, PlanKeyBuilder, PlanShape, SiluFusion, device_used_bytes, restore_cudnn_plan_json,
    select_fastest_cudnn_plan,
};
use sha2::{Digest as Sha2Digest, Sha256};

use super::{MoesrSession, PLAN_SCHEMA, RGB_LANES, SAVED_PLAN_MARKER, SCALE};
use crate::error::{InferError, Result, narrow};

impl MoesrSession {
    pub(super) fn compute_cache_env(
        digest: &Digest,
        image: &KernelImage,
        device: i32,
        fp16: bool,
        fp32: bool,
        fused_gate: bool,
        workspace_limit: u64,
    ) -> Result<Digest> {
        Ok(
            PlanKeyBuilder::new(ModelFamily::MoESR.id(), PLAN_SCHEMA, digest, image, device)?
                .flag(fp16)
                .flag(fp32)
                .flag(fused_gate)
                .u64(workspace_limit)
                .finish(),
        )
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
        hasher.update(self.padded.n.to_le_bytes());
        hasher.update(self.padded.h.to_le_bytes());
        hasher.update(self.padded.w.to_le_bytes());
        self.plan_key = hasher.finalize().into();
        self.plan_cache.open(dir, "moesr", &self.plan_key);
    }

    /// Plan-cache key for one convolution; channel counts are fixed architecture constants.
    pub(super) fn plan_shape(&self, h: i32, w: i32, cin: usize, cout: usize) -> Result<PlanShape> {
        Ok([
            self.padded.n,
            h,
            w,
            narrow(cin, "MoESR input channels")?,
            narrow(cout, "MoESR output channels")?,
        ])
    }

    pub(super) fn make_plan(&mut self, h: i32, w: i32, cin: usize, cout: usize) -> Result<()> {
        let key = self.plan_shape(h, w, cin, cout)?;
        let limit = narrow::<u64, usize>(self.workspace_limit, "MoESR workspace limit")?;
        let cudnn = self.cudnn_raw();
        let stream = self.stream.raw();
        let in_buf = self.gated.as_ptr();
        let weight_buf = self.weights;
        let out_buf = self.projected.as_ptr();

        if let Some(choice) = self.plan_cache.json_plans.get(&key)
            && choice.math == SAVED_PLAN_MARKER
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

        let graph = CudnnConvGraph::new(
            cudnn,
            &ConvGraphSpec {
                shape: ConvShape {
                    n: self.padded.n,
                    h,
                    w,
                    cin: key[3],
                    cout: key[4],
                    kh: 3,
                    kw: 3,
                },
                groups: 1,
                io_type: CUDNN_DATA_HALF,
                // The RGB stem and 48-channel tail keep FP32 compute: +4.7 dB raw PSNR in FP16
                // for no measurable time.
                fp16_compute: self.accumulate_fp16
                    && key[3] != RGB_LANES as i32
                    && key[4] != 3 * SCALE * SCALE,
                layout: CUDNN_TENSOR_NHWC,
                silu: SiluFusion::None,
            },
        )?;
        let mut candidates = graph.candidates_matching(cudnn, limit, 0, |_, _| true, true)?;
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
                "No cuDNN convolution for MoESR {cin} to {cout} channels within the workspace limit"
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
}
