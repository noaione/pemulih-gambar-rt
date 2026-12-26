//! Plan cache key, load, and candidate timing.

use pemulih_gambar_common::{Digest, ModelFamily};
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_cuda::{KernelImage, PlanKeyBuilder, cublaslt_version};
use sha2::{Digest as Sha2Digest, Sha256};

use super::{BAD_TIMING, GaterShape, Gaterv2Session, PLAN_SCHEMA};
use crate::error::Result;

impl Gaterv2Session {
    pub(super) fn compute_cache_env(
        digest: &Digest,
        image: &KernelImage,
        device: i32,
        fp16: bool,
        fp32: bool,
        tune_plans: bool,
        workspace_limit: u64,
    ) -> Result<Digest> {
        let algo_size =
            std::mem::size_of::<pemulih_gambar_cuda::sys::cublaslt::CublasLtMatmulAlgo>() as u64;
        let blas_ver = cublaslt_version()? as u64;
        Ok(PlanKeyBuilder::new(
            ModelFamily::GateRV2.id(),
            PLAN_SCHEMA,
            digest,
            image,
            device,
        )?
        .u64(algo_size)
        .u64(blas_ver)
        .flag(fp16)
        .flag(fp32)
        .flag(tune_plans)
        .u64(workspace_limit)
        .finish())
    }

    pub(super) fn load_plan_cache(&mut self, p: GaterShape) {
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
        hasher.update(p.n.to_le_bytes());
        hasher.update(p.h.to_le_bytes());
        hasher.update(p.w.to_le_bytes());
        self.plan_key = hasher.finalize().into();
        self.plan_cache.open(dir, "gaterv2", &self.plan_key);
    }

    pub(super) fn measure_candidate<F>(&self, stream: CUstream, mut run: F) -> Result<f32>
    where
        F: FnMut() -> Result<bool>,
    {
        if !run()? {
            return Ok(BAD_TIMING);
        }
        self.timing[0].record(stream)?;
        for _ in 0..3 {
            if !run()? {
                return Ok(BAD_TIMING);
            }
        }
        self.timing[1].record(stream)?;
        self.timing[1].synchronize()?;
        Ok(self.timing[1].elapsed_ms_since(&self.timing[0])? / 3.0)
    }
}
