use pemulih_gambar_common::model::IoDesc;
use pemulih_gambar_common::{ModelInfo, Shape, TilingConstraints, TilingOptions};

use crate::error::{InferError, Result};
use crate::session::{MemoryInfo, SessionInfo};
use crate::tiler::PageBuffers;

/// Per-model-family GPU execution backend implemented by each kernel module.
pub trait KernelSession: Send {
    fn model_info(&self) -> ModelInfo;
    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints::default()
    }
    fn tensors(&self) -> IoDesc;
    fn describe(&self, shape: Shape) -> Result<IoDesc>;
    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo>;
    fn prepare_shape(&mut self, shape: Shape) -> Result<()>;
    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()>;
    #[cfg(feature = "cuda")]
    fn enqueue_device(
        &mut self,
        shape: Shape,
        input: u64,
        output: u64,
        stream: pemulih_gambar_cuda::sys::cuda::CUstream,
    ) -> Result<()>;
    /// The device input and output buffers of the CUDA graph, if the session
    /// is prepared for exactly `shape` and has one. Passing them to
    /// [`Self::enqueue_device`] skips its staging copies; they stay valid until
    /// the session is prepared for another shape. Never prepares or allocates.
    #[cfg(feature = "cuda")]
    fn device_io(&self, _shape: Shape) -> Result<Option<(u64, u64)>> {
        Ok(None)
    }
    fn session_info(&self) -> SessionInfo;
    fn cache_message(&self) -> &str {
        ""
    }
    fn kernel_message(&self) -> String {
        String::new()
    }
    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        Vec::new()
    }
    fn clone_shared(&self) -> Option<Box<dyn KernelSession>> {
        None
    }
    /// Tiles a whole page on the session's own device; Vulkan sessions implement it,
    /// CUDA sessions run through [`crate::tiler::run_tiled`].
    /// `variable` allows several tile shapes, as for the CUDA tiler's edge sessions.
    fn run_tiled_native(
        &mut self,
        _page: PageBuffers<'_>,
        _options: TilingOptions,
        _variable: bool,
    ) -> Result<()> {
        Err(InferError::Unimplemented("page tiling on this backend"))
    }
}
