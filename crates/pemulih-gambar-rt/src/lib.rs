#[cfg(all(target_os = "macos", not(feature = "vulkan")))]
compile_error!("macOS has no CUDA: the `vulkan` feature cannot be disabled there");

pub mod error;
pub mod kernel;
pub mod kernels;
pub mod session;
pub mod tiler;
mod tiling;
#[cfg(feature = "vulkan")]
mod vulkan_tiler;

pub use error::{InferError, Result};
pub use kernel::KernelSession;
pub use pemulih_gambar_common::{
    ModelFamily, ModelInfo, OverlapMethod, PageFormat, Precision, Shape, TileLayout,
    TilingConstraints, TilingOptions,
};
pub use pemulih_gambar_cuda::load_cuda_libraries;
#[cfg(feature = "vulkan")]
pub use pemulih_gambar_vulkan::{
    AdapterInfo as VulkanAdapter, enumerate_adapters as vulkan_adapters,
};
pub use session::{
    Backend, CacheStatus, InferenceSession, MemoryInfo, SessionInfo, SessionOptions,
};
