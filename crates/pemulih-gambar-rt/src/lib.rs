#[cfg(all(target_os = "macos", not(feature = "vulkan")))]
compile_error!("macOS has no CUDA: the `vulkan` feature cannot be disabled there");

pub mod error;
pub mod kernel;
pub mod kernels;
mod providers;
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
#[cfg(feature = "hip")]
pub use pemulih_gambar_hip::{DeviceInfo as HipAdapter, VramInfo as HipVramInfo};
#[cfg(feature = "vulkan")]
pub use pemulih_gambar_vulkan::{
    AdapterInfo as VulkanAdapter, enumerate_adapters as vulkan_adapters,
};
pub use providers::{available_providers, get_providers, preload_dll_libraries};

/// Preloads the HIP runtime and optionally hipFFT from the supplied directories.
pub fn load_hip_libraries(
    directories: &[&std::path::Path],
    include_hipfft: bool,
) -> Result<Vec<std::path::PathBuf>> {
    #[cfg(feature = "hip")]
    {
        Ok(pemulih_gambar_hip::load_hip_libraries(
            directories,
            include_hipfft,
        )?)
    }
    #[cfg(not(feature = "hip"))]
    {
        let _ = (directories, include_hipfft);
        Err(InferError::InvalidArgument(
            "This build of pemulih-gambar has no HIP backend; rebuild with the `hip` feature"
                .into(),
        ))
    }
}

#[cfg(feature = "hip")]
pub fn hip_adapters() -> Result<Vec<HipAdapter>> {
    pemulih_gambar_hip::enumerate_devices()
        .map_err(|error| InferError::InvalidArgument(error.to_string()))
}

#[cfg(feature = "hip")]
pub fn hip_device_vram_info(device_id: i32) -> Result<HipVramInfo> {
    let device = pemulih_gambar_hip::Device::open(device_id)
        .map_err(|error| InferError::InvalidArgument(error.to_string()))?;
    pemulih_gambar_hip::device_vram_info(device)
        .map_err(|error| InferError::InvalidArgument(error.to_string()))
}
pub use session::{
    Backend, CacheStatus, InferenceSession, MemoryInfo, SessionInfo, SessionOptions,
};
