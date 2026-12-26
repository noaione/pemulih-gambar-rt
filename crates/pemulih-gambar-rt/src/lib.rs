pub mod error;
pub mod kernel;
pub mod kernels;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_tiler;
mod providers;
pub mod session;
pub mod tiler;
#[cfg(any(
    feature = "cuda",
    feature = "hip",
    feature = "vulkan",
    feature = "metal"
))]
mod tiling;
#[cfg(feature = "vulkan")]
mod vulkan_tiler;

pub use error::{InferError, Result};
pub use kernel::KernelSession;
pub use pemulih_gambar_common::{
    ModelFamily, ModelInfo, OverlapMethod, PageFormat, Precision, Shape, TileLayout,
    TilingConstraints, TilingOptions,
};
#[cfg(feature = "cuda")]
pub use pemulih_gambar_cuda::load_cuda_libraries;

/// Reports that CUDA library loading is unavailable in this build.
#[cfg(not(feature = "cuda"))]
pub fn load_cuda_libraries(_: &[&std::path::Path], _: bool) -> Result<Vec<std::path::PathBuf>> {
    Err(cuda_disabled())
}
#[cfg(feature = "hip")]
pub use pemulih_gambar_hip::{DeviceInfo as HipAdapter, VramInfo as HipVramInfo};
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use pemulih_gambar_metal::{DeviceInfo as MetalAdapter, VramInfo as MetalVramInfo};
#[cfg(feature = "vulkan")]
pub use pemulih_gambar_vulkan::{
    AdapterInfo as VulkanAdapter, VramInfo as VulkanVramInfo, enumerate_adapters as vulkan_adapters,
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

#[cfg(not(feature = "cuda"))]
fn cuda_disabled() -> InferError {
    InferError::InvalidArgument(
        "This build of pemulih-gambar has no CUDA backend; rebuild with the `cuda` feature".into(),
    )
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

#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn metal_adapters() -> Result<Vec<MetalAdapter>> {
    pemulih_gambar_metal::enumerate_devices().map_err(Into::into)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn metal_device_vram_info(device_id: i32) -> Result<MetalVramInfo> {
    pemulih_gambar_metal::device_vram_info(device_id).map_err(Into::into)
}

#[cfg(feature = "vulkan")]
pub fn vulkan_device_vram_info(device_id: i32) -> Result<VulkanVramInfo> {
    pemulih_gambar_vulkan::device_vram_info(device_id).map_err(error::vk_err)
}

pub use session::{
    Backend, CacheStatus, InferenceSession, MemoryInfo, SessionInfo, SessionOptions,
};
