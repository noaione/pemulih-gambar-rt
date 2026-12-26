//! Native Metal compute backend for Apple Silicon.
//!
//! Uses `objc2-metal` on macOS and compiles as a dependency-free stub on other targets.

use thiserror::Error;

#[cfg(target_os = "macos")]
pub mod shaders {
    include!("../metallib/shaders.rs");
}

#[cfg(target_os = "macos")]
mod context;

#[cfg(target_os = "macos")]
pub use context::{Buffer, MetalContext};
#[cfg(target_os = "macos")]
pub use shaders::{METALLIB, MPP_METALLIB};
#[cfg(target_os = "macos")]
pub use objc2::rc::Retained;
#[cfg(target_os = "macos")]
pub use objc2::runtime::ProtocolObject;
#[cfg(target_os = "macos")]
pub use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLComputePipelineState,
};

#[derive(Debug, Error)]
pub enum MetalError {
    #[error("{0}")]
    Unsupported(String),
    #[error("{0}")]
    OutOfMemory(String),
    #[error("{0}")]
    Runtime(String),
}

pub type Result<T> = std::result::Result<T, MetalError>;

/// Matrix kernel execution strategy for capability selection and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KernelVariant {
    #[default]
    Auto,
    SimdGroup,
    TensorOps,
}

/// Free and total device memory budget in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VramInfo {
    pub free_bytes: u64,
    pub total_bytes: u64,
}

/// Capabilities and memory budgets reported for one Metal device.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub index: usize,
    pub device_name: String,
    pub apple_family: Option<u32>,
    pub supports_metal3: bool,
    pub supports_metal4: bool,
    pub has_unified_memory: bool,
    pub recommended_max_working_set_size: u64,
    pub current_allocated_size: u64,
    pub max_buffer_length: u64,
    pub max_threadgroup_memory_length: u64,
}

#[cfg(target_os = "macos")]
mod macos {
    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{MTLCopyAllDevices, MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily};

    use super::{DeviceInfo, MetalError, Result, VramInfo};

    fn all_devices() -> Retained<objc2_foundation::NSArray<ProtocolObject<dyn MTLDevice>>> {
        MTLCopyAllDevices()
    }

    fn apple_family(device: &ProtocolObject<dyn MTLDevice>) -> Option<u32> {
        const FAMILIES: &[(MTLGPUFamily, u32)] = &[
            (MTLGPUFamily::Apple10, 10),
            (MTLGPUFamily::Apple9, 9),
            (MTLGPUFamily::Apple8, 8),
            (MTLGPUFamily::Apple7, 7),
        ];
        FAMILIES
            .iter()
            .find_map(|&(family, version)| device.supportsFamily(family).then_some(version))
    }

    pub(crate) fn device_info(index: usize, device: &ProtocolObject<dyn MTLDevice>) -> DeviceInfo {
        DeviceInfo {
            index,
            device_name: device.name().to_string(),
            apple_family: apple_family(device),
            supports_metal3: device.supportsFamily(MTLGPUFamily::Metal3),
            supports_metal4: device.supportsFamily(MTLGPUFamily::Metal4),
            has_unified_memory: device.hasUnifiedMemory(),
            recommended_max_working_set_size: device.recommendedMaxWorkingSetSize(),
            current_allocated_size: device.currentAllocatedSize() as u64,
            max_buffer_length: device.maxBufferLength() as u64,
            max_threadgroup_memory_length: device.maxThreadgroupMemoryLength() as u64,
        }
    }

    pub fn device_vram_info(device_id: i32) -> Result<VramInfo> {
        autoreleasepool(|_| {
            let device = open_device(device_id)?;
            let total_bytes = device.recommendedMaxWorkingSetSize();
            let used_bytes = device.currentAllocatedSize() as u64;
            Ok(VramInfo {
                free_bytes: total_bytes.saturating_sub(used_bytes),
                total_bytes,
            })
        })
    }

    pub fn enumerate_devices() -> Result<Vec<DeviceInfo>> {
        autoreleasepool(|_| {
            let devices = all_devices();
            if devices.is_empty() {
                if let Some(default) = MTLCreateSystemDefaultDevice() {
                    return Ok(vec![device_info(0, &default)]);
                }
                return Ok(Vec::new());
            }
            Ok(devices
                .iter()
                .enumerate()
                .map(|(index, device)| device_info(index, &device))
                .collect())
        })
    }

    pub fn has_supported_device() -> Result<bool> {
        Ok(!enumerate_devices()?.is_empty())
    }

    pub fn open_device(device_id: i32) -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        let index = usize::try_from(device_id)
            .map_err(|_| MetalError::Unsupported(format!("Invalid Metal device_id: {device_id}")))?;
        autoreleasepool(|_| {
            let devices = all_devices();
            if let Some(device) = devices.iter().nth(index) {
                return Ok(device);
            }
            if index == 0
                && let Some(default) = MTLCreateSystemDefaultDevice()
            {
                return Ok(default);
            }
            Err(MetalError::Unsupported(format!(
                "Metal device_id {device_id} not found"
            )))
        })
    }
}

#[cfg(target_os = "macos")]
pub(crate) use macos::device_info;
#[cfg(target_os = "macos")]
pub use macos::{device_vram_info, enumerate_devices, has_supported_device, open_device};

#[cfg(not(target_os = "macos"))]
pub fn device_vram_info(_device_id: i32) -> Result<VramInfo> {
    Err(MetalError::Unsupported(
        "Metal is only available on macOS".into(),
    ))
}

#[cfg(not(target_os = "macos"))]
pub fn enumerate_devices() -> Result<Vec<DeviceInfo>> {
    Ok(Vec::new())
}

#[cfg(not(target_os = "macos"))]
pub fn has_supported_device() -> Result<bool> {
    Ok(false)
}
