use pemulih_gambar_common::CommonError;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::CudaError;
#[cfg(feature = "vulkan")]
use pemulih_gambar_vulkan::VulkanError;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, InferError>;

#[derive(Debug, Error)]
pub enum InferError {
    #[error(transparent)]
    Common(#[from] CommonError),

    #[cfg(feature = "cuda")]
    #[error("{0}")]
    Cuda(CudaError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Out of memory: {0}")]
    OutOfMemory(String),

    #[error("Not yet implemented in Rust runtime: {0}")]
    Unimplemented(&'static str),

    #[error("{0}")]
    InvalidArgument(String),
}

/// Converts an integer to another integer type, failing instead of truncating
/// or wrapping. `what` names the value in the error, e.g. "GateRV3 tile width".
#[cfg(feature = "vulkan")]
pub(crate) fn vk_err(err: VulkanError) -> InferError {
    match err {
        VulkanError::OutOfMemory(message) => {
            InferError::OutOfMemory(format!("{message}; try a smaller tile or batch"))
        }
        other => InferError::InvalidArgument(other.to_string()),
    }
}

#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan", feature = "metal", test))]
pub(crate) fn narrow<T, U>(value: T, what: &str) -> Result<U>
where
    T: Copy + std::fmt::Display,
    U: TryFrom<T>,
{
    U::try_from(value)
        .map_err(|_| InferError::InvalidArgument(format!("{what} {value} is out of range")))
}

#[cfg(feature = "hip")]
impl From<pemulih_gambar_hip::Error> for InferError {
    fn from(err: pemulih_gambar_hip::Error) -> Self {
        if err.is_out_of_memory() {
            Self::OutOfMemory(err.to_string())
        } else {
            Self::InvalidArgument(err.to_string())
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl From<pemulih_gambar_metal::MetalError> for InferError {
    fn from(err: pemulih_gambar_metal::MetalError) -> Self {
        match err {
            pemulih_gambar_metal::MetalError::OutOfMemory(message) => Self::OutOfMemory(message),
            other => Self::InvalidArgument(other.to_string()),
        }
    }
}

#[cfg(feature = "cuda")]
impl From<CudaError> for InferError {
    fn from(err: CudaError) -> Self {
        match err {
            CudaError::OutOfMemory { operation } => Self::OutOfMemory(format!(
                "{operation}: out of memory; try a smaller tile or batch"
            )),
            other => Self::Cuda(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::narrow;

    #[test]
    fn narrow_rejects_out_of_range() {
        assert_eq!(narrow::<usize, i32>(7, "x").unwrap(), 7);
        assert!(narrow::<usize, i32>(1 << 31, "x").is_err());
        assert!(narrow::<i32, usize>(-1, "x").is_err());
        let err = narrow::<u64, u32>(1 << 32, "tile width").unwrap_err();
        assert_eq!(err.to_string(), "tile width 4294967296 is out of range");
    }
}
