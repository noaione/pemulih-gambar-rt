use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::{Backend, InferError, Result};

pub(crate) const BACKENDS: &[(Backend, &str)] = &[
    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    (Backend::Cuda, "CUDA"),
    #[cfg(all(feature = "hip", not(target_os = "macos")))]
    (Backend::Hip, "HIP"),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    (Backend::Metal, "Metal"),
    #[cfg(feature = "vulkan")]
    (Backend::Vulkan, "Vulkan"),
];

/// Backends enabled in this build, in automatic selection order.
pub fn get_providers() -> Vec<Backend> {
    BACKENDS.iter().map(|&(backend, _)| backend).collect()
}

/// Backends with a working runtime and at least one usable device.
/// This probe does not load a model or check optional model-specific FFT libraries.
pub fn available_providers() -> Vec<Backend> {
    get_providers()
        .into_iter()
        .filter(|backend| match backend {
            #[cfg(all(feature = "cuda", not(target_os = "macos")))]
            Backend::Cuda => cuda_available().unwrap_or(false),
            #[cfg(all(feature = "hip", not(target_os = "macos")))]
            Backend::Hip => pemulih_gambar_hip::has_supported_device().unwrap_or(false),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Backend::Metal => pemulih_gambar_metal::has_supported_device().unwrap_or(false),
            #[cfg(feature = "vulkan")]
            Backend::Vulkan => vulkan_available().unwrap_or(false),
            _ => false,
        })
        .collect()
}

/// Preloads inference libraries for each compiled backend. Searches supplied directories first.
/// The result maps library filenames to an error message, or `None` on success.
pub fn preload_dll_libraries(
    directories: &[&Path],
) -> Result<BTreeMap<&'static str, Option<String>>> {
    let paths = directories
        .iter()
        .map(|dir| {
            if !dir.is_dir() {
                return Err(InferError::InvalidArgument(format!(
                    "Library directory does not exist: {}",
                    dir.display()
                )));
            }
            Ok(std::path::absolute(dir)?)
        })
        .collect::<Result<Vec<PathBuf>>>()?;
    let _paths: Vec<_> = paths.iter().map(PathBuf::as_path).collect();
    #[allow(unused_mut)]
    let mut results = BTreeMap::new();
    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    results.extend(
        pemulih_gambar_cuda::CudaRuntime::preload(&_paths)
            .map(|(name, result)| (name, result.err().map(|error| error.to_string()))),
    );
    #[cfg(all(feature = "hip", not(target_os = "macos")))]
    results.extend(
        pemulih_gambar_hip::HipRuntime::preload(&_paths)
            .map(|(name, result)| (name, result.err().map(|error| error.to_string()))),
    );
    #[cfg(feature = "vulkan")]
    results.insert(
        pemulih_gambar_vulkan::LOADER_LIB,
        pemulih_gambar_vulkan::preload_loader(&_paths)
            .err()
            .map(|error| error.to_string()),
    );
    Ok(results)
}

#[cfg(all(feature = "cuda", not(target_os = "macos")))]
fn cuda_available() -> Result<bool> {
    use pemulih_gambar_cuda::{
        CublasLtHandleGuard, CudaRuntime, CudnnHandleGuard, PrimaryContext, check_cuda,
    };

    if pemulih_gambar_cuda::kernels::KERNELS_STUBBED {
        return Ok(false);
    }
    let (cubins, ptx) = pemulih_gambar_cuda::kernels::kernel_images(crate::ModelFamily::GateRV3);
    if !cubins.iter().chain(ptx).any(|image| !image.data.is_empty()) {
        return Ok(false);
    }
    let api = CudaRuntime::driver()?;
    let mut count = 0;
    // SAFETY: Initializes the driver and writes the device count to a live local.
    unsafe {
        check_cuda((api.cu_init)(0), "cuInit")?;
        check_cuda((api.cu_device_get_count)(&mut count), "cuDeviceGetCount")?;
    }
    if count == 0 {
        return Ok(false);
    }
    CudaRuntime::cublaslt()?;
    CudaRuntime::cudnn()?;
    let probe = |ordinal| -> Result<()> {
        let context = PrimaryContext::retain(ordinal)?;
        let _scope = context.scope()?;
        let _blas = CublasLtHandleGuard::create()?;
        let _dnn = CudnnHandleGuard::create()?;
        let _module = context.load_kernel_module(cubins, ptx)?;
        Ok(())
    };
    Ok((0..count).any(|ordinal| probe(ordinal).is_ok()))
}

#[cfg(feature = "vulkan")]
fn vulkan_available() -> pemulih_gambar_vulkan::Result<bool> {
    let mut index = 0;
    loop {
        let mut context = pemulih_gambar_vulkan::Context::open_instance()?;
        let Some(adapter) = context.adapters()?.into_iter().nth(index) else {
            return Ok(false);
        };
        if context.open_device(&adapter, false, false, false).is_ok() {
            return Ok(true);
        }
        index += 1;
    }
}
