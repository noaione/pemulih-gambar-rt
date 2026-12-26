#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan"))]
pub mod dat2;
#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan", feature = "metal"))]
pub mod esrgan;
#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan"))]
pub mod fdat;
#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan", feature = "metal"))]
pub mod figsr;
#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan", feature = "metal"))]
pub mod gaterv2;
#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan", feature = "metal"))]
pub mod gaterv3;
#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan", feature = "metal"))]
pub mod gfisrv2;
#[cfg(feature = "hip")]
pub(crate) mod hip_common;
#[cfg(feature = "hip")]
pub(crate) mod hip_page;
#[cfg(feature = "hip")]
pub(crate) mod hip_staging;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan", feature = "metal"))]
pub mod moesr;
#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan", feature = "metal"))]
pub mod mosr;
#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan", feature = "metal"))]
pub mod smosr;
#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan", feature = "metal"))]
pub mod span;
#[cfg(feature = "vulkan")]
mod vulkan;

#[cfg(feature = "cuda")]
use std::path::{Path, PathBuf};

#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan", feature = "metal"))]
use pemulih_gambar_common::ModelFamily;
use pemulih_gambar_common::ModelPackage;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::sys::cuda::CUstream;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::{
    DeviceBuffer, PrimaryContext, drain_failure, load_cuda_libraries, require_device_memory,
};

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::providers::BACKENDS;
use crate::session::{Backend, SessionOptions};

pub fn open_kernel(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    match options.backend {
        Backend::Hip => open_hip(package, options),
        Backend::Metal => open_metal(package, options),
        Backend::Vulkan => open_vulkan(package, options),
        Backend::Cuda => open_cuda(package, options),
        Backend::Auto => {
            let mut options = options.clone();
            let (kernel, _) = open_auto(|backend| {
                options.backend = backend;
                open_kernel(package, &options)
            })?;
            Ok(kernel)
        }
    }
}

pub(crate) fn open_auto<T>(
    mut open: impl FnMut(Backend) -> Result<T>,
) -> Result<(T, Option<String>)> {
    if let [(backend, _)] = BACKENDS {
        return open(*backend).map(|kernel| (kernel, None));
    }

    if BACKENDS.is_empty() {
        return Err(InferError::InvalidArgument(
            "This build of pemulih-gambar has no inference backends; rebuild with `cuda`, `hip`, `metal`, or `vulkan`".into(),
        ));
    }

    let mut failures = Vec::new();
    for &(backend, name) in BACKENDS {
        match open(backend) {
            Ok(kernel) => {
                let fallback = (!failures.is_empty()).then(|| failures.join("; "));
                return Ok((kernel, fallback));
            }
            Err(error) => failures.push(format!("{name}: {error}")),
        }
    }
    Err(InferError::InvalidArgument(format!(
        "No backend could open the model. {}",
        failures.join("; ")
    )))
}

#[cfg(feature = "cuda")]
fn open_cuda(package: &ModelPackage, options: &SessionOptions) -> Result<Box<dyn KernelSession>> {
    if pemulih_gambar_cuda::kernels::KERNELS_STUBBED {
        return Err(InferError::InvalidArgument(
            "CUDA kernels are stubbed in this build; CUDA backend is unavailable".into(),
        ));
    }
    if !options.dll_dirs.is_empty() {
        let dirs: Vec<&Path> = options.dll_dirs.iter().map(PathBuf::as_path).collect();
        load_cuda_libraries(&dirs, package.family.requires_cufft())?;
    }
    match package.family {
        ModelFamily::SMoSR => Ok(Box::new(smosr::SmosrSession::open(package, options)?)),
        ModelFamily::FiGSR => Ok(Box::new(figsr::FigsrSession::open(package, options)?)),
        ModelFamily::MoESR => Ok(Box::new(moesr::MoesrSession::open(package, options)?)),
        ModelFamily::MoSR => Ok(Box::new(mosr::MosrSession::open(package, options)?)),
        ModelFamily::ESRGAN => Ok(Box::new(esrgan::EsrganSession::open(package, options)?)),
        ModelFamily::GFISRv2 => Ok(Box::new(gfisrv2::Gfisrv2Session::open(package, options)?)),
        ModelFamily::GateRV2 => Ok(Box::new(gaterv2::Gaterv2Session::open(package, options)?)),
        ModelFamily::GateRV3 => Ok(Box::new(gaterv3::Gaterv3Session::open(package, options)?)),
        ModelFamily::DAT2 => Ok(Box::new(dat2::Dat2Session::open(package, options)?)),
        ModelFamily::SPAN => Ok(Box::new(span::SpanSession::open(package, options)?)),
        ModelFamily::FDAT => Ok(Box::new(fdat::FdatSession::open(package, options)?)),
    }
}

#[cfg(not(feature = "cuda"))]
fn open_cuda(_: &ModelPackage, _: &SessionOptions) -> Result<Box<dyn KernelSession>> {
    Err(crate::cuda_disabled())
}

#[cfg(feature = "hip")]
fn open_hip(package: &ModelPackage, options: &SessionOptions) -> Result<Box<dyn KernelSession>> {
    if pemulih_gambar_hip::KERNELS_STUBBED {
        return Err(InferError::InvalidArgument(
            "HIP kernels are stubbed in this build; HIP backend is unavailable".into(),
        ));
    }
    match package.family {
        ModelFamily::GateRV3 => gaterv3::hip::open(package, options),
        ModelFamily::SPAN => span::hip::open(package, options),
        ModelFamily::SMoSR => smosr::hip::open(package, options),
        ModelFamily::ESRGAN => esrgan::hip::open(package, options),
        ModelFamily::MoSR => mosr::hip::open(package, options),
        ModelFamily::MoESR => moesr::hip::open(package, options),
        ModelFamily::GateRV2 => gaterv2::hip::open(package, options),
        ModelFamily::FiGSR => figsr::hip::open(package, options),
        ModelFamily::FDAT => fdat::hip::open(package, options),
        ModelFamily::DAT2 => dat2::hip::open(package, options),
        ModelFamily::GFISRv2 => gfisrv2::hip::open(package, options),
    }
}

#[cfg(not(feature = "hip"))]
fn open_hip(_: &ModelPackage, _: &SessionOptions) -> Result<Box<dyn KernelSession>> {
    Err(InferError::InvalidArgument(
        "This build of pemulih-gambar has no HIP backend; rebuild with the `hip` feature".into(),
    ))
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn open_metal(package: &ModelPackage, options: &SessionOptions) -> Result<Box<dyn KernelSession>> {
    match package.family {
        ModelFamily::GateRV3 => gaterv3::metal::open(package, options),
        ModelFamily::SMoSR => smosr::metal::open(package, options),
        ModelFamily::FiGSR => figsr::metal::open(package, options),
        ModelFamily::SPAN => span::metal::open(package, options),
        ModelFamily::ESRGAN => esrgan::metal::open(package, options),
        ModelFamily::MoESR => moesr::metal::open(package, options),
        ModelFamily::MoSR => mosr::metal::open(package, options),
        ModelFamily::GateRV2 => gaterv2::metal::open(package, options),
        ModelFamily::GFISRv2 => gfisrv2::metal::open(package, options),
        other => Err(InferError::Unimplemented(match other {
            ModelFamily::DAT2 => "DAT2 Metal backend",
            ModelFamily::FDAT => "FDAT Metal backend",
            ModelFamily::GateRV3
            | ModelFamily::SMoSR
            | ModelFamily::FiGSR
            | ModelFamily::SPAN
            | ModelFamily::ESRGAN
            | ModelFamily::MoESR
            | ModelFamily::MoSR
            | ModelFamily::GateRV2
            | ModelFamily::GFISRv2 => unreachable!(),
        })),
    }
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn open_metal(_: &ModelPackage, _: &SessionOptions) -> Result<Box<dyn KernelSession>> {
    Err(InferError::InvalidArgument(
        "This build of pemulih-gambar has no Metal backend; rebuild on macOS with the `metal` feature".into(),
    ))
}

#[cfg(feature = "vulkan")]
fn open_vulkan(package: &ModelPackage, options: &SessionOptions) -> Result<Box<dyn KernelSession>> {
    match package.family {
        ModelFamily::GateRV3 => gaterv3::vulkan::open(package, options),
        ModelFamily::GateRV2 => gaterv2::vulkan::open(package, options),
        ModelFamily::SMoSR => smosr::vulkan::open(package, options),
        ModelFamily::FiGSR => figsr::vulkan::open(package, options),
        ModelFamily::MoESR => moesr::vulkan::open(package, options),
        ModelFamily::MoSR => mosr::vulkan::open(package, options),
        ModelFamily::ESRGAN => esrgan::vulkan::open(package, options),
        ModelFamily::GFISRv2 => gfisrv2::vulkan::open(package, options),
        ModelFamily::DAT2 => dat2::vulkan::open(package, options),
        ModelFamily::SPAN => span::vulkan::open(package, options),
        ModelFamily::FDAT => fdat::vulkan::open(package, options),
    }
}

#[cfg(not(feature = "vulkan"))]
fn open_vulkan(_: &ModelPackage, _: &SessionOptions) -> Result<Box<dyn KernelSession>> {
    Err(InferError::InvalidArgument(
        "This build of pemulih-gambar has no Vulkan backend; rebuild with the `vulkan` feature"
            .into(),
    ))
}

/// Spatial size and channel counts of one convolution in a kernel's forward pass.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConvDims {
    pub h: i32,
    pub w: i32,
    pub cin: usize,
    pub cout: usize,
}

/// Reads a 0/1 kernel option; `prefix` starts the error text, e.g. "MoSR option".
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal", test))]
pub(crate) fn flag_option(prefix: &str, name: &str, value: i64) -> Result<bool> {
    match value {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(InferError::InvalidArgument(format!(
            "{prefix} {name} must be 0 or 1"
        ))),
    }
}

/// Reads a MiB kernel option in `0..=max` and returns it in bytes.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn mib_option(prefix: &str, name: &str, value: i64, max: u64) -> Result<u64> {
    match u64::try_from(value) {
        Ok(mib) if mib <= max => Ok(mib << 20),
        _ => Err(InferError::InvalidArgument(format!(
            "{prefix} {name} must be between 0 and {max}"
        ))),
    }
}

/// Allocates whichever host-transfer staging buffers are still empty.
/// `labels` names the pair, the input, and the output for memory errors.
#[cfg(feature = "cuda")]
pub(crate) fn ensure_staging(
    primary: &PrimaryContext,
    input: &mut DeviceBuffer,
    output: &mut DeviceBuffer,
    bytes: (usize, usize),
    labels: [&'static str; 3],
) -> Result<()> {
    let (in_bytes, out_bytes) = bytes;
    let needed =
        if output.is_empty() { out_bytes } else { 0 } + if input.is_empty() { in_bytes } else { 0 };
    require_device_memory(needed, labels[0], primary.device)?;
    if output.is_empty() {
        *output = DeviceBuffer::alloc(primary.context, primary.device, out_bytes, labels[2])?;
    }
    if input.is_empty() {
        *input = DeviceBuffer::alloc(primary.context, primary.device, in_bytes, labels[1])?;
    }
    Ok(())
}

/// Passes `res` through; after a failure, drains `stream` and records an
/// asynchronous fault so the next call waits for the batch still in flight.
#[cfg(feature = "cuda")]
pub(crate) fn drain_on_failure(
    res: Result<()>,
    stream: CUstream,
    pending: &mut bool,
    warnings: &mut Vec<String>,
) -> Result<()> {
    if res.is_err()
        && let Some(failure) = drain_failure(stream)
    {
        *pending = true;
        warnings.push(failure);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_free_build_omits_provider_and_reports_disabled_loader() {
        assert!(!crate::get_providers().contains(&Backend::Cuda));
        assert_eq!(SessionOptions::default().backend, Backend::Auto);
        assert!(matches!(
            crate::load_cuda_libraries(&[], false),
            Err(InferError::InvalidArgument(message)) if message.contains("`cuda` feature")
        ));
    }

    #[cfg(not(any(feature = "cuda", feature = "hip", feature = "vulkan")))]
    #[test]
    fn auto_reports_a_build_without_backends() {
        let result = open_auto::<()>(|_| panic!("attempted to open a disabled backend"));
        assert!(matches!(
            result,
            Err(InferError::InvalidArgument(message)) if message.contains("no inference backends")
        ));
    }

    #[cfg(all(feature = "cuda", feature = "vulkan", not(target_os = "macos")))]
    #[test]
    fn auto_tries_available_backends_in_order() {
        let mut attempted = Vec::new();
        let (selected, fallback) = open_auto(|backend| {
            attempted.push(backend);
            match backend {
                Backend::Vulkan => Ok(backend),
                _ => Err(InferError::InvalidArgument("unavailable".into())),
            }
        })
        .unwrap();
        assert_eq!(selected, Backend::Vulkan);
        #[cfg(feature = "hip")]
        {
            assert_eq!(attempted, [Backend::Cuda, Backend::Hip, Backend::Vulkan]);
            assert_eq!(
                fallback.as_deref(),
                Some("CUDA: unavailable; HIP: unavailable")
            );
        }
        #[cfg(not(feature = "hip"))]
        {
            assert_eq!(attempted, [Backend::Cuda, Backend::Vulkan]);
            assert_eq!(fallback.as_deref(), Some("CUDA: unavailable"));
        }
    }

    #[test]
    fn option_helpers_validate_ranges() {
        assert!(flag_option("X option", "f", 1).unwrap());
        assert!(!flag_option("X option", "f", 0).unwrap());
        let err = flag_option("X option", "f", 2).unwrap_err().to_string();
        assert!(err.contains("X option f must be 0 or 1"), "{err}");
        assert_eq!(mib_option("X", "workspace_mib", 3, 4096).unwrap(), 3 << 20);
        assert!(mib_option("X", "workspace_mib", -1, 4096).is_err());
        let err = mib_option("X", "workspace_mib", 4097, 4096)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("X workspace_mib must be between 0 and 4096"),
            "{err}"
        );
    }

    /// `device_io` hands out graph buffers only for the exact prepared shape, and never
    /// prepares. Runs every package in `output/cuda-fp16-mixed/models`; cuDNN and other
    /// DLL folders come from `PEMULIH_TEST_DLL_DIRS` (`;`-separated).
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device and packages in output/cuda-fp16-mixed/models"]
    fn device_io_only_matches_the_prepared_shape() -> Result<()> {
        use pemulih_gambar_common::Shape;

        let root =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../output/cuda-fp16-mixed/models");
        let dll_dirs: Vec<PathBuf> = std::env::var("PEMULIH_TEST_DLL_DIRS")
            .map(|v| v.split(';').map(PathBuf::from).collect())
            .unwrap_or_default();
        let mut checked = Vec::new();
        for entry in
            std::fs::read_dir(&root).map_err(|e| InferError::InvalidArgument(e.to_string()))?
        {
            let path = entry
                .map_err(|e| InferError::InvalidArgument(e.to_string()))?
                .path();
            if path.extension().is_none_or(|e| e != "ummodel") {
                continue;
            }
            let package = ModelPackage::open(&path)?;
            let options = SessionOptions {
                backend: Backend::Cuda,
                precision: pemulih_gambar_common::Precision::Fp16,
                dll_dirs: dll_dirs.clone(),
                ..Default::default()
            };
            let mut kernel = open_kernel(&package, &options)?;
            let (prepared, other) = (Shape::nchw(1, 3, 128, 128), Shape::nchw(2, 3, 128, 128));
            let name = path.display();
            assert_eq!(kernel.device_io(prepared)?, None, "{name}: unprepared");
            kernel.prepare_shape(prepared)?;
            let io = kernel.device_io(prepared)?;
            assert!(
                io.is_some_and(|(i, o)| i != 0 && o != 0),
                "{name}: prepared"
            );
            assert_eq!(kernel.device_io(other)?, None, "{name}: other shape");
            assert_eq!(
                kernel.device_io(prepared)?,
                io,
                "{name}: unchanged after query"
            );
            if kernel.model_info().kernel == "gaterv3" {
                // Runs padded to 128 through the pad/crop kernels, so not the graph's buffers.
                let padded = Shape::nchw(1, 3, 120, 120);
                kernel.prepare_shape(padded)?;
                assert_eq!(kernel.device_io(padded)?, None, "{name}: padded shape");
            }
            let mut kernel = open_kernel(
                &package,
                &SessionOptions {
                    enable_cuda_graph: false,
                    ..options
                },
            )?;
            kernel.prepare_shape(prepared)?;
            assert_eq!(kernel.device_io(prepared)?, None, "{name}: no CUDA graph");
            checked.push(kernel.model_info().kernel);
        }
        assert!(!checked.is_empty(), "no packages in {}", root.display());
        println!("checked {checked:?}");
        Ok(())
    }
}
