use std::env;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use libloading::Library;

use crate::error::{CudaError, Result};
use crate::sys::cublaslt::CublasLtApi;
use crate::sys::cuda::CudaDriverApi;
use crate::sys::cudnn::CudnnApi;
use crate::sys::cufft::CufftApi;
use crate::sys::nvml::NvmlApi;

#[cfg(windows)]
pub const DRIVER_LIB: &str = "nvcuda.dll";
#[cfg(not(windows))]
pub const DRIVER_LIB: &str = "libcuda.so.1";

#[cfg(windows)]
pub const CUBLASLT_LIB: &str = "cublasLt64_13.dll";
#[cfg(not(windows))]
pub const CUBLASLT_LIB: &str = "libcublasLt.so.13";

#[cfg(windows)]
pub const CUDNN_LIB: &str = "cudnn64_9.dll";
#[cfg(not(windows))]
pub const CUDNN_LIB: &str = "libcudnn.so.9";

#[cfg(windows)]
pub const CUFFT_LIB: &str = "cufft64_12.dll";
#[cfg(not(windows))]
pub const CUFFT_LIB: &str = "libcufft.so.12";

#[cfg(windows)]
pub const NVML_LIB: &str = "nvml.dll";
#[cfg(not(windows))]
pub const NVML_LIB: &str = "libnvidia-ml.so.1";

#[cfg(windows)]
const CUDA_LIB_DIRS: &[&str] = &["bin/x64", "bin/x86_64", "bin"];
#[cfg(not(windows))]
const CUDA_LIB_DIRS: &[&str] = &["lib64", "lib"];
#[cfg(windows)]
const CUDNN_LIB_DIRS: &[&str] = &["bin", "bin/x64", "bin/x86_64"];
#[cfg(not(windows))]
const CUDNN_LIB_DIRS: &[&str] = &["lib", "lib64"];

static PRELOADED: Mutex<Vec<Library>> = Mutex::new(Vec::new());
type Loaded<T> = (Library, T, Vec<Library>);
static DRIVER_API: OnceLock<Loaded<CudaDriverApi>> = OnceLock::new();
static CUBLASLT_API: OnceLock<Loaded<CublasLtApi>> = OnceLock::new();
static CUDNN_API: OnceLock<Loaded<CudnnApi>> = OnceLock::new();
static CUFFT_API: OnceLock<Loaded<CufftApi>> = OnceLock::new();
static NVML_API: OnceLock<Option<(Library, NvmlApi)>> = OnceLock::new();

unsafe fn sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    let symbol: libloading::Symbol<'_, T> = unsafe { lib.get(name) }.map_err(|e| {
        CudaError::Load(format!(
            "Missing symbol {}: {e}",
            String::from_utf8_lossy(name)
        ))
    })?;
    Ok(*symbol)
}

fn open_library(name: &str) -> Result<Library> {
    unsafe { Library::new(name) }
        .map_err(|e| CudaError::Load(format!("Could not load CUDA dependency {name}: {e}")))
}

fn open_library_path(path: &Path) -> Result<Library> {
    #[cfg(windows)]
    let loaded = {
        const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
        let path = std::path::absolute(path).map_err(|error| {
            CudaError::Load(format!(
                "Could not resolve CUDA dependency {}: {error}",
                path.display()
            ))
        })?;
        unsafe {
            libloading::os::windows::Library::load_with_flags(
                path.as_os_str(),
                LOAD_WITH_ALTERED_SEARCH_PATH,
            )
        }
        .map(Library::from)
    };
    #[cfg(not(windows))]
    let loaded = unsafe { Library::new(path) };
    loaded.map_err(|e| {
        CudaError::Load(format!(
            "Could not load CUDA dependency {}: {e}",
            path.display()
        ))
    })
}

fn try_open_already_loaded(name: &str) -> Option<Library> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
        let wide: Vec<u16> = std::ffi::OsStr::new(name)
            .encode_wide()
            .chain([0])
            .collect();
        let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
        if !handle.is_null() {
            return unsafe { Library::new(name) }.ok();
        }
        None
    }
    #[cfg(not(windows))]
    {
        use std::ffi::CString;
        let cname = CString::new(name).ok()?;
        let handle = unsafe { libc::dlopen(cname.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
        if !handle.is_null() {
            unsafe { libc::dlclose(handle) };
            return unsafe { Library::new(name) }.ok();
        }
        None
    }
}

fn companion_paths(path: &Path, name: &str) -> Vec<PathBuf> {
    let predicate: fn(&Path) -> bool = match name {
        CUBLASLT_LIB => is_optional_cuda_component,
        CUDNN_LIB => is_cudnn_component,
        _ => return Vec::new(),
    };
    let Some(entries) = path.parent().and_then(|dir| std::fs::read_dir(dir).ok()) else {
        return Vec::new();
    };
    let mut paths: Vec<_> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && predicate(path))
        .collect();
    paths.sort();
    if name == CUDNN_LIB {
        // cuDNN engine libraries import the graph library.
        paths.sort_by_key(|path| {
            !path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.contains("graph"))
        });
    }
    paths
}

fn load_with_companions(path: &Path, name: &str) -> Result<(Library, Vec<Library>)> {
    let companions = companion_paths(path, name)
        .iter()
        .map(|path| open_library_path(path))
        .collect::<Result<Vec<_>>>()?;
    let library = open_library_path(path)?;
    Ok((library, companions))
}

fn load_from_search_path(name: &str, directories: &[&Path]) -> Result<(Library, Vec<Library>)> {
    if let Some(path) = directories
        .iter()
        .map(|dir| dir.join(name))
        .find(|path| path.is_file())
    {
        return load_with_companions(&path, name);
    }
    if let Some(library) = try_open_already_loaded(name) {
        return Ok((library, Vec::new()));
    }

    let mut failures = Vec::new();
    let (root_names, library_dirs): (&[&str], &[&str]) = if name == CUDNN_LIB {
        (
            &[
                "CUDNN_HOME",
                "CUDNN_ROOT",
                "CUDA_PATH",
                "CUDA_HOME",
                "CUDA_ROOT",
            ],
            CUDNN_LIB_DIRS,
        )
    } else {
        (&["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"], CUDA_LIB_DIRS)
    };
    let roots = root_names
        .iter()
        .filter_map(env::var_os)
        .filter(|root| !root.is_empty())
        .map(PathBuf::from);
    for root in roots {
        for dir in library_dirs {
            let path = root.join(dir).join(name);
            if path.is_file() {
                match load_with_companions(&path, name) {
                    Ok(loaded) => return Ok(loaded),
                    Err(error) => failures.push(error.to_string()),
                }
            }
        }
    }
    match open_library(name) {
        Ok(library) => Ok((library, Vec::new())),
        Err(error) if failures.is_empty() => Err(error),
        Err(error) => {
            failures.push(error.to_string());
            Err(CudaError::Load(failures.join("; ")))
        }
    }
}

/// Explicitly preload cuBLASLt 13, cuDNN 9 (plus component engines with graph first), and optionally cuFFT 12
/// from the supplied directories without mutating `PATH` or `LD_LIBRARY_PATH`.
pub fn load_cuda_libraries(directories: &[&Path], include_cufft: bool) -> Result<Vec<PathBuf>> {
    if crate::kernels::KERNELS_STUBBED {
        return Err(CudaError::Load(
            "CUDA kernels are stubbed in this build; skipping library loading".into(),
        ));
    }
    if directories.is_empty() {
        return Err(CudaError::Load(
            "Supply at least one directory containing cuBLASLt 13 or cuDNN 9".into(),
        ));
    }
    for dir in directories {
        if !dir.is_dir() {
            return Err(CudaError::Load(format!(
                "CUDA library directory does not exist: {}",
                dir.display()
            )));
        }
    }

    let find_in_dirs = |filename: &str| -> Result<PathBuf> {
        directories
            .iter()
            .map(|d| d.join(filename))
            .find(|p| p.is_file())
            .ok_or_else(|| {
                let searched = directories
                    .iter()
                    .map(|d| d.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                CudaError::Load(format!("{filename} was not found in {searched}"))
            })
    };

    let cublaslt = find_in_dirs(CUBLASLT_LIB)?;
    let cudnn = find_in_dirs(CUDNN_LIB)?;
    let cufft = if include_cufft {
        directories
            .iter()
            .map(|d| d.join(CUFFT_LIB))
            .find(|p| p.is_file())
    } else {
        None
    };

    let mut to_load = companion_paths(&cublaslt, CUBLASLT_LIB);
    to_load.push(cublaslt);
    to_load.extend(companion_paths(&cudnn, CUDNN_LIB));
    to_load.push(cudnn);
    if let Some(fft) = cufft {
        to_load.push(fft);
    }

    let mut guard = PRELOADED
        .lock()
        .map_err(|_| CudaError::Load("Loader lock poisoned".into()))?;
    let mut loaded_paths = Vec::with_capacity(to_load.len());
    for path in to_load {
        let lib = open_library_path(&path)?;
        guard.push(lib);
        loaded_paths.push(path);
    }
    Ok(loaded_paths)
}

fn is_optional_cuda_component(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    #[cfg(windows)]
    {
        matches!(name, "cublas64_13.dll" | "cudart64_13.dll")
            || name.starts_with("nvJitLink_13") && name.ends_with(".dll")
            || name.starts_with("nvrtc") && name.contains("64_13") && name.ends_with(".dll")
    }
    #[cfg(not(windows))]
    {
        matches!(
            name,
            "libcublas.so.13" | "libcudart.so.13" | "libnvJitLink.so.13"
        ) || name.starts_with("libnvrtc") && name.contains(".so.13")
    }
}

fn is_cudnn_component(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    #[cfg(windows)]
    {
        name.starts_with("cudnn_") && name.ends_with("64_9.dll")
    }
    #[cfg(not(windows))]
    {
        name.starts_with("libcudnn_") && name.ends_with(".so.9")
    }
}

/// Unified entry point for resolved CUDA Driver, cuBLASLt, cuDNN, cuFFT, and NVML APIs.
pub struct CudaRuntime;

impl CudaRuntime {
    /// Attempts each inference dependency independently and reports its name and result.
    pub fn preload(directories: &[&Path]) -> [(&'static str, Result<()>); 4] {
        if crate::kernels::KERNELS_STUBBED {
            let err = || {
                Err(CudaError::Load(
                    "CUDA kernels are stubbed in this build; skipping library loading".into(),
                ))
            };
            return [
                (DRIVER_LIB, err()),
                (CUBLASLT_LIB, err()),
                (CUDNN_LIB, err()),
                (CUFFT_LIB, err()),
            ];
        }
        [
            (DRIVER_LIB, Self::driver_from(directories).map(|_| ())),
            (CUBLASLT_LIB, Self::cublaslt_from(directories).map(|_| ())),
            (CUDNN_LIB, Self::cudnn_from(directories).map(|_| ())),
            (CUFFT_LIB, Self::cufft_from(directories).map(|_| ())),
        ]
    }

    pub fn driver() -> Result<&'static CudaDriverApi> {
        Self::driver_from(&[])
    }

    fn driver_from(directories: &[&Path]) -> Result<&'static CudaDriverApi> {
        if let Some((_, api, _)) = DRIVER_API.get() {
            return Ok(api);
        }
        let (lib, companions) = load_from_search_path(DRIVER_LIB, directories)?;
        let api = unsafe {
            CudaDriverApi {
                cu_init: sym(&lib, b"cuInit\0")?,
                cu_driver_get_version: sym(&lib, b"cuDriverGetVersion\0")?,
                cu_get_error_string: sym(&lib, b"cuGetErrorString\0")?,
                cu_device_get_count: sym(&lib, b"cuDeviceGetCount\0")?,
                cu_device_get: sym(&lib, b"cuDeviceGet\0")?,
                cu_device_get_attribute: sym(&lib, b"cuDeviceGetAttribute\0")?,
                cu_device_get_uuid: sym(&lib, b"cuDeviceGetUuid_v2\0")
                    .or_else(|_| sym(&lib, b"cuDeviceGetUuid\0"))?,
                cu_device_primary_ctx_retain: sym(&lib, b"cuDevicePrimaryCtxRetain\0")?,
                cu_device_primary_ctx_release: sym(&lib, b"cuDevicePrimaryCtxRelease_v2\0")
                    .or_else(|_| sym(&lib, b"cuDevicePrimaryCtxRelease\0"))?,
                cu_ctx_get_current: sym(&lib, b"cuCtxGetCurrent\0")?,
                cu_ctx_push_current: sym(&lib, b"cuCtxPushCurrent_v2\0")
                    .or_else(|_| sym(&lib, b"cuCtxPushCurrent\0"))?,
                cu_ctx_pop_current: sym(&lib, b"cuCtxPopCurrent_v2\0")
                    .or_else(|_| sym(&lib, b"cuCtxPopCurrent\0"))?,
                cu_ctx_get_device: sym(&lib, b"cuCtxGetDevice\0")?,
                cu_mem_get_info: sym(&lib, b"cuMemGetInfo_v2\0")
                    .or_else(|_| sym(&lib, b"cuMemGetInfo\0"))?,
                cu_mem_alloc: sym(&lib, b"cuMemAlloc_v2\0")
                    .or_else(|_| sym(&lib, b"cuMemAlloc\0"))?,
                cu_mem_free: sym(&lib, b"cuMemFree_v2\0").or_else(|_| sym(&lib, b"cuMemFree\0"))?,
                cu_mem_alloc_host: sym(&lib, b"cuMemAllocHost_v2\0")
                    .or_else(|_| sym(&lib, b"cuMemAllocHost\0"))?,
                cu_mem_free_host: sym(&lib, b"cuMemFreeHost\0")?,
                cu_memcpy_h_to_d: sym(&lib, b"cuMemcpyHtoD_v2\0")
                    .or_else(|_| sym(&lib, b"cuMemcpyHtoD\0"))?,
                cu_memcpy_h_to_d_async: sym(&lib, b"cuMemcpyHtoDAsync_v2\0")
                    .or_else(|_| sym(&lib, b"cuMemcpyHtoDAsync\0"))?,
                cu_memcpy_d_to_h_async: sym(&lib, b"cuMemcpyDtoHAsync_v2\0")
                    .or_else(|_| sym(&lib, b"cuMemcpyDtoHAsync\0"))?,
                cu_memcpy_d_to_d_async: sym(&lib, b"cuMemcpyDtoDAsync_v2\0")
                    .or_else(|_| sym(&lib, b"cuMemcpyDtoDAsync\0"))?,
                cu_memset_d8_async: sym(&lib, b"cuMemsetD8Async\0")?,
                cu_memset_d16_async: sym(&lib, b"cuMemsetD16Async\0")?,
                cu_memset_d32_async: sym(&lib, b"cuMemsetD32Async\0")?,
                cu_module_load_data: sym(&lib, b"cuModuleLoadData\0")?,
                cu_module_unload: sym(&lib, b"cuModuleUnload\0")?,
                cu_module_get_function: sym(&lib, b"cuModuleGetFunction\0")?,
                cu_func_set_attribute: sym(&lib, b"cuFuncSetAttribute\0")?,
                cu_launch_kernel: sym(&lib, b"cuLaunchKernel\0")?,
                cu_stream_create: sym(&lib, b"cuStreamCreate\0")?,
                cu_stream_destroy: sym(&lib, b"cuStreamDestroy_v2\0")
                    .or_else(|_| sym(&lib, b"cuStreamDestroy\0"))?,
                cu_stream_synchronize: sym(&lib, b"cuStreamSynchronize\0")?,
                cu_stream_get_ctx: sym(&lib, b"cuStreamGetCtx\0")?,
                cu_stream_wait_event: sym(&lib, b"cuStreamWaitEvent\0")?,
                cu_stream_begin_capture: sym(&lib, b"cuStreamBeginCapture_v2\0")
                    .or_else(|_| sym(&lib, b"cuStreamBeginCapture\0"))?,
                cu_stream_end_capture: sym(&lib, b"cuStreamEndCapture\0")?,
                cu_event_create: sym(&lib, b"cuEventCreate\0")?,
                cu_event_destroy: sym(&lib, b"cuEventDestroy_v2\0")
                    .or_else(|_| sym(&lib, b"cuEventDestroy\0"))?,
                cu_event_record: sym(&lib, b"cuEventRecord\0")?,
                cu_event_synchronize: sym(&lib, b"cuEventSynchronize\0")?,
                cu_event_elapsed_time: sym(&lib, b"cuEventElapsedTime_v2\0")
                    .or_else(|_| sym(&lib, b"cuEventElapsedTime\0"))?,
                cu_graph_instantiate: sym(&lib, b"cuGraphInstantiateWithFlags\0")?,
                cu_graph_upload: sym(&lib, b"cuGraphUpload\0")?,
                cu_graph_launch: sym(&lib, b"cuGraphLaunch\0")?,
                cu_graph_exec_destroy: sym(&lib, b"cuGraphExecDestroy\0")?,
                cu_graph_destroy: sym(&lib, b"cuGraphDestroy\0")?,
            }
        };
        Ok(&DRIVER_API.get_or_init(|| (lib, api, companions)).1)
    }

    pub fn cublaslt() -> Result<&'static CublasLtApi> {
        Self::cublaslt_from(&[])
    }

    fn cublaslt_from(directories: &[&Path]) -> Result<&'static CublasLtApi> {
        if let Some((_, api, _)) = CUBLASLT_API.get() {
            return Ok(api);
        }
        let (lib, companions) = load_from_search_path(CUBLASLT_LIB, directories)?;
        let api = unsafe {
            CublasLtApi {
                get_version: sym(&lib, b"cublasLtGetVersion\0")?,
                create: sym(&lib, b"cublasLtCreate\0")?,
                destroy: sym(&lib, b"cublasLtDestroy\0")?,
                matmul_desc_create: sym(&lib, b"cublasLtMatmulDescCreate\0")?,
                matmul_desc_destroy: sym(&lib, b"cublasLtMatmulDescDestroy\0")?,
                matmul_desc_set_attribute: sym(&lib, b"cublasLtMatmulDescSetAttribute\0")?,
                matrix_layout_create: sym(&lib, b"cublasLtMatrixLayoutCreate\0")?,
                matrix_layout_destroy: sym(&lib, b"cublasLtMatrixLayoutDestroy\0")?,
                matmul_preference_create: sym(&lib, b"cublasLtMatmulPreferenceCreate\0")?,
                matmul_preference_destroy: sym(&lib, b"cublasLtMatmulPreferenceDestroy\0")?,
                matmul_preference_set_attribute: sym(
                    &lib,
                    b"cublasLtMatmulPreferenceSetAttribute\0",
                )?,
                matmul_algo_get_heuristic: sym(&lib, b"cublasLtMatmulAlgoGetHeuristic\0")?,
                matmul_algo_check: sym(&lib, b"cublasLtMatmulAlgoCheck\0")?,
                matmul: sym(&lib, b"cublasLtMatmul\0")?,
            }
        };
        Ok(&CUBLASLT_API.get_or_init(|| (lib, api, companions)).1)
    }

    pub fn cudnn() -> Result<&'static CudnnApi> {
        Self::cudnn_from(&[])
    }

    fn cudnn_from(directories: &[&Path]) -> Result<&'static CudnnApi> {
        if let Some((_, api, _)) = CUDNN_API.get() {
            return Ok(api);
        }
        let (lib, companions) = load_from_search_path(CUDNN_LIB, directories)?;
        let api = unsafe {
            CudnnApi {
                get_version: sym(&lib, b"cudnnGetVersion\0")?,
                get_error_string: sym(&lib, b"cudnnGetErrorString\0")?,
                create: sym(&lib, b"cudnnCreate\0")?,
                destroy: sym(&lib, b"cudnnDestroy\0")?,
                set_stream: sym(&lib, b"cudnnSetStream\0")?,
                create_tensor_descriptor: sym(&lib, b"cudnnCreateTensorDescriptor\0")?,
                destroy_tensor_descriptor: sym(&lib, b"cudnnDestroyTensorDescriptor\0")?,
                set_tensor4d_descriptor: sym(&lib, b"cudnnSetTensor4dDescriptor\0")?,
                create_filter_descriptor: sym(&lib, b"cudnnCreateFilterDescriptor\0")?,
                destroy_filter_descriptor: sym(&lib, b"cudnnDestroyFilterDescriptor\0")?,
                set_filter4d_descriptor: sym(&lib, b"cudnnSetFilter4dDescriptor\0")?,
                create_convolution_descriptor: sym(&lib, b"cudnnCreateConvolutionDescriptor\0")?,
                destroy_convolution_descriptor: sym(&lib, b"cudnnDestroyConvolutionDescriptor\0")?,
                set_convolution2d_descriptor: sym(&lib, b"cudnnSetConvolution2dDescriptor\0")?,
                set_convolution_math_type: sym(&lib, b"cudnnSetConvolutionMathType\0")?,
                get_convolution_forward_algorithm_v7: sym(
                    &lib,
                    b"cudnnGetConvolutionForwardAlgorithm_v7\0",
                )?,
                get_convolution_forward_workspace_size: sym(
                    &lib,
                    b"cudnnGetConvolutionForwardWorkspaceSize\0",
                )?,
                convolution_forward: sym(&lib, b"cudnnConvolutionForward\0")?,
                backend_create_descriptor: sym(&lib, b"cudnnBackendCreateDescriptor\0")?,
                backend_destroy_descriptor: sym(&lib, b"cudnnBackendDestroyDescriptor\0")?,
                backend_set_attribute: sym(&lib, b"cudnnBackendSetAttribute\0")?,
                backend_get_attribute: sym(&lib, b"cudnnBackendGetAttribute\0")?,
                backend_finalize: sym(&lib, b"cudnnBackendFinalize\0")?,
                backend_execute: sym(&lib, b"cudnnBackendExecute\0")?,
            }
        };
        Ok(&CUDNN_API.get_or_init(|| (lib, api, companions)).1)
    }

    pub fn cufft() -> Result<&'static CufftApi> {
        Self::cufft_from(&[])
    }

    fn cufft_from(directories: &[&Path]) -> Result<&'static CufftApi> {
        if let Some((_, api, _)) = CUFFT_API.get() {
            return Ok(api);
        }
        let (lib, companions) = load_from_search_path(CUFFT_LIB, directories).map_err(|error| {
            if directories.is_empty() {
                CudaError::Load(format!(
                    "This model requires cuFFT 12 (cufft64_12.dll or libcufft.so.12): {error}"
                ))
            } else {
                error
            }
        })?;
        let api = unsafe {
            CufftApi {
                create: sym(&lib, b"cufftCreate\0")?,
                version: sym(&lib, b"cufftGetVersion\0")?,
                destroy: sym(&lib, b"cufftDestroy\0")?,
                set_auto_allocation: sym(&lib, b"cufftSetAutoAllocation\0")?,
                make_plan_many: sym(&lib, b"cufftMakePlanMany\0")?,
                estimate_many: sym(&lib, b"cufftEstimateMany\0")?,
                set_work_area: sym(&lib, b"cufftSetWorkArea\0")?,
                set_stream: sym(&lib, b"cufftSetStream\0")?,
                exec_r2c: sym(&lib, b"cufftExecR2C\0")?,
                exec_c2r: sym(&lib, b"cufftExecC2R\0")?,
            }
        };
        Ok(&CUFFT_API.get_or_init(|| (lib, api, companions)).1)
    }

    pub fn nvml() -> Option<&'static NvmlApi> {
        NVML_API
            .get_or_init(|| {
                let (lib, _) = load_from_search_path(NVML_LIB, &[]).ok()?;
                let api = unsafe {
                    NvmlApi {
                        init_v2: sym(&lib, b"nvmlInit_v2\0").ok()?,
                        handle_by_uuid: sym(&lib, b"nvmlDeviceGetHandleByUUID\0").ok()?,
                        memory_info: sym(&lib, b"nvmlDeviceGetMemoryInfo\0").ok()?,
                    }
                };
                if unsafe { (api.init_v2)() } != 0 {
                    return None;
                }
                Some((lib, api))
            })
            .as_ref()
            .map(|(_, api)| api)
    }
}
