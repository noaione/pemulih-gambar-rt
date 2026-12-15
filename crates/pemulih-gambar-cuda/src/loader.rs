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

static PRELOADED: Mutex<Vec<Library>> = Mutex::new(Vec::new());
static DRIVER_API: OnceLock<(Library, CudaDriverApi)> = OnceLock::new();
static CUBLASLT_API: OnceLock<(Library, CublasLtApi)> = OnceLock::new();
static CUDNN_API: OnceLock<(Library, CudnnApi)> = OnceLock::new();
static CUFFT_API: OnceLock<(Library, CufftApi)> = OnceLock::new();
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

fn load_named_or_preloaded(name: &str) -> Result<Library> {
    if let Some(lib) = try_open_already_loaded(name) {
        return Ok(lib);
    }
    open_library(name)
}

/// Explicitly preload cuBLASLt 13, cuDNN 9 (plus component engines with graph first), and optionally cuFFT 12
/// from the supplied directories without mutating `PATH` or `LD_LIBRARY_PATH`.
pub fn load_cuda_libraries(directories: &[&Path], include_cufft: bool) -> Result<Vec<PathBuf>> {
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

    let mut to_load = Vec::new();
    if let Some(cublas_dir) = cublaslt.parent()
        && let Ok(entries) = std::fs::read_dir(cublas_dir)
    {
        let mut optional: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && is_optional_cuda_component(p))
            .collect();
        optional.sort();
        to_load.extend(optional);
    }
    to_load.push(cublaslt);

    if let Some(cudnn_dir) = cudnn.parent()
        && let Ok(entries) = std::fs::read_dir(cudnn_dir)
    {
        let mut components: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && is_cudnn_component(p))
            .collect();
        components.sort();
        // cuDNN's engine libraries import the graph library, so load it first.
        components.sort_by_key(|p| {
            !p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains("graph"))
        });
        to_load.extend(components);
    }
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
    pub fn driver() -> Result<&'static CudaDriverApi> {
        if let Some((_, api)) = DRIVER_API.get() {
            return Ok(api);
        }
        let lib = load_named_or_preloaded(DRIVER_LIB)?;
        let api = unsafe {
            CudaDriverApi {
                cu_init: sym(&lib, b"cuInit\0")?,
                cu_driver_get_version: sym(&lib, b"cuDriverGetVersion\0")?,
                cu_get_error_string: sym(&lib, b"cuGetErrorString\0")?,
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
                cu_func_get_attribute: sym(&lib, b"cuFuncGetAttribute\0")?,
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
        Ok(&DRIVER_API.get_or_init(|| (lib, api)).1)
    }

    pub fn cublaslt() -> Result<&'static CublasLtApi> {
        if let Some((_, api)) = CUBLASLT_API.get() {
            return Ok(api);
        }
        let lib = load_named_or_preloaded(CUBLASLT_LIB)?;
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
        Ok(&CUBLASLT_API.get_or_init(|| (lib, api)).1)
    }

    pub fn cudnn() -> Result<&'static CudnnApi> {
        if let Some((_, api)) = CUDNN_API.get() {
            return Ok(api);
        }
        let lib = load_named_or_preloaded(CUDNN_LIB)?;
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
        Ok(&CUDNN_API.get_or_init(|| (lib, api)).1)
    }

    pub fn cufft() -> Result<&'static CufftApi> {
        if let Some((_, api)) = CUFFT_API.get() {
            return Ok(api);
        }
        let lib = load_named_or_preloaded(CUFFT_LIB).map_err(|_| {
            CudaError::Load(
                "This model requires cuFFT 12 (cufft64_12.dll or libcufft.so.12) on the library search path".into(),
            )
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
        Ok(&CUFFT_API.get_or_init(|| (lib, api)).1)
    }

    pub fn nvml() -> Option<&'static NvmlApi> {
        NVML_API
            .get_or_init(|| {
                let lib = load_named_or_preloaded(NVML_LIB).ok()?;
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
