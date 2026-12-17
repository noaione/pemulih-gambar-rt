//! Dynamically loads the HIP runtime and hipFFT libraries.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use libloading::Library;

use crate::error::{Error, Result};
use crate::sys::hip::HipApi;
use crate::sys::hipfft::HipfftApi;

static RUNTIME_API: OnceLock<(Library, HipApi)> = OnceLock::new();
static HIPFFT_API: OnceLock<(Library, HipfftApi)> = OnceLock::new();

unsafe fn sym<T: Copy>(library: &Library, name: &[u8]) -> Result<T> {
    // SAFETY: The caller supplies the exact C symbol name and matching type.
    let symbol: libloading::Symbol<'_, T> = unsafe { library.get(name) }.map_err(|error| {
        Error::Load(format!(
            "Missing HIP symbol {}: {error}",
            String::from_utf8_lossy(&name[..name.len().saturating_sub(1)])
        ))
    })?;
    Ok(*symbol)
}

fn open_library(path: &Path) -> Result<Library> {
    // SAFETY: Loading a shared runtime dependency is inherently unsafe; the
    // caller provided path is used deliberately.
    unsafe { Library::new(path) }.map_err(|error| {
        Error::Load(format!(
            "Could not load HIP runtime {}: {error}",
            path.display()
        ))
    })
}

fn load_runtime(library: &Library) -> Result<HipApi> {
    // SAFETY: All names and signatures match the HIP C runtime ABI.
    unsafe {
        Ok(HipApi {
            hip_set_device: sym(library, b"hipSetDevice\0")?,
            hip_get_device: sym(library, b"hipGetDevice\0")?,
            hip_get_device_count: sym(library, b"hipGetDeviceCount\0")?,
            hip_device_get_name: sym(library, b"hipDeviceGetName\0")?,
            hip_device_get_attribute: sym(library, b"hipDeviceGetAttribute\0")?,
            hip_device_total_mem: sym(library, b"hipDeviceTotalMem\0")?,
            hip_driver_get_version: sym(library, b"hipDriverGetVersion\0")?,
            hip_runtime_get_version: sym(library, b"hipRuntimeGetVersion\0")?,
            hip_get_error_string: sym(library, b"hipGetErrorString\0")?,
            hip_mem_get_info: sym(library, b"hipMemGetInfo\0")?,
            hip_malloc: sym(library, b"hipMalloc\0")?,
            hip_free: sym(library, b"hipFree\0")?,
            hip_host_malloc: sym(library, b"hipHostMalloc\0")?,
            hip_host_free: sym(library, b"hipHostFree\0")?,
            hip_memcpy: sym(library, b"hipMemcpy\0")?,
            hip_memcpy_async: sym(library, b"hipMemcpyAsync\0")?,
            hip_memset_async: sym(library, b"hipMemsetAsync\0")?,
            hip_memset_d8_async: sym(library, b"hipMemsetD8Async\0")?,
            hip_memset_d16_async: sym(library, b"hipMemsetD16Async\0")?,
            hip_memset_d32_async: sym(library, b"hipMemsetD32Async\0")?,
            hip_stream_create_with_flags: sym(library, b"hipStreamCreateWithFlags\0")?,
            hip_stream_destroy: sym(library, b"hipStreamDestroy\0")?,
            hip_stream_synchronize: sym(library, b"hipStreamSynchronize\0")?,
            hip_stream_wait_event: sym(library, b"hipStreamWaitEvent\0")?,
            hip_stream_begin_capture: sym(library, b"hipStreamBeginCapture\0")?,
            hip_stream_end_capture: sym(library, b"hipStreamEndCapture\0")?,
            hip_event_create_with_flags: sym(library, b"hipEventCreateWithFlags\0")?,
            hip_event_destroy: sym(library, b"hipEventDestroy\0")?,
            hip_event_record: sym(library, b"hipEventRecord\0")?,
            hip_event_synchronize: sym(library, b"hipEventSynchronize\0")?,
            hip_event_elapsed_time: sym(library, b"hipEventElapsedTime\0")?,
            hip_graph_destroy: sym(library, b"hipGraphDestroy\0")?,
            hip_graph_instantiate: sym(library, b"hipGraphInstantiate\0")?,
            hip_graph_exec_destroy: sym(library, b"hipGraphExecDestroy\0")?,
            hip_graph_launch: sym(library, b"hipGraphLaunch\0")?,
            hip_graph_upload: sym(library, b"hipGraphUpload\0")?,
            hip_module_load_data: sym(library, b"hipModuleLoadData\0")?,
            hip_module_unload: sym(library, b"hipModuleUnload\0")?,
            hip_module_get_function: sym(library, b"hipModuleGetFunction\0")?,
            hip_module_launch_kernel: sym(library, b"hipModuleLaunchKernel\0")?,
            hip_func_get_attribute: sym(library, b"hipFuncGetAttribute\0")?,
            hip_func_set_attribute: sym(library, b"hipFuncSetAttribute\0")?,
        })
    }
}

fn load_hipfft(library: &Library) -> Result<HipfftApi> {
    // SAFETY: All names and signatures match the hipFFT C ABI.
    unsafe {
        Ok(HipfftApi {
            create: sym(library, b"hipfftCreate\0")?,
            destroy: sym(library, b"hipfftDestroy\0")?,
            set_auto_allocation: sym(library, b"hipfftSetAutoAllocation\0")?,
            make_plan_many: sym(library, b"hipfftMakePlanMany\0")?,
            set_work_area: sym(library, b"hipfftSetWorkArea\0")?,
            set_stream: sym(library, b"hipfftSetStream\0")?,
            exec_r2c: sym(library, b"hipfftExecR2C\0")?,
            exec_c2r: sym(library, b"hipfftExecC2R\0")?,
        })
    }
}

fn runtime_candidates() -> Vec<PathBuf> {
    if let Some(path) = std::env::var_os("PGRT_HIP_LIBRARY") {
        return vec![PathBuf::from(path)];
    }
    let mut candidates = Vec::new();
    for var in ["ROCM_PATH", "HIP_PATH", "ROCM_HOME"] {
        if let Some(root) = std::env::var_os(var) {
            let lib = PathBuf::from(root).join("lib");
            candidates.push(lib.join("libamdhip64.so.7"));
            candidates.push(lib.join("libamdhip64.so"));
        }
    }
    candidates.push(PathBuf::from("libamdhip64.so.7"));
    candidates.push(PathBuf::from("libamdhip64.so"));
    candidates
}

fn hipfft_candidates() -> Vec<PathBuf> {
    if let Some(path) = std::env::var_os("PGRT_HIPFFT_LIBRARY") {
        return vec![PathBuf::from(path)];
    }
    let mut candidates = Vec::new();
    for var in ["ROCM_PATH", "HIP_PATH", "ROCM_HOME"] {
        if let Some(root) = std::env::var_os(var) {
            let lib = PathBuf::from(root).join("lib");
            candidates.push(lib.join("libhipfft.so.0"));
            candidates.push(lib.join("libhipfft.so"));
        }
    }
    candidates.push(PathBuf::from("libhipfft.so.0"));
    candidates.push(PathBuf::from("libhipfft.so"));
    candidates
}

/// Loader for the HIP runtime and hipFFT, matching the CUDA runtime facade.
pub struct HipRuntime;

impl HipRuntime {
    pub fn runtime() -> Result<&'static HipApi> {
        if let Some((_, api)) = RUNTIME_API.get() {
            return Ok(api);
        }
        let candidates = runtime_candidates();
        let mut failures = Vec::new();
        for path in candidates {
            match open_library(&path) {
                Ok(library) => match load_runtime(&library) {
                    Ok(api) => {
                        let _ = RUNTIME_API.set((library, api));
                        return RUNTIME_API
                            .get()
                            .map(|(_, api)| api)
                            .ok_or_else(|| Error::Load("HIP runtime table missing".into()));
                    }
                    Err(error) => failures.push(format!("{}: {error}", path.display())),
                },
                Err(error) => failures.push(error.to_string()),
            }
        }
        Err(Error::Load(format!(
            "Could not load HIP runtime ({})",
            failures.join("; ")
        )))
    }

    pub fn hipfft() -> Result<&'static HipfftApi> {
        if let Some((_, api)) = HIPFFT_API.get() {
            return Ok(api);
        }
        let candidates = hipfft_candidates();
        let mut failures = Vec::new();
        for path in candidates {
            match open_library(&path) {
                Ok(library) => match load_hipfft(&library) {
                    Ok(api) => {
                        let _ = HIPFFT_API.set((library, api));
                        return HIPFFT_API
                            .get()
                            .map(|(_, api)| api)
                            .ok_or_else(|| Error::Load("hipFFT table missing".into()));
                    }
                    Err(error) => failures.push(format!("{}: {error}", path.display())),
                },
                Err(error) => failures.push(format!("{}: {error}", path.display())),
            }
        }
        Err(Error::Load(format!(
            "Could not load hipFFT ({})",
            failures.join("; ")
        )))
    }
}
