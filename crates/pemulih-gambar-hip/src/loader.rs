//! Dynamically loads the HIP runtime and hipFFT libraries.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use libloading::Library;

use crate::error::{Error, Result};
use crate::sys::hip::HipApi;
use crate::sys::hipfft::HipfftApi;

struct Loaded<T> {
    path: PathBuf,
    _library: Library,
    api: T,
}

static RUNTIME_API: OnceLock<Loaded<HipApi>> = OnceLock::new();
static HIPFFT_API: OnceLock<Loaded<HipfftApi>> = OnceLock::new();
static LOAD_LOCK: Mutex<()> = Mutex::new(());

#[cfg(windows)]
const LIB_DIR: &str = "bin";
#[cfg(not(windows))]
const LIB_DIR: &str = "lib";

#[cfg(windows)]
const RUNTIME_NAMES: &[&str] = &["amdhip64_7.dll"];
#[cfg(not(windows))]
const RUNTIME_NAMES: &[&str] = &["libamdhip64.so.7", "libamdhip64.so"];

#[cfg(windows)]
const HIPFFT_NAMES: &[&str] = &["hipfft.dll"];
#[cfg(not(windows))]
const HIPFFT_NAMES: &[&str] = &["libhipfft.so.0", "libhipfft.so"];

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

fn open_library(path: &Path) -> std::result::Result<Library, String> {
    #[cfg(windows)]
    if path.components().count() > 1 || path.is_absolute() {
        use libloading::os::windows::{LOAD_WITH_ALTERED_SEARCH_PATH, Library as WindowsLibrary};

        // Resolve dependencies such as rocm_kpack.dll and rocfft.dll beside the SDK DLL.
        let path = std::path::absolute(path).map_err(|error| error.to_string())?;
        // SAFETY: The runtime path was chosen by the caller or the SDK search.
        return unsafe { WindowsLibrary::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH) }
            .map(Library::from)
            .map_err(|error| error.to_string());
    }
    // SAFETY: Load only the named runtime dependency from the configured search path.
    unsafe { Library::new(path) }.map_err(|error| error.to_string())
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

fn library_candidates(override_var: &str, names: &[&str]) -> Vec<PathBuf> {
    if let Some(path) = std::env::var_os(override_var) {
        return vec![PathBuf::from(path)];
    }
    let mut candidates = Vec::new();
    for var in ["ROCM_PATH", "HIP_PATH", "ROCM_HOME"] {
        if let Some(root) = std::env::var_os(var) {
            let lib = PathBuf::from(root).join(LIB_DIR);
            candidates.extend(names.iter().map(|name| lib.join(name)));
        }
    }
    candidates.extend(names.iter().map(PathBuf::from));
    candidates
}

fn directory_candidates(directories: &[&Path], names: &[&str]) -> Vec<PathBuf> {
    directories
        .iter()
        .flat_map(|dir| names.iter().map(|name| dir.join(name)))
        .collect()
}

fn find_library<T>(
    candidates: impl IntoIterator<Item = PathBuf>,
    name: &str,
    load: fn(&Library) -> Result<T>,
) -> Result<Loaded<T>> {
    let mut failures = Vec::new();
    for path in candidates {
        match open_library(&path).and_then(|library| {
            let api = load(&library).map_err(|error| error.to_string())?;
            Ok((library, api))
        }) {
            Ok((library, api)) => {
                return Ok(Loaded {
                    path,
                    _library: library,
                    api,
                });
            }
            Err(error) => failures.push(format!("{}: {error}", path.display())),
        }
    }
    Err(Error::Load(format!(
        "Could not load {name} ({})",
        failures.join("; ")
    )))
}

fn load_cached<T>(
    cache: &'static OnceLock<Loaded<T>>,
    load: impl FnOnce() -> Result<Loaded<T>>,
) -> Result<&'static T> {
    if let Some(loaded) = cache.get() {
        return Ok(&loaded.api);
    }
    let _guard = LOAD_LOCK
        .lock()
        .map_err(|_| Error::Load("HIP loader lock poisoned".into()))?;
    if let Some(loaded) = cache.get() {
        return Ok(&loaded.api);
    }
    let loaded = load()?;
    Ok(&cache.get_or_init(|| loaded).api)
}

/// Preload the HIP runtime and optionally hipFFT from directories in search order.
/// Returns the paths used by this process, including libraries already loaded.
pub fn load_hip_libraries(directories: &[&Path], include_hipfft: bool) -> Result<Vec<PathBuf>> {
    if crate::KERNELS_STUBBED {
        return Err(Error::Load(
            "HIP kernels are stubbed in this build; skipping library loading".into(),
        ));
    }
    if directories.is_empty() {
        return Err(Error::Load(
            "Supply at least one HIP library directory".into(),
        ));
    }
    for dir in directories {
        if !dir.is_dir() {
            return Err(Error::Load(format!(
                "HIP library directory does not exist: {}",
                dir.display()
            )));
        }
    }

    let _guard = LOAD_LOCK
        .lock()
        .map_err(|_| Error::Load("HIP loader lock poisoned".into()))?;
    let runtime = RUNTIME_API
        .get()
        .is_none()
        .then(|| {
            find_library(
                directory_candidates(directories, RUNTIME_NAMES),
                "HIP runtime",
                load_runtime,
            )
        })
        .transpose()?;
    let hipfft = (include_hipfft && HIPFFT_API.get().is_none())
        .then(|| {
            find_library(
                directory_candidates(directories, HIPFFT_NAMES),
                "hipFFT",
                load_hipfft,
            )
        })
        .transpose()?;

    // Publish the tables after every requested library has loaded successfully.
    if let Some(runtime) = runtime {
        let _ = RUNTIME_API.set(runtime);
    }
    if let Some(hipfft) = hipfft {
        let _ = HIPFFT_API.set(hipfft);
    }
    let mut paths = vec![RUNTIME_API.get().expect("loaded HIP runtime").path.clone()];
    if include_hipfft {
        paths.push(HIPFFT_API.get().expect("loaded hipFFT").path.clone());
    }
    Ok(paths)
}

/// Loader for the HIP runtime and hipFFT, matching the CUDA runtime facade.
pub struct HipRuntime;

impl HipRuntime {
    /// Attempts to load HIP and hipFFT and reports each result.
    pub fn preload(directories: &[&Path]) -> [(&'static str, Result<()>); 2] {
        if crate::KERNELS_STUBBED {
            let err = || {
                Err(Error::Load(
                    "HIP kernels are stubbed in this build; skipping library loading".into(),
                ))
            };
            return [(RUNTIME_NAMES[0], err()), (HIPFFT_NAMES[0], err())];
        }
        [
            (
                RUNTIME_NAMES[0],
                Self::runtime_from(directories).map(|_| ()),
            ),
            (HIPFFT_NAMES[0], Self::hipfft_from(directories).map(|_| ())),
        ]
    }

    pub fn runtime() -> Result<&'static HipApi> {
        Self::runtime_from(&[])
    }

    fn runtime_from(directories: &[&Path]) -> Result<&'static HipApi> {
        load_cached(&RUNTIME_API, || {
            let mut candidates = directory_candidates(directories, RUNTIME_NAMES);
            candidates.extend(library_candidates("PGRT_HIP_LIBRARY", RUNTIME_NAMES));
            find_library(candidates, "HIP runtime", load_runtime)
        })
    }

    pub fn hipfft() -> Result<&'static HipfftApi> {
        Self::hipfft_from(&[])
    }

    fn hipfft_from(directories: &[&Path]) -> Result<&'static HipfftApi> {
        Self::runtime_from(directories)?;
        load_cached(&HIPFFT_API, || {
            let mut candidates = directory_candidates(directories, HIPFFT_NAMES);
            candidates.extend(library_candidates("PGRT_HIPFFT_LIBRARY", HIPFFT_NAMES));
            find_library(candidates, "hipFFT", load_hipfft)
        })
    }
}
