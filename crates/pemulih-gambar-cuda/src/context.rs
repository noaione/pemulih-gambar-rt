use std::ffi::{CStr, CString, c_int, c_void};
use std::ptr;

use pemulih_gambar_common::Digest;
use pemulih_gambar_common::plan_cache::PLAN_FORMAT_VERSION;
use sha2::{Digest as Sha2Digest, Sha256};

use crate::cudnn_graph::cudnn_version;
use crate::error::{CudaError, Result};
use crate::loader::CudaRuntime;
use crate::sys::cuda::*;

#[derive(Debug, Clone, Copy)]
pub struct KernelImage {
    pub capability: i32,
    /// The cubin or PTX as a zlib stream; see `build.rs`.
    pub data: &'static [u8],
}

impl KernelImage {
    pub fn decompress(&self) -> Result<Vec<u8>> {
        miniz_oxide::inflate::decompress_to_vec_zlib(self.data)
            .map_err(|e| CudaError::Load(format!("Could not decompress the CUDA kernels: {e}")))
    }
}

pub fn check_cuda(status: CUresult, operation: &'static str) -> Result<()> {
    if status == CUDA_SUCCESS {
        return Ok(());
    }
    if status == CUDA_ERROR_OUT_OF_MEMORY {
        return Err(CudaError::OutOfMemory { operation });
    }
    let detail = CudaRuntime::driver()
        .ok()
        .and_then(|api| {
            let mut msg: *const std::ffi::c_char = ptr::null();
            let rc = unsafe { (api.cu_get_error_string)(status, &mut msg) };
            if rc == CUDA_SUCCESS && !msg.is_null() {
                Some(
                    unsafe { CStr::from_ptr(msg) }
                        .to_string_lossy()
                        .into_owned(),
                )
            } else {
                None
            }
        })
        .unwrap_or_else(|| format!("CUDA error {status}"));
    Err(CudaError::Driver {
        operation,
        code: status,
        detail,
    })
}

pub fn drain_failure(stream: CUstream) -> Option<String> {
    let api = CudaRuntime::driver().ok()?;
    let status = unsafe { (api.cu_stream_synchronize)(stream) };
    if status == CUDA_SUCCESS {
        None
    } else {
        Some(format!(
            "Stream synchronize failed after an earlier error (CUDA status {status}); the batch may still be in flight"
        ))
    }
}

/// Pushes a CUDA context on construction if not already current, and pops it on drop.
pub struct ContextScope {
    pushed: bool,
}

impl ContextScope {
    pub fn push(context: CUcontext) -> Result<Self> {
        let api = CudaRuntime::driver()?;
        let mut current: CUcontext = CUcontext::NULL;
        check_cuda(
            unsafe { (api.cu_ctx_get_current)(&mut current) },
            "cuCtxGetCurrent",
        )?;
        if current != context {
            check_cuda(
                unsafe { (api.cu_ctx_push_current)(context) },
                "cuCtxPushCurrent",
            )?;
            Ok(Self { pushed: true })
        } else {
            Ok(Self { pushed: false })
        }
    }
}

impl Drop for ContextScope {
    fn drop(&mut self) {
        if self.pushed
            && let Ok(api) = CudaRuntime::driver()
        {
            let mut previous: CUcontext = CUcontext::NULL;
            unsafe {
                (api.cu_ctx_pop_current)(&mut previous);
            }
        }
    }
}

/// Retained primary CUDA context for a device; released automatically on drop.
pub struct PrimaryContext {
    pub device: CUdevice,
    pub context: CUcontext,
}

impl PrimaryContext {
    pub fn retain(device_index: i32) -> Result<Self> {
        let api = CudaRuntime::driver()?;
        check_cuda(unsafe { (api.cu_init)(0) }, "cuInit")?;
        let mut device: CUdevice = 0;
        check_cuda(
            unsafe { (api.cu_device_get)(&mut device, device_index) },
            "cuDeviceGet",
        )?;
        let mut context: CUcontext = CUcontext::NULL;
        check_cuda(
            unsafe { (api.cu_device_primary_ctx_retain)(&mut context, device) },
            "cuDevicePrimaryCtxRetain",
        )?;
        Ok(Self { device, context })
    }

    pub fn scope(&self) -> Result<ContextScope> {
        ContextScope::push(self.context)
    }

    pub fn compute_capability(&self) -> Result<(i32, i32)> {
        let api = CudaRuntime::driver()?;
        let (mut major, mut minor) = (0i32, 0i32);
        check_cuda(
            unsafe {
                (api.cu_device_get_attribute)(
                    &mut major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    self.device,
                )
            },
            "CUDA capability",
        )?;
        check_cuda(
            unsafe {
                (api.cu_device_get_attribute)(
                    &mut minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    self.device,
                )
            },
            "CUDA capability",
        )?;
        Ok((major, minor))
    }

    pub fn load_kernel_module(
        &self,
        cubins: &[KernelImage],
        ptxs: &'static [KernelImage],
    ) -> Result<(CudaModule, &'static KernelImage)> {
        let _scope = self.scope()?;
        let api = CudaRuntime::driver()?;
        let (major, minor) = self.compute_capability()?;
        let capability = 10 * major + minor;
        let ptx = ptxs
            .iter()
            .filter(|p| p.capability <= capability)
            .max_by_key(|p| p.capability)
            .ok_or_else(|| {
                let min_cap = ptxs.iter().map(|p| p.capability).min().unwrap_or(0);
                CudaError::Unsupported(format!(
                    "Kernel requires CUDA compute capability {}.{} or higher",
                    min_cap / 10,
                    min_cap % 10
                ))
            })?;

        let mut selected: Option<&'static KernelImage> = None;
        for cubin in cubins {
            if cubin.capability / 10 == major
                && cubin.capability <= capability
                && selected.is_none_or(|prev| cubin.capability > prev.capability)
            {
                let static_cubin: &'static KernelImage = unsafe { &*(cubin as *const KernelImage) };
                selected = Some(static_cubin);
            }
        }
        let mut image = selected.unwrap_or(ptx);
        let mut module: CUmodule = CUmodule::NULL;
        let mut status =
            unsafe { (api.cu_module_load_data)(&mut module, image.decompress()?.as_ptr().cast()) };
        if status == CUDA_ERROR_NO_BINARY_FOR_GPU && !ptr::eq(image, ptx) {
            image = ptx;
            status = unsafe {
                (api.cu_module_load_data)(&mut module, image.decompress()?.as_ptr().cast())
            };
        }
        if ptr::eq(image, ptx)
            && (status == CUDA_ERROR_UNSUPPORTED_PTX_VERSION
                || status == CUDA_ERROR_JIT_COMPILER_NOT_FOUND)
        {
            check_cuda(
                status,
                "Could not JIT the PTX fallback; install a CUDA 13-capable NVIDIA driver with PTX JIT support",
            )?;
        }
        check_cuda(status, "Load pemulih-gambar CUDA kernels")?;
        Ok((
            CudaModule {
                context: self.context,
                module,
            },
            image,
        ))
    }
}

impl Drop for PrimaryContext {
    fn drop(&mut self) {
        if let Ok(api) = CudaRuntime::driver() {
            unsafe {
                (api.cu_device_primary_ctx_release)(self.device);
            }
        }
    }
}

pub struct CudaModule {
    context: CUcontext,
    module: CUmodule,
}

impl CudaModule {
    pub const fn raw(&self) -> CUmodule {
        self.module
    }

    pub fn function(&self, name: &str) -> Result<CUfunction> {
        module_function(self.module, name)
    }
}

/// Looks up kernel `name` in a loaded module.
pub fn module_function(module: CUmodule, name: &str) -> Result<CUfunction> {
    let api = CudaRuntime::driver()?;
    let cname = CString::new(name)
        .map_err(|_| CudaError::Unsupported(format!("Invalid kernel name: {name}")))?;
    let mut func: CUfunction = CUfunction::NULL;
    check_cuda(
        unsafe { (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) },
        "cuModuleGetFunction",
    )?;
    Ok(func)
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.module.is_null()
            && let Ok(api) = CudaRuntime::driver()
        {
            let _scope = ContextScope::push(self.context);
            unsafe {
                (api.cu_module_unload)(self.module);
            }
        }
    }
}

pub struct CudaStream {
    context: CUcontext,
    stream: CUstream,
}

impl CudaStream {
    pub fn new_non_blocking(context: CUcontext) -> Result<Self> {
        let _scope = ContextScope::push(context)?;
        let api = CudaRuntime::driver()?;
        let mut stream: CUstream = CUstream::NULL;
        check_cuda(
            unsafe { (api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        )?;
        Ok(Self { context, stream })
    }

    pub const fn raw(&self) -> CUstream {
        self.stream
    }

    pub fn synchronize(&self) -> Result<()> {
        let api = CudaRuntime::driver()?;
        check_cuda(
            unsafe { (api.cu_stream_synchronize)(self.stream) },
            "cuStreamSynchronize",
        )
    }

    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        let api = CudaRuntime::driver()?;
        check_cuda(
            unsafe { (api.cu_stream_wait_event)(self.stream, event.raw(), CU_EVENT_WAIT_DEFAULT) },
            "cuStreamWaitEvent",
        )
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.stream.is_null()
            && let Ok(api) = CudaRuntime::driver()
        {
            let _scope = ContextScope::push(self.context);
            unsafe {
                (api.cu_stream_destroy)(self.stream);
            }
        }
    }
}

pub struct CudaEvent {
    context: CUcontext,
    event: CUevent,
}

impl CudaEvent {
    pub fn new(context: CUcontext, disable_timing: bool) -> Result<Self> {
        let _scope = ContextScope::push(context)?;
        let api = CudaRuntime::driver()?;
        let mut event: CUevent = CUevent::NULL;
        let flags = if disable_timing {
            CU_EVENT_DISABLE_TIMING
        } else {
            CU_EVENT_DEFAULT
        };
        check_cuda(
            unsafe { (api.cu_event_create)(&mut event, flags) },
            "cuEventCreate",
        )?;
        Ok(Self { context, event })
    }

    pub const fn raw(&self) -> CUevent {
        self.event
    }

    pub fn record(&self, stream: CUstream) -> Result<()> {
        let api = CudaRuntime::driver()?;
        check_cuda(
            unsafe { (api.cu_event_record)(self.event, stream) },
            "cuEventRecord",
        )
    }

    pub fn synchronize(&self) -> Result<()> {
        let api = CudaRuntime::driver()?;
        check_cuda(
            unsafe { (api.cu_event_synchronize)(self.event) },
            "cuEventSynchronize",
        )
    }

    /// Makes work submitted to `stream` after this call wait for this event.
    pub fn wait_in(&self, stream: CUstream) -> Result<()> {
        let api = CudaRuntime::driver()?;
        check_cuda(
            unsafe { (api.cu_stream_wait_event)(stream, self.event, 0) },
            "cuStreamWaitEvent",
        )
    }

    pub fn elapsed_ms_since(&self, start: &CudaEvent) -> Result<f32> {
        let api = CudaRuntime::driver()?;
        let mut elapsed = 0.0f32;
        check_cuda(
            unsafe { (api.cu_event_elapsed_time)(&mut elapsed, start.event, self.event) },
            "cuEventElapsedTime",
        )?;
        Ok(elapsed)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.event.is_null()
            && let Ok(api) = CudaRuntime::driver()
        {
            let _scope = ContextScope::push(self.context);
            unsafe {
                (api.cu_event_destroy)(self.event);
            }
        }
    }
}

pub struct CudaGraphExec {
    context: CUcontext,
    executable: CUgraphExec,
}

impl CudaGraphExec {
    pub fn capture<F>(context: CUcontext, stream: CUstream, forward: F) -> Result<Self>
    where
        F: FnOnce() -> Result<()>,
    {
        let _scope = ContextScope::push(context)?;
        let api = CudaRuntime::driver()?;
        check_cuda(
            unsafe { (api.cu_stream_begin_capture)(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture",
        )?;
        if let Err(err) = forward() {
            let mut graph: CUgraph = CUgraph::NULL;
            unsafe {
                (api.cu_stream_end_capture)(stream, &mut graph);
                if !graph.is_null() {
                    (api.cu_graph_destroy)(graph);
                }
            }
            return Err(err);
        }
        let mut graph: CUgraph = CUgraph::NULL;
        check_cuda(
            unsafe { (api.cu_stream_end_capture)(stream, &mut graph) },
            "cuStreamEndCapture",
        )?;

        let mut executable: CUgraphExec = CUgraphExec::NULL;
        let build = (|| -> Result<()> {
            check_cuda(
                unsafe { (api.cu_graph_instantiate)(&mut executable, graph, 0) },
                "cuGraphInstantiate",
            )?;
            check_cuda(
                unsafe { (api.cu_graph_upload)(executable, stream) },
                "cuGraphUpload",
            )?;
            check_cuda(
                unsafe { (api.cu_stream_synchronize)(stream) },
                "cuStreamSynchronize",
            )?;
            Ok(())
        })();

        unsafe {
            if build.is_err() && !executable.is_null() {
                (api.cu_graph_exec_destroy)(executable);
            }
            if !graph.is_null() {
                let _ = (api.cu_graph_destroy)(graph);
            }
        }
        build?;
        Ok(Self {
            context,
            executable,
        })
    }

    pub fn launch(&self, stream: CUstream) -> Result<()> {
        let api = CudaRuntime::driver()?;
        check_cuda(
            unsafe { (api.cu_graph_launch)(self.executable, stream) },
            "cuGraphLaunch",
        )
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.executable.is_null()
            && let Ok(api) = CudaRuntime::driver()
        {
            let _scope = ContextScope::push(self.context);
            unsafe {
                (api.cu_graph_exec_destroy)(self.executable);
            }
        }
    }
}

pub fn set_func_max_dynamic_shared_size(function: CUfunction, bytes: usize) -> Result<()> {
    let api = CudaRuntime::driver()?;
    let value = c_int::try_from(bytes)
        .map_err(|_| CudaError::Unsupported(format!("Shared memory size overflow: {bytes}")))?;
    check_cuda(
        unsafe {
            (api.cu_func_set_attribute)(
                function,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                value,
            )
        },
        "cuFuncSetAttribute",
    )
}

pub fn func_num_regs(function: CUfunction) -> Result<i32> {
    let api = CudaRuntime::driver()?;
    let mut value: c_int = 0;
    check_cuda(
        unsafe { (api.cu_func_get_attribute)(&mut value, CU_FUNC_ATTRIBUTE_NUM_REGS, function) },
        "cuFuncGetAttribute",
    )?;
    Ok(value)
}

pub fn set_func_max_shared_carveout(function: CUfunction) -> Result<()> {
    let api = CudaRuntime::driver()?;
    check_cuda(
        unsafe {
            (api.cu_func_set_attribute)(
                function,
                CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                CU_SHAREDMEM_CARVEOUT_MAX_SHARED,
            )
        },
        "cuFuncSetAttribute",
    )
}

pub fn launch_kernel(
    function: CUfunction,
    stream: CUstream,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem_bytes: u32,
    params: &mut [*mut c_void],
) -> Result<()> {
    let api = CudaRuntime::driver()?;
    check_cuda(
        unsafe {
            (api.cu_launch_kernel)(
                function,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem_bytes,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        },
        "cuLaunchKernel",
    )
}

#[cfg(windows)]
#[link(name = "version")]
unsafe extern "system" {
    fn GetFileVersionInfoSizeW(filename: *const u16, handle: *mut u32) -> u32;
    fn GetFileVersionInfoW(filename: *const u16, handle: u32, len: u32, data: *mut c_void) -> i32;
    fn VerQueryValueW(
        block: *const c_void,
        sub_block: *const u16,
        buffer: *mut *mut c_void,
        len: *mut u32,
    ) -> i32;
}

pub fn hash_driver_version(hasher: &mut Sha256) -> Result<()> {
    let api = CudaRuntime::driver()?;
    let mut driver_api = 0i32;
    check_cuda(
        unsafe { (api.cu_driver_get_version)(&mut driver_api) },
        "Could not query the CUDA driver version",
    )?;
    hasher.update(driver_api.to_le_bytes());

    #[cfg(windows)]
    {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
        let name: Vec<u16> = "nvcuda.dll\0".encode_utf16().collect();
        let module = unsafe { GetModuleHandleW(name.as_ptr()) };
        if module.is_null() {
            return Err(CudaError::Load(
                "Could not identify the loaded CUDA driver".into(),
            ));
        }
        const PATH_CAPACITY: u32 = 32768;
        let mut path = vec![0u16; PATH_CAPACITY as usize];
        let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), PATH_CAPACITY) };
        if len == 0 || (len as usize) >= path.len() {
            return Err(CudaError::Load(
                "Could not identify the loaded CUDA driver".into(),
            ));
        }
        let mut unused = 0u32;
        let size = unsafe { GetFileVersionInfoSizeW(path.as_ptr(), &mut unused) };
        if size == 0 {
            return Err(CudaError::Load(
                "Could not read the CUDA driver file version".into(),
            ));
        }
        let mut buf = vec![0u8; size as usize];
        if unsafe { GetFileVersionInfoW(path.as_ptr(), 0, size, buf.as_mut_ptr().cast()) } == 0 {
            return Err(CudaError::Load(
                "Could not read the CUDA driver file version".into(),
            ));
        }
        let root: Vec<u16> = "\\\0".encode_utf16().collect();
        let mut value: *mut c_void = ptr::null_mut();
        let mut bytes = 0u32;
        if unsafe { VerQueryValueW(buf.as_ptr().cast(), root.as_ptr(), &mut value, &mut bytes) }
            == 0
            || (bytes as usize) < 16
        {
            return Err(CudaError::Load(
                "Could not read the CUDA driver file version".into(),
            ));
        }
        // VS_FIXEDFILEINFO: dwFileVersionMS at offset 8, dwFileVersionLS at offset 12.
        let fixed = unsafe { std::slice::from_raw_parts(value as *const u32, 4) };
        hasher.update(fixed[2].to_le_bytes());
        hasher.update(fixed[3].to_le_bytes());
    }

    #[cfg(not(windows))]
    {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        use std::time::UNIX_EPOCH;
        let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
        let fn_ptr = api.cu_driver_get_version as *const c_void;
        if unsafe { libc::dladdr(fn_ptr, &mut info) } == 0 || info.dli_fname.is_null() {
            return Err(CudaError::Load(
                "Could not identify the loaded CUDA driver".into(),
            ));
        }
        let cstr = unsafe { CStr::from_ptr(info.dli_fname) };
        let path = std::fs::canonicalize(OsStr::from_bytes(cstr.to_bytes()))
            .map_err(|e| CudaError::Load(format!("Could not canonicalize driver path: {e}")))?;
        hasher.update(path.as_os_str().as_bytes());
        let meta = std::fs::metadata(&path)
            .map_err(|e| CudaError::Load(format!("Could not stat driver path: {e}")))?;
        hasher.update((meta.len() as u64).to_le_bytes());
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .and_then(|d| i64::try_from(d.as_nanos()).ok())
            .unwrap_or(0);
        hasher.update(mtime.to_le_bytes());
    }

    Ok(())
}

pub fn hash_plan_environment(
    family: u32,
    schema: u32,
    model_digest: &Digest,
    image: &KernelImage,
    device: CUdevice,
) -> Result<Digest> {
    let _api = CudaRuntime::driver()?;
    let _cudnn = CudaRuntime::cudnn()?;
    let mut hasher = Sha256::new();
    hasher.update(PLAN_FORMAT_VERSION.to_le_bytes());
    hasher.update(family.to_le_bytes());
    hasher.update(schema.to_le_bytes());
    hasher.update(std::mem::size_of::<usize>().to_le_bytes());
    hasher.update(model_digest);
    hasher.update(image.data);
    hasher.update(device_uuid(device)?.bytes);
    hash_driver_version(&mut hasher)?;
    hasher.update(cudnn_version()?.to_le_bytes());
    Ok(hasher.finalize().into())
}

/// The device's UUID, stable across driver reloads and device renumbering.
pub fn device_uuid(device: CUdevice) -> Result<CUuuid> {
    let api = CudaRuntime::driver()?;
    let mut uuid = CUuuid::default();
    check_cuda(
        unsafe { (api.cu_device_get_uuid)(&mut uuid, device) },
        "cuDeviceGetUuid",
    )?;
    Ok(uuid)
}

/// Incremental `.umplan` cache key: [`hash_plan_environment`] followed by
/// family-specific option bytes, all hashed with SHA-256.
pub struct PlanKeyBuilder(Sha256);

impl PlanKeyBuilder {
    pub fn new(
        family: u32,
        schema: u32,
        model_digest: &Digest,
        image: &KernelImage,
        device: CUdevice,
    ) -> Result<Self> {
        let base = hash_plan_environment(family, schema, model_digest, image, device)?;
        let mut hasher = Sha256::new();
        hasher.update(base);
        Ok(Self(hasher))
    }

    pub fn u32(mut self, value: u32) -> Self {
        self.0.update(value.to_le_bytes());
        self
    }

    pub fn u64(mut self, value: u64) -> Self {
        self.0.update(value.to_le_bytes());
        self
    }

    /// Hashes a flag as a little-endian `u32` 0 or 1.
    pub fn flag(self, value: bool) -> Self {
        self.u32(u32::from(value))
    }

    pub fn finish(self) -> Digest {
        self.0.finalize().into()
    }
}
