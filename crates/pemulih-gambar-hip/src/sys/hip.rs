use std::ffi::{c_char, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

use libloading::Library;

use crate::{Error, Result};

pub(crate) type Handle = *mut c_void;

// The table mirrors the HIP C ABI. Handles are opaque pointers.
macro_rules! bind {
    ($( $name:ident: $symbol:ident($($arg:ty),* $(,)?) -> $ret:ty; )*) => {
        pub(crate) struct Api {
            $(pub(crate) $name: unsafe extern "C" fn($($arg),*) -> $ret,)*
            _library: Library,
        }

        impl Api {
            fn load(library: Library) -> Result<Self> {
                Ok(Self {
                    $($name: {
                        // SAFETY: The signature is the HIP C declaration, and the
                        // library is retained for the lifetime of the API table.
                        let symbol = unsafe { library.get(concat!(stringify!($symbol), "\0").as_bytes()) }
                            .map_err(|e| Error::Load(format!("Missing HIP symbol {}: {e}", stringify!($symbol))))?;
                        *symbol
                    },)*
                    _library: library,
                })
            }
        }
    };
}

bind! {
    set_device: hipSetDevice(i32) -> i32;
    error_string: hipGetErrorString(i32) -> *const c_char;
    mem_info: hipMemGetInfo(*mut usize, *mut usize) -> i32;
    malloc: hipMalloc(*mut Handle, usize) -> i32;
    free: hipFree(Handle) -> i32;
    host_malloc: hipHostMalloc(*mut Handle, usize, u32) -> i32;
    host_free: hipHostFree(Handle) -> i32;
    memcpy: hipMemcpy(Handle, *const c_void, usize, i32) -> i32;
    memcpy_async: hipMemcpyAsync(Handle, *const c_void, usize, i32, Handle) -> i32;
    memset_async: hipMemsetAsync(Handle, i32, usize, Handle) -> i32;
    stream_create: hipStreamCreateWithFlags(*mut Handle, u32) -> i32;
    stream_destroy: hipStreamDestroy(Handle) -> i32;
    stream_sync: hipStreamSynchronize(Handle) -> i32;
    begin_capture: hipStreamBeginCapture(Handle, i32) -> i32;
    end_capture: hipStreamEndCapture(Handle, *mut Handle) -> i32;
    graph_destroy: hipGraphDestroy(Handle) -> i32;
    graph_instantiate: hipGraphInstantiate(*mut Handle, Handle, *mut Handle, *mut c_char, usize) -> i32;
    exec_destroy: hipGraphExecDestroy(Handle) -> i32;
    graph_launch: hipGraphLaunch(Handle, Handle) -> i32;
    module_load: hipModuleLoadData(*mut Handle, *const c_void) -> i32;
    module_unload: hipModuleUnload(Handle) -> i32;
    module_function: hipModuleGetFunction(*mut Handle, Handle, *const c_char) -> i32;
    kernel_launch: hipModuleLaunchKernel(
        Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut Handle, *mut Handle,
    ) -> i32;
}

static API: OnceLock<Api> = OnceLock::new();

pub(crate) fn api() -> Result<&'static Api> {
    if let Some(api) = API.get() {
        return Ok(api);
    }
    let path = std::env::var_os("PGRT_HIP_LIBRARY")
        .map_or_else(|| PathBuf::from("libamdhip64.so.7"), PathBuf::from);
    // SAFETY: This is the HIP runtime dependency, with the path override provided by the caller.
    let library = unsafe { Library::new(&path) }.map_err(|err| {
        Error::Load(format!(
            "Could not load HIP runtime {}: {err}",
            path.display()
        ))
    })?;
    let api = Api::load(library)?;
    Ok(API.get_or_init(|| api))
}
