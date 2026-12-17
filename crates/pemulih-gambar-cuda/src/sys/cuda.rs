use std::ffi::{c_char, c_int, c_uint, c_void};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
/// Declares `#[repr(transparent)]` wrappers for opaque driver handles so safe
/// APIs never take bare raw pointers.
#[macro_export]
macro_rules! opaque_handle {
    ($($(#[$meta:meta])* $name:ident),* $(,)?) => {$(
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name(pub *mut ::std::ffi::c_void);

        impl $name {
            pub const NULL: Self = Self(::std::ptr::null_mut());

            pub fn is_null(self) -> bool {
                self.0.is_null()
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::NULL
            }
        }

        // SAFETY: a handle is an opaque driver-side id, not a pointer Rust ever
        // dereferences. The CUDA driver accepts handles from any thread once the
        // owning context is current, so moving one to another thread is sound.
        unsafe impl Send for $name {}
    )*};
}

opaque_handle!(
    CUcontext,
    CUmodule,
    CUfunction,
    CUstream,
    CUevent,
    CUgraph,
    CUgraphExec
);

// SAFETY: contexts, loaded modules and their functions are immutable once
// created, and the driver synchronizes concurrent use of them internally.
// Streams, events, graphs and library handles stay `!Sync`: CUDA requires
// callers to serialize access to them.
unsafe impl Sync for CUcontext {}
unsafe impl Sync for CUmodule {}
unsafe impl Sync for CUfunction {}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CUuuid {
    pub bytes: [u8; 16],
}

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
pub const CUDA_ERROR_NO_BINARY_FOR_GPU: CUresult = 209;
pub const CUDA_ERROR_UNSUPPORTED_PTX_VERSION: CUresult = 222;
pub const CUDA_ERROR_JIT_COMPILER_NOT_FOUND: CUresult = 221;

pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 9;
pub const CU_SHAREDMEM_CARVEOUT_MAX_SHARED: c_int = 100;

pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DEFAULT: c_uint = 0;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub const CU_EVENT_WAIT_DEFAULT: c_uint = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;

pub struct CudaDriverApi {
    pub cu_init: unsafe extern "system" fn(c_uint) -> CUresult,
    pub cu_driver_get_version: unsafe extern "system" fn(*mut c_int) -> CUresult,
    pub cu_get_error_string: unsafe extern "system" fn(CUresult, *mut *const c_char) -> CUresult,
    pub cu_device_get_count: unsafe extern "system" fn(*mut c_int) -> CUresult,
    pub cu_device_get: unsafe extern "system" fn(*mut CUdevice, c_int) -> CUresult,
    pub cu_device_get_attribute: unsafe extern "system" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cu_device_get_uuid: unsafe extern "system" fn(*mut CUuuid, CUdevice) -> CUresult,
    pub cu_device_primary_ctx_retain:
        unsafe extern "system" fn(*mut CUcontext, CUdevice) -> CUresult,
    pub cu_device_primary_ctx_release: unsafe extern "system" fn(CUdevice) -> CUresult,
    pub cu_ctx_get_current: unsafe extern "system" fn(*mut CUcontext) -> CUresult,
    pub cu_ctx_push_current: unsafe extern "system" fn(CUcontext) -> CUresult,
    pub cu_ctx_pop_current: unsafe extern "system" fn(*mut CUcontext) -> CUresult,
    pub cu_ctx_get_device: unsafe extern "system" fn(*mut CUdevice) -> CUresult,
    pub cu_mem_get_info: unsafe extern "system" fn(*mut usize, *mut usize) -> CUresult,
    pub cu_mem_alloc: unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cu_mem_free: unsafe extern "system" fn(CUdeviceptr) -> CUresult,
    pub cu_mem_alloc_host: unsafe extern "system" fn(*mut *mut c_void, usize) -> CUresult,
    pub cu_mem_free_host: unsafe extern "system" fn(*mut c_void) -> CUresult,
    pub cu_memcpy_h_to_d: unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cu_memcpy_h_to_d_async:
        unsafe extern "system" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub cu_memcpy_d_to_h_async:
        unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cu_memcpy_d_to_d_async:
        unsafe extern "system" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cu_memset_d8_async: unsafe extern "system" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,
    pub cu_memset_d16_async:
        unsafe extern "system" fn(CUdeviceptr, u16, usize, CUstream) -> CUresult,
    pub cu_memset_d32_async:
        unsafe extern "system" fn(CUdeviceptr, u32, usize, CUstream) -> CUresult,
    pub cu_module_load_data: unsafe extern "system" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cu_module_unload: unsafe extern "system" fn(CUmodule) -> CUresult,
    pub cu_module_get_function:
        unsafe extern "system" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cu_func_get_attribute: unsafe extern "system" fn(*mut c_int, c_int, CUfunction) -> CUresult,
    pub cu_func_set_attribute: unsafe extern "system" fn(CUfunction, c_int, c_int) -> CUresult,
    pub cu_launch_kernel: unsafe extern "system" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cu_stream_create: unsafe extern "system" fn(*mut CUstream, c_uint) -> CUresult,
    pub cu_stream_destroy: unsafe extern "system" fn(CUstream) -> CUresult,
    pub cu_stream_synchronize: unsafe extern "system" fn(CUstream) -> CUresult,
    pub cu_stream_get_ctx: unsafe extern "system" fn(CUstream, *mut CUcontext) -> CUresult,
    pub cu_stream_wait_event: unsafe extern "system" fn(CUstream, CUevent, c_uint) -> CUresult,
    pub cu_stream_begin_capture: unsafe extern "system" fn(CUstream, c_uint) -> CUresult,
    pub cu_stream_end_capture: unsafe extern "system" fn(CUstream, *mut CUgraph) -> CUresult,
    pub cu_event_create: unsafe extern "system" fn(*mut CUevent, c_uint) -> CUresult,
    pub cu_event_destroy: unsafe extern "system" fn(CUevent) -> CUresult,
    pub cu_event_record: unsafe extern "system" fn(CUevent, CUstream) -> CUresult,
    pub cu_event_synchronize: unsafe extern "system" fn(CUevent) -> CUresult,
    pub cu_event_elapsed_time: unsafe extern "system" fn(*mut f32, CUevent, CUevent) -> CUresult,
    pub cu_graph_instantiate: unsafe extern "system" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    pub cu_graph_upload: unsafe extern "system" fn(CUgraphExec, CUstream) -> CUresult,
    pub cu_graph_launch: unsafe extern "system" fn(CUgraphExec, CUstream) -> CUresult,
    pub cu_graph_exec_destroy: unsafe extern "system" fn(CUgraphExec) -> CUresult,
    pub cu_graph_destroy: unsafe extern "system" fn(CUgraph) -> CUresult,
}
