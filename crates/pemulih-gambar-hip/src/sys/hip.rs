//! HIP runtime C ABI types, constants, and function table.
//!
//! Mirrors the layout of the CUDA sys module: the loader populates this table
//! once from libamdhip64 and all safe wrappers go through it.

use std::ffi::{c_char, c_void};

pub type Handle = *mut c_void;
pub type HipError = i32;
pub type HipDevice = i32;
pub type HipStream = Handle;
pub type HipEvent = Handle;
pub type HipModule = Handle;
pub type HipFunction = Handle;
pub type HipGraph = Handle;
pub type HipGraphExec = Handle;

pub const HIP_SUCCESS: HipError = 0;
pub const HIP_ERROR_OUT_OF_MEMORY: HipError = 2;
pub const HIP_ERROR_NO_DEVICE: HipError = 100;

pub const HIP_STREAM_DEFAULT: u32 = 0;
pub const HIP_STREAM_NON_BLOCKING: u32 = 1;
pub const HIP_EVENT_DEFAULT: u32 = 0;
pub const HIP_EVENT_DISABLE_TIMING: u32 = 2;
pub const HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;

pub const HIP_HOST_MALLOC_DEFAULT: u32 = 0;
pub const HIP_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: i32 = 2;

// Values from hipDeviceAttribute_t in hip_runtime_api.h.
pub const HIP_DEVICE_ATTRIBUTE_CLOCK_RATE: i32 = 5;
pub const HIP_DEVICE_ATTRIBUTE_INTEGRATED: i32 = 16;
pub const HIP_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: i32 = 19;
pub const HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 23;
pub const HIP_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR: i32 = 25;
pub const HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: i32 = 56;
pub const HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: i32 = 57;
pub const HIP_DEVICE_ATTRIBUTE_MEMORY_BUS_WIDTH: i32 = 59;
pub const HIP_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: i32 = 60;
pub const HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 61;
pub const HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 63;
pub const HIP_DEVICE_ATTRIBUTE_PCI_BUS_ID: i32 = 67;
pub const HIP_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: i32 = 68;
pub const HIP_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: i32 = 69;
pub const HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: i32 = 74;
pub const HIP_DEVICE_ATTRIBUTE_SHARED_MEMORY_PER_MULTIPROCESSOR: i32 = 76;
pub const HIP_DEVICE_ATTRIBUTE_WARP_SIZE: i32 = 87;

pub struct HipApi {
    pub hip_set_device: unsafe extern "C" fn(HipDevice) -> HipError,
    pub hip_get_device: unsafe extern "C" fn(*mut HipDevice) -> HipError,
    pub hip_get_device_count: unsafe extern "C" fn(*mut i32) -> HipError,
    pub hip_device_get_name: unsafe extern "C" fn(*mut c_char, i32, HipDevice) -> HipError,
    pub hip_device_get_attribute: unsafe extern "C" fn(*mut i32, i32, HipDevice) -> HipError,
    pub hip_device_total_mem: unsafe extern "C" fn(*mut usize, HipDevice) -> HipError,
    pub hip_driver_get_version: unsafe extern "C" fn(*mut i32) -> HipError,
    pub hip_runtime_get_version: unsafe extern "C" fn(*mut i32) -> HipError,
    pub hip_get_error_string: unsafe extern "C" fn(HipError) -> *const c_char,
    pub hip_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> HipError,
    pub hip_malloc: unsafe extern "C" fn(*mut Handle, usize) -> HipError,
    pub hip_free: unsafe extern "C" fn(Handle) -> HipError,
    pub hip_host_malloc: unsafe extern "C" fn(*mut Handle, usize, u32) -> HipError,
    pub hip_host_free: unsafe extern "C" fn(Handle) -> HipError,
    pub hip_memcpy: unsafe extern "C" fn(Handle, *const c_void, usize, i32) -> HipError,
    pub hip_memcpy_async:
        unsafe extern "C" fn(Handle, *const c_void, usize, i32, HipStream) -> HipError,
    pub hip_memset_async: unsafe extern "C" fn(Handle, i32, usize, HipStream) -> HipError,
    pub hip_memset_d8_async: unsafe extern "C" fn(Handle, u8, usize, HipStream) -> HipError,
    pub hip_memset_d16_async: unsafe extern "C" fn(Handle, u16, usize, HipStream) -> HipError,
    pub hip_memset_d32_async: unsafe extern "C" fn(Handle, i32, usize, HipStream) -> HipError,
    pub hip_stream_create_with_flags: unsafe extern "C" fn(*mut Handle, u32) -> HipError,
    pub hip_stream_destroy: unsafe extern "C" fn(Handle) -> HipError,
    pub hip_stream_synchronize: unsafe extern "C" fn(Handle) -> HipError,
    pub hip_stream_wait_event: unsafe extern "C" fn(HipStream, HipEvent, u32) -> HipError,
    pub hip_stream_begin_capture: unsafe extern "C" fn(Handle, i32) -> HipError,
    pub hip_stream_end_capture: unsafe extern "C" fn(Handle, *mut Handle) -> HipError,
    pub hip_event_create_with_flags: unsafe extern "C" fn(*mut Handle, u32) -> HipError,
    pub hip_event_destroy: unsafe extern "C" fn(Handle) -> HipError,
    pub hip_event_record: unsafe extern "C" fn(Handle, Handle) -> HipError,
    pub hip_event_synchronize: unsafe extern "C" fn(Handle) -> HipError,
    pub hip_event_elapsed_time: unsafe extern "C" fn(*mut f32, Handle, Handle) -> HipError,
    pub hip_graph_destroy: unsafe extern "C" fn(Handle) -> HipError,
    pub hip_graph_instantiate:
        unsafe extern "C" fn(*mut Handle, Handle, *mut Handle, *mut c_char, usize) -> HipError,
    pub hip_graph_exec_destroy: unsafe extern "C" fn(Handle) -> HipError,
    pub hip_graph_launch: unsafe extern "C" fn(Handle, Handle) -> HipError,
    pub hip_graph_upload: unsafe extern "C" fn(Handle, Handle) -> HipError,
    pub hip_module_load_data: unsafe extern "C" fn(*mut Handle, *const c_void) -> HipError,
    pub hip_module_unload: unsafe extern "C" fn(Handle) -> HipError,
    pub hip_module_get_function:
        unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> HipError,
    pub hip_module_launch_kernel: unsafe extern "C" fn(
        Handle,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        Handle,
        *mut Handle,
        *mut Handle,
    ) -> HipError,
    pub hip_func_get_attribute: unsafe extern "C" fn(*mut i32, i32, Handle) -> HipError,
    pub hip_func_set_attribute: unsafe extern "C" fn(Handle, i32, i32) -> HipError,
}
