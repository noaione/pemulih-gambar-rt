use std::ffi::{c_char, c_int, c_ulonglong, c_void};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvmlMemory {
    pub total: c_ulonglong,
    pub free: c_ulonglong,
    pub used: c_ulonglong,
}

pub struct NvmlApi {
    pub init_v2: unsafe extern "C" fn() -> c_int,
    pub handle_by_uuid: unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int,
    pub memory_info: unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int,
}
