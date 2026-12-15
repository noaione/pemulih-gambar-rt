use std::ffi::{c_int, c_void};

use crate::sys::cuda::CUstream;

pub type CufftHandle = c_int;
pub type CufftResult = c_int;

pub const CUFFT_SUCCESS: CufftResult = 0;
pub const CUFFT_ALLOC_FAILED: CufftResult = 2;
pub const CUFFT_R2C: c_int = 0x2a;
pub const CUFFT_C2R: c_int = 0x2c;

pub struct CufftApi {
    pub create: unsafe extern "system" fn(*mut CufftHandle) -> CufftResult,
    pub version: unsafe extern "system" fn(*mut c_int) -> CufftResult,
    pub destroy: unsafe extern "system" fn(CufftHandle) -> CufftResult,
    pub set_auto_allocation: unsafe extern "system" fn(CufftHandle, c_int) -> CufftResult,
    pub make_plan_many: unsafe extern "system" fn(
        CufftHandle,
        c_int,
        *mut c_int,
        *mut c_int,
        c_int,
        c_int,
        *mut c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut usize,
    ) -> CufftResult,
    pub estimate_many: unsafe extern "system" fn(
        c_int,
        *mut c_int,
        *mut c_int,
        c_int,
        c_int,
        *mut c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut usize,
    ) -> CufftResult,
    pub set_work_area: unsafe extern "system" fn(CufftHandle, *mut c_void) -> CufftResult,
    pub set_stream: unsafe extern "system" fn(CufftHandle, CUstream) -> CufftResult,
    pub exec_r2c: unsafe extern "system" fn(CufftHandle, *mut c_void, *mut c_void) -> CufftResult,
    pub exec_c2r: unsafe extern "system" fn(CufftHandle, *mut c_void, *mut c_void) -> CufftResult,
}
