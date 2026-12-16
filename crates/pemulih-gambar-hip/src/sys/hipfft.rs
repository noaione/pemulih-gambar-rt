//! hipFFT C ABI types, constants, and function table.

use std::ffi::c_void;

pub type Handle = *mut c_void;
pub type FftResult = i32;

pub const HIPFFT_SUCCESS: FftResult = 0;
pub const HIPFFT_R2C: i32 = 0x2a;
pub const HIPFFT_C2R: i32 = 0x2c;

pub struct HipfftApi {
    pub create: unsafe extern "C" fn(*mut Handle) -> FftResult,
    pub destroy: unsafe extern "C" fn(Handle) -> FftResult,
    pub set_auto_allocation: unsafe extern "C" fn(Handle, i32) -> FftResult,
    pub make_plan_many: unsafe extern "C" fn(
        Handle,
        i32,
        *mut i32,
        *mut i32,
        i32,
        i32,
        *mut i32,
        i32,
        i32,
        i32,
        i32,
        *mut usize,
    ) -> FftResult,
    pub set_work_area: unsafe extern "C" fn(Handle, *mut c_void) -> FftResult,
    pub set_stream: unsafe extern "C" fn(Handle, *mut c_void) -> FftResult,
    pub exec_r2c: unsafe extern "C" fn(Handle, *mut c_void, *mut c_void) -> FftResult,
    pub exec_c2r: unsafe extern "C" fn(Handle, *mut c_void, *mut c_void) -> FftResult,
}
