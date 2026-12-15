use std::ptr;

use crate::error::{CudaError, Result};
use crate::loader::CudaRuntime;
use crate::sys::cuda::{CUdeviceptr, CUstream};
use crate::sys::cufft::{CUFFT_ALLOC_FAILED, CUFFT_SUCCESS, CufftHandle, CufftResult};

pub fn check_cufft(status: CufftResult, operation: &'static str) -> Result<()> {
    if status == CUFFT_SUCCESS {
        return Ok(());
    }
    if status == CUFFT_ALLOC_FAILED {
        return Err(CudaError::OutOfMemory { operation });
    }
    Err(CudaError::Cufft {
        operation,
        code: status,
    })
}

pub fn cufft_version() -> Result<i32> {
    let api = CudaRuntime::cufft()?;
    let mut ver = 0i32;
    check_cufft(unsafe { (api.version)(&mut ver) }, "cufftGetVersion")?;
    Ok(ver)
}

pub fn estimate_many_2d(dims: [i32; 2], fft_type: i32, batch: i32) -> Result<usize> {
    let api = CudaRuntime::cufft()?;
    let mut d = dims;
    let mut bytes = 0usize;
    check_cufft(
        unsafe {
            (api.estimate_many)(
                2,
                d.as_mut_ptr(),
                ptr::null_mut(),
                1,
                0,
                ptr::null_mut(),
                1,
                0,
                fft_type,
                batch,
                &mut bytes,
            )
        },
        "cufftEstimateMany",
    )?;
    Ok(bytes)
}

pub struct CufftPlan {
    handle: CufftHandle,
}

impl CufftPlan {
    pub fn make_2d(dims: [i32; 2], fft_type: i32, batch: i32) -> Result<(Self, usize)> {
        let api = CudaRuntime::cufft()?;
        let mut handle: CufftHandle = 0;
        check_cufft(unsafe { (api.create)(&mut handle) }, "cufftCreate")?;
        let plan = Self { handle };
        check_cufft(
            unsafe { (api.set_auto_allocation)(plan.handle, 0) },
            "cufftSetAutoAllocation",
        )?;
        let mut d = dims;
        let mut bytes = 0usize;
        check_cufft(
            unsafe {
                (api.make_plan_many)(
                    plan.handle,
                    2,
                    d.as_mut_ptr(),
                    ptr::null_mut(),
                    1,
                    0,
                    ptr::null_mut(),
                    1,
                    0,
                    fft_type,
                    batch,
                    &mut bytes,
                )
            },
            "cufftMakePlanMany",
        )?;
        Ok((plan, bytes))
    }

    pub fn set_work_area(&self, workspace: CUdeviceptr) -> Result<()> {
        let api = CudaRuntime::cufft()?;
        check_cufft(
            unsafe { (api.set_work_area)(self.handle, workspace as *mut std::ffi::c_void) },
            "cufftSetWorkArea",
        )
    }

    pub fn set_stream(&self, stream: CUstream) -> Result<()> {
        let api = CudaRuntime::cufft()?;
        check_cufft(
            unsafe { (api.set_stream)(self.handle, stream) },
            "cufftSetStream",
        )
    }

    pub fn exec_r2c(&self, input: CUdeviceptr, output: CUdeviceptr) -> Result<()> {
        let api = CudaRuntime::cufft()?;
        check_cufft(
            unsafe {
                (api.exec_r2c)(
                    self.handle,
                    input as *mut std::ffi::c_void,
                    output as *mut std::ffi::c_void,
                )
            },
            "cufftExecR2C",
        )
    }

    pub fn exec_c2r(&self, input: CUdeviceptr, output: CUdeviceptr) -> Result<()> {
        let api = CudaRuntime::cufft()?;
        check_cufft(
            unsafe {
                (api.exec_c2r)(
                    self.handle,
                    input as *mut std::ffi::c_void,
                    output as *mut std::ffi::c_void,
                )
            },
            "cufftExecC2R",
        )
    }
}

impl Drop for CufftPlan {
    fn drop(&mut self) {
        if let Ok(api) = CudaRuntime::cufft() {
            unsafe {
                (api.destroy)(self.handle);
            }
        }
    }
}
