//! hipFFT plan wrapper for the FiGSR and GFISRv2 HIP paths.

use std::ffi::c_void;

use crate::loader::HipRuntime;
use crate::sys::hipfft::{FftResult, HIPFFT_C2R, HIPFFT_R2C, HIPFFT_SUCCESS};
use crate::{Error, Result, Stream};

pub const R2C: i32 = HIPFFT_R2C;
pub const C2R: i32 = HIPFFT_C2R;

fn check(status: FftResult, operation: &'static str) -> Result<()> {
    if status == HIPFFT_SUCCESS {
        Ok(())
    } else {
        Err(Error::Status {
            operation,
            code: status,
            reason: "hipFFT error".into(),
        })
    }
}

pub struct FftPlan {
    handle: *mut c_void,
}

// SAFETY: The plan handle is exclusively owned and only used with GPU operations.
unsafe impl Send for FftPlan {}
unsafe impl Sync for FftPlan {}

impl FftPlan {
    pub fn make_2d(dims: [i32; 2], fft_type: i32, batch: i32) -> Result<(Self, usize)> {
        let api = HipRuntime::hipfft()?;
        let mut handle: *mut c_void = std::ptr::null_mut();
        check(
            // SAFETY: handle is writable for the duration of the call.
            unsafe { (api.create)(&mut handle) },
            "hipfftCreate",
        )?;
        let plan = Self { handle };
        check(
            // SAFETY: plan owns the live handle.
            unsafe { (api.set_auto_allocation)(plan.handle, 0) },
            "hipfftSetAutoAllocation",
        )?;
        let mut dims = dims;
        let mut bytes = 0usize;
        check(
            // SAFETY: dims and bytes are live; null embed/strides use dense defaults.
            unsafe {
                (api.make_plan_many)(
                    plan.handle,
                    2,
                    dims.as_mut_ptr(),
                    std::ptr::null_mut(),
                    1,
                    0,
                    std::ptr::null_mut(),
                    1,
                    0,
                    fft_type,
                    batch,
                    &mut bytes,
                )
            },
            "hipfftMakePlanMany",
        )?;
        Ok((plan, bytes))
    }

    // Device addresses are only handed to hipFFT; the host never dereferences them.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn set_work_area(&self, workspace: *mut c_void) -> Result<()> {
        let api = HipRuntime::hipfft()?;
        // SAFETY: workspace outlives the plan's execution in the caller.
        check(
            unsafe { (api.set_work_area)(self.handle, workspace) },
            "hipfftSetWorkArea",
        )
    }

    pub fn set_stream(&self, stream: &Stream) -> Result<()> {
        let api = HipRuntime::hipfft()?;
        // SAFETY: the plan and stream belong to the same device.
        check(
            unsafe { (api.set_stream)(self.handle, stream.raw()) },
            "hipfftSetStream",
        )
    }

    // Device addresses are only handed to hipFFT; the host never dereferences them.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn exec_r2c(&self, input: *mut c_void, output: *mut c_void) -> Result<()> {
        let api = HipRuntime::hipfft()?;
        // SAFETY: both pointers address live device buffers of the planned shape.
        check(
            unsafe { (api.exec_r2c)(self.handle, input, output) },
            "hipfftExecR2C",
        )
    }

    // Device addresses are only handed to hipFFT; the host never dereferences them.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn exec_c2r(&self, input: *mut c_void, output: *mut c_void) -> Result<()> {
        let api = HipRuntime::hipfft()?;
        // SAFETY: both pointers address live device buffers of the planned shape.
        check(
            unsafe { (api.exec_c2r)(self.handle, input, output) },
            "hipfftExecC2R",
        )
    }
}

impl Drop for FftPlan {
    fn drop(&mut self) {
        if let Ok(api) = HipRuntime::hipfft() {
            // SAFETY: the handle is live and owned by this plan.
            unsafe {
                (api.destroy)(self.handle);
            }
        }
    }
}
