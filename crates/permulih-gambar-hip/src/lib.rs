//! HIP graph execution for validated GateRV3 schedules.

#![cfg(feature = "rocm")]

use std::ffi::{CStr, c_char, c_void};
use std::fmt;
use std::ptr::NonNull;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Tensor {
    pub h: i32,
    pub w: i32,
    pub channels: i32,
    pub offset: i32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Op {
    pub kind: i32,
    pub out: i32,
    pub input: [i32; 4],
    pub weight: [i32; 3],
    pub kernel: i32,
    pub channel_offset: i32,
}

unsafe extern "C" {
    fn pgrt_hip_check_device(device: i32, arch: *const c_char) -> i32;
    fn pgrt_hip_get_error(status: i32) -> *const c_char;
    fn pgrt_hip_memory(device: i32, free: *mut usize, total: *mut usize) -> i32;
    fn pgrt_hip_upload(device: i32, source: *const u8, size: usize, out: *mut *mut c_void) -> i32;
    fn pgrt_hip_free(device: i32, ptr: *mut c_void);
    fn pgrt_hip_capture(
        device: i32,
        weights: *mut c_void,
        arena_bytes: usize,
        scratch_bytes: usize,
        batch: i32,
        height: i32,
        width: i32,
        tensors: *const Tensor,
        ops: *const Op,
        op_count: usize,
        out: *mut *mut c_void,
    ) -> i32;
    fn pgrt_hip_run(plan: *mut c_void, input: *const u8, output: *mut u8) -> i32;
    fn pgrt_hip_destroy(plan: *mut c_void);
}

#[derive(Debug)]
pub struct Error(&'static str, i32);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // SAFETY: HIP returns a static C string for each status.
        let reason = unsafe { CStr::from_ptr(pgrt_hip_get_error(self.1)) };
        write!(f, "{}: {} ({})", self.0, reason.to_string_lossy(), self.1)
    }
}

impl std::error::Error for Error {}

fn check(operation: &'static str, status: i32) -> Result<(), Error> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error(operation, status))
    }
}

pub fn memory(device: i32) -> Result<(usize, usize), Error> {
    let (mut free, mut total) = (0, 0);
    // SAFETY: Outputs point to writable values for the duration of the call.
    check("HIP memory query", unsafe {
        pgrt_hip_memory(device, &mut free, &mut total)
    })?;
    Ok((free, total))
}

pub struct Weights {
    device: i32,
    ptr: NonNull<c_void>,
}

// SAFETY: The allocation is immutable. All native operations select its device.
unsafe impl Send for Weights {}
unsafe impl Sync for Weights {}

impl Weights {
    pub fn upload(device: i32, bytes: &[u8]) -> Result<Self, Error> {
        let arch = concat!(env!("PGRT_COMPILED_HIP_ARCH"), "\0");
        // SAFETY: The target architecture string is NUL-terminated.
        check("HIP device architecture check", unsafe {
            pgrt_hip_check_device(device, arch.as_ptr().cast())
        })?;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: The upload synchronously reads the provided slice and writes the pointer.
        check("HIP weight upload", unsafe {
            pgrt_hip_upload(device, bytes.as_ptr(), bytes.len(), &mut ptr)
        })?;
        Ok(Self {
            device,
            ptr: NonNull::new(ptr).expect("successful HIP allocation"),
        })
    }
}

impl Drop for Weights {
    fn drop(&mut self) {
        // SAFETY: This allocation is owned by Self and released once.
        unsafe { pgrt_hip_free(self.device, self.ptr.as_ptr()) };
    }
}

pub struct Plan {
    ptr: NonNull<c_void>,
    io_bytes: usize,
    _weights: std::sync::Arc<Weights>,
}

// SAFETY: The graph owns its buffers and stream. Running it requires exclusive access.
unsafe impl Send for Plan {}

impl Plan {
    /// Capture a graph with synchronized FP32 NCHW host I/O.
    ///
    /// # Safety
    /// The caller must provide a validated GateRV3 schedule and matching packed weights.
    /// Tensor ranges and scratch storage must accommodate every kernel access, and all
    /// shape and indexing calculations must fit in signed 32-bit integers.
    pub unsafe fn capture(
        weights: std::sync::Arc<Weights>,
        arena_bytes: usize,
        scratch_bytes: usize,
        shape: [i32; 3],
        tensors: &[Tensor],
        ops: &[Op],
    ) -> Result<Self, Error> {
        let [batch, height, width] = shape;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: The caller guarantees the schedule and ranges. The slices survive capture
        // and the graph retains the underlying weights allocation through the Arc.
        check("HIP graph capture", unsafe {
            pgrt_hip_capture(
                weights.device,
                weights.ptr.as_ptr(),
                arena_bytes,
                scratch_bytes,
                batch,
                height,
                width,
                tensors.as_ptr(),
                ops.as_ptr(),
                ops.len(),
                &mut ptr,
            )
        })?;
        Ok(Self {
            ptr: NonNull::new(ptr).expect("successful HIP graph capture"),
            io_bytes: batch as usize * height as usize * width as usize * 3 * 4,
            _weights: weights,
        })
    }

    pub fn run(&mut self, input: &[u8], output: &mut [u8]) -> Result<(), Error> {
        assert_eq!(input.len(), self.io_bytes);
        assert_eq!(output.len(), self.io_bytes);
        // SAFETY: The host slices match the graph's I/O. The call completes before returning.
        check("HIP graph inference", unsafe {
            pgrt_hip_run(self.ptr.as_ptr(), input.as_ptr(), output.as_mut_ptr())
        })
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        // SAFETY: This plan is owned by Self and released once, before its weights.
        unsafe { pgrt_hip_destroy(self.ptr.as_ptr()) };
    }
}
