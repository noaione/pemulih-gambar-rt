//! Minimal dynamically loaded hipFFT plan wrapper used by the FiGSR HIP path.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::OnceLock;

use libloading::Library;

use crate::{Error, Result, Stream};

type Handle = *mut c_void;
type FftResult = i32;

pub const R2C: i32 = 0x2a;
pub const C2R: i32 = 0x2c;

macro_rules! fft_bind {
    ($( $name:ident: $symbol:ident($($arg:ty),* $(,)?) -> $ret:ty; )*) => {
        struct Api {
            $( $name: unsafe extern "C" fn($($arg),*) -> $ret, )*
            _library: Library,
        }

        impl Api {
            fn load(library: Library) -> Result<Self> {
                Ok(Self {
                    $( $name: {
                        // SAFETY: The symbol is looked up with the hipFFT C signature and
                        // the library is retained for the lifetime of the table.
                        let symbol = unsafe { library.get(concat!(stringify!($symbol), "\0").as_bytes()) }
                            .map_err(|e| Error::Load(format!("Missing hipFFT symbol {}: {e}", stringify!($symbol))))?;
                        *symbol
                    }, )*
                    _library: library,
                })
            }
        }
    };
}

fft_bind! {
    create: hipfftCreate(*mut Handle) -> FftResult;
    destroy: hipfftDestroy(Handle) -> FftResult;
    set_auto_allocation: hipfftSetAutoAllocation(Handle, i32) -> FftResult;
    make_plan_many: hipfftMakePlanMany(
        Handle, i32, *mut i32, *mut i32, i32, i32, *mut i32, i32, i32, i32, i32, *mut usize,
    ) -> FftResult;
    set_work_area: hipfftSetWorkArea(Handle, *mut c_void) -> FftResult;
    set_stream: hipfftSetStream(Handle, Handle) -> FftResult;
    exec_r2c: hipfftExecR2C(Handle, *mut c_void, *mut c_void) -> FftResult;
    exec_c2r: hipfftExecC2R(Handle, *mut c_void, *mut c_void) -> FftResult;
}

static API: OnceLock<Api> = OnceLock::new();

fn api() -> Result<&'static Api> {
    if let Some(api) = API.get() {
        return Ok(api);
    }
    let mut candidates = Vec::new();
    if let Some(path) = std::env::var_os("PGRT_HIPFFT_LIBRARY") {
        candidates.push(PathBuf::from(path));
    }
    for var in ["ROCM_PATH", "HIP_PATH", "ROCM_HOME"] {
        if let Some(root) = std::env::var_os(var) {
            let lib = PathBuf::from(root).join("lib");
            candidates.push(lib.join("libhipfft.so.0"));
            candidates.push(lib.join("libhipfft.so"));
        }
    }
    candidates.push(PathBuf::from("libhipfft.so.0"));
    candidates.push(PathBuf::from("libhipfft.so"));
    let mut failures = Vec::new();
    for path in candidates {
        // SAFETY: This loads the ROCm hipFFT runtime dependency.
        match unsafe { Library::new(&path) } {
            Ok(library) => match Api::load(library) {
                Ok(api) => {
                    let _ = API.set(api);
                    return API
                        .get()
                        .ok_or_else(|| Error::Load("hipFFT table missing".into()));
                }
                Err(error) => failures.push(format!("{}: {error}", path.display())),
            },
            Err(error) => failures.push(format!("{}: {error}", path.display())),
        }
    }
    Err(Error::Load(format!(
        "Could not load hipFFT ({})",
        failures.join("; ")
    )))
}

fn check(status: FftResult, operation: &'static str) -> Result<()> {
    if status == 0 {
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
    handle: Handle,
}

// SAFETY: The plan handle is exclusively owned and only used with GPU operations.
unsafe impl Send for FftPlan {}

impl FftPlan {
    pub fn make_2d(dims: [i32; 2], fft_type: i32, batch: i32) -> Result<(Self, usize)> {
        let api = api()?;
        let mut handle: Handle = std::ptr::null_mut();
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

    pub fn set_work_area(&self, workspace: *mut c_void) -> Result<()> {
        let api = api()?;
        // SAFETY: workspace outlives the plan's execution in the caller.
        check(
            unsafe { (api.set_work_area)(self.handle, workspace) },
            "hipfftSetWorkArea",
        )
    }

    pub fn set_stream(&self, stream: &Stream) -> Result<()> {
        let api = api()?;
        // SAFETY: the plan and stream belong to the same device.
        check(
            unsafe { (api.set_stream)(self.handle, stream.raw()) },
            "hipfftSetStream",
        )
    }

    pub fn exec_r2c(&self, input: *mut c_void, output: *mut c_void) -> Result<()> {
        let api = api()?;
        // SAFETY: both pointers address live device buffers of the planned shape.
        check(
            unsafe { (api.exec_r2c)(self.handle, input, output) },
            "hipfftExecR2C",
        )
    }

    pub fn exec_c2r(&self, input: *mut c_void, output: *mut c_void) -> Result<()> {
        let api = api()?;
        // SAFETY: both pointers address live device buffers of the planned shape.
        check(
            unsafe { (api.exec_c2r)(self.handle, input, output) },
            "hipfftExecC2R",
        )
    }
}

impl Drop for FftPlan {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            // SAFETY: the handle is live and owned by this plan.
            unsafe {
                (api.destroy)(self.handle);
            }
        }
    }
}
