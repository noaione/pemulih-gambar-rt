//! Shared HIP host-side launch scaffolding used by family adapters.

use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::ptr;

use pemulih_gambar_hip::{Kernel, Module, Stream};

#[derive(Clone, Copy)]
pub(crate) enum HipArg {
    Address(*mut c_void),
    Int(i32),
    Float(f32),
}

impl HipArg {
    pub(crate) fn as_param(&mut self) -> *mut c_void {
        match self {
            Self::Address(value) => ptr::from_mut(value).cast(),
            Self::Int(value) => ptr::from_mut(value).cast(),
            Self::Float(value) => ptr::from_mut(value).cast(),
        }
    }
}

impl From<*mut c_void> for HipArg {
    fn from(value: *mut c_void) -> Self {
        Self::Address(value)
    }
}

impl From<i32> for HipArg {
    fn from(value: i32) -> Self {
        Self::Int(value)
    }
}

impl From<f32> for HipArg {
    fn from(value: f32) -> Self {
        Self::Float(value)
    }
}

pub(crate) struct HipLaunch<'module> {
    pub(crate) kernel: Kernel<'module>,
    pub(crate) grid: [u32; 3],
    pub(crate) threads: u32,
    pub(crate) args: Vec<HipArg>,
}

pub(crate) struct HipLaunches<'module> {
    module: &'module Module,
    kernels: HashMap<String, Kernel<'module>>,
    dispatches: Vec<HipLaunch<'module>>,
}

impl<'module> HipLaunches<'module> {
    pub(crate) fn new(module: &'module Module) -> Self {
        Self {
            module,
            kernels: HashMap::new(),
            dispatches: Vec::new(),
        }
    }

    pub(crate) fn resolve(&mut self, name: &str) -> pemulih_gambar_hip::Result<Kernel<'module>> {
        if let Some(&kernel) = self.kernels.get(name) {
            return Ok(kernel);
        }
        let symbol = CString::new(name).expect("HIP kernel symbol");
        let kernel = self.module.kernel(&symbol)?;
        self.kernels.insert(name.into(), kernel);
        Ok(kernel)
    }

    pub(crate) fn push(
        &mut self,
        name: &str,
        grid: [u32; 3],
        threads: u32,
        args: Vec<HipArg>,
    ) -> pemulih_gambar_hip::Result<()> {
        if grid.iter().any(|value| *value == 0) {
            return Err(pemulih_gambar_hip::Error::Load(
                "zero HIP launch grid".into(),
            ));
        }
        let kernel = self.resolve(name)?;
        self.dispatches.push(HipLaunch {
            kernel,
            grid,
            threads,
            args,
        });
        Ok(())
    }

    pub(crate) fn enqueue(&mut self, stream: &Stream) -> pemulih_gambar_hip::Result<()> {
        let mut params = Vec::new();
        for launch in &mut self.dispatches {
            params.clear();
            params.extend(launch.args.iter_mut().map(HipArg::as_param));
            // SAFETY: Every launch matches its declared kernel signature and the
            // captured allocations stay live for the lifetime of the graph.
            unsafe {
                stream.launch(
                    launch.kernel,
                    launch.grid,
                    [launch.threads, 1, 1],
                    &mut params,
                )
            }?;
        }
        Ok(())
    }
}
