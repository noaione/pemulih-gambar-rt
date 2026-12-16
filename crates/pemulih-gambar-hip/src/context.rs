//! Device selection, module lookup, and stream and graph lifetimes.

use std::ffi::CStr;
use std::marker::PhantomData;
use std::ptr;

use crate::sys::hip::{Api, Handle, api};
use crate::{Error, Result};

const STREAM_NON_BLOCKING: u32 = 1;
const CAPTURE_THREAD_LOCAL: i32 = 1;

pub(crate) struct KernelImage {
    pub(crate) arch: &'static str,
    pub(crate) no_matmul: bool,
    pub(crate) data: &'static [u8],
}

include!(concat!(env!("OUT_DIR"), "/embedded_kernels.rs"));

#[derive(Clone, Copy)]
pub struct Device {
    pub(crate) api: &'static Api,
    pub(crate) ordinal: i32,
}

impl Device {
    pub fn open(ordinal: i32) -> Result<Self> {
        let device = Self {
            api: api()?,
            ordinal,
        };
        device.select()?;
        Ok(device)
    }

    /// Select this device for subsequent calls on the current host thread.
    pub fn select(self) -> Result<()> {
        // SAFETY: HIP validates the device ordinal.
        self.check("hipSetDevice", unsafe {
            (self.api.set_device)(self.ordinal)
        })
    }

    pub fn memory(self) -> Result<(usize, usize)> {
        self.select()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: Outputs reference live, writable values for the duration of the call.
        self.check("hipMemGetInfo", unsafe {
            (self.api.mem_info)(&mut free, &mut total)
        })?;
        Ok((free, total))
    }

    pub(crate) fn check(self, operation: &'static str, code: i32) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: HIP returns an immutable, NUL-terminated string for an error code.
        let reason = unsafe { CStr::from_ptr((self.api.error_string)(code)) };
        Err(Error::Status {
            operation,
            code,
            reason: reason.to_string_lossy().into_owned(),
        })
    }
}

pub struct Module {
    device: Device,
    raw: Handle,
    no_matmul: bool,
}

// SAFETY: The module has exclusive ownership and is scoped to the selected device.
unsafe impl Send for Module {}

impl Module {
    fn load_images(device: Device, images: &[KernelImage], family: &str) -> Result<Self> {
        if images.is_empty() {
            return Err(Error::Load(
                "No HIP code images were built; unset PGRT_HIP_ARCHES/PGRT_SKIP_HIP or build with a HIP compiler"
                    .into(),
            ));
        }
        device.select()?;
        let mut errors = Vec::with_capacity(images.len());
        for image in images {
            let mut raw = ptr::null_mut();
            // SAFETY: image.data is an embedded code object that lives for the program.
            let code = unsafe { (device.api.module_load)(&mut raw, image.data.as_ptr().cast()) };
            if code == 0 {
                return Ok(Self {
                    device,
                    raw,
                    no_matmul: image.no_matmul,
                });
            }
            // SAFETY: HIP returns an immutable, NUL-terminated error string.
            let reason = unsafe { CStr::from_ptr((device.api.error_string)(code)) };
            errors.push(format!(
                "{}: {} ({code})",
                image.arch,
                reason.to_string_lossy()
            ));
        }
        Err(Error::Load(format!(
            "Could not load a {family} HIP code image for this device: {}",
            errors.join("; ")
        )))
    }

    pub fn gaterv3(device: Device) -> Result<Self> {
        Self::load_images(device, GATERV3_IMAGES, "GateRV3")
    }

    pub fn span(device: Device) -> Result<Self> {
        Self::load_images(device, SPAN_IMAGES, "SPAN")
    }

    pub fn smosr(device: Device) -> Result<Self> {
        Self::load_images(device, SMOSR_IMAGES, "SMoSR")
    }

    pub fn esrgan(device: Device) -> Result<Self> {
        Self::load_images(device, ESRGAN_IMAGES, "ESRGAN")
    }

    pub fn mosr(device: Device) -> Result<Self> {
        Self::load_images(device, MOSR_IMAGES, "MoSR")
    }

    pub fn moesr(device: Device) -> Result<Self> {
        Self::load_images(device, MOESR_IMAGES, "MoESR")
    }

    pub fn gaterv2(device: Device) -> Result<Self> {
        Self::load_images(device, GATERV2_IMAGES, "GateRV2")
    }

    pub fn figsr(device: Device) -> Result<Self> {
        Self::load_images(device, FIGSR_IMAGES, "FiGSR")
    }

    pub fn fdat(device: Device) -> Result<Self> {
        Self::load_images(device, FDAT_IMAGES, "FDAT")
    }

    pub fn dat2(device: Device) -> Result<Self> {
        Self::load_images(device, DAT2_IMAGES, "DAT2")
    }

    pub fn gfisrv2(device: Device) -> Result<Self> {
        Self::load_images(device, GFISRV2_IMAGES, "GFISRv2")
    }

    pub fn no_matmul(&self) -> bool {
        self.no_matmul
    }

    pub fn kernel(&self, name: &CStr) -> Result<Kernel<'_>> {
        self.device.select()?;
        let mut raw = ptr::null_mut();
        // SAFETY: The module and NUL-terminated name are live for the call.
        self.device
            .check("hipModuleGetFunction", unsafe {
                (self.device.api.module_function)(&mut raw, self.raw, name.as_ptr())
            })
            .map_err(|error| Error::Load(format!("Could not bind HIP kernel {name:?}: {error}")))?;
        Ok(Kernel {
            raw,
            _module: PhantomData,
        })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if self.device.select().is_ok() {
            // SAFETY: The module was loaded on this device and belongs to Self.
            unsafe { (self.device.api.module_unload)(self.raw) };
        }
    }
}

#[derive(Clone, Copy)]
pub struct Kernel<'module> {
    raw: Handle,
    _module: PhantomData<&'module Module>,
}

pub struct Stream {
    pub(crate) device: Device,
    pub(crate) raw: Handle,
}

// SAFETY: The stream is exclusively owned, and all operations are device-scoped.
unsafe impl Send for Stream {}

impl Stream {
    pub(crate) fn raw(&self) -> Handle {
        self.raw
    }

    pub fn new(device: Device) -> Result<Self> {
        device.select()?;
        let mut raw = ptr::null_mut();
        // SAFETY: HIP writes the stream to a live local.
        device.check("hipStreamCreateWithFlags", unsafe {
            (device.api.stream_create)(&mut raw, STREAM_NON_BLOCKING)
        })?;
        Ok(Self { device, raw })
    }

    pub fn synchronize(&self) -> Result<()> {
        self.device.select()?;
        // SAFETY: The stream is live and its owning device is selected.
        self.device.check("hipStreamSynchronize", unsafe {
            (self.device.api.stream_sync)(self.raw)
        })
    }

    /// # Safety
    /// The kernel must belong to the stream's selected device. Arguments must
    /// match its ABI and remain valid through submission. All resources the
    /// kernel uses must survive execution, including when replayed from a graph.
    pub unsafe fn launch(
        &self,
        kernel: Kernel<'_>,
        grid: [u32; 3],
        block: [u32; 3],
        args: &mut [Handle],
    ) -> Result<()> {
        // SAFETY: The caller supplies valid argument storage and guarantees GPU lifetimes.
        self.device.check("hipModuleLaunchKernel", unsafe {
            (self.device.api.kernel_launch)(
                kernel.raw,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                0,
                self.raw,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })
    }

    pub fn capture(&mut self, enqueue: impl FnOnce(&Self) -> Result<()>) -> Result<GraphExec> {
        self.device.select()?;
        // SAFETY: The stream belongs to the selected device and is exclusively borrowed.
        self.device.check("hipStreamBeginCapture", unsafe {
            (self.device.api.begin_capture)(self.raw, CAPTURE_THREAD_LOCAL)
        })?;
        let mut capture = Capture {
            stream: self,
            active: true,
        };
        let enqueued = enqueue(self);
        let (status, graph) = capture.finish();
        enqueued?;
        self.device.check("hipStreamEndCapture", status)?;

        let mut raw = ptr::null_mut();
        // SAFETY: The graph is live and HIP writes the executable to a live local.
        self.device.check("hipGraphInstantiate", unsafe {
            (self.device.api.graph_instantiate)(
                &mut raw,
                graph.raw,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            )
        })?;
        Ok(GraphExec {
            device: self.device,
            raw,
        })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.device.select().is_ok() {
            // SAFETY: The stream belongs to this object; callers own the enqueued resources.
            unsafe { (self.device.api.stream_destroy)(self.raw) };
        }
    }
}

struct Capture<'a> {
    stream: &'a Stream,
    active: bool,
}

impl Capture<'_> {
    fn finish(&mut self) -> (i32, Graph) {
        self.active = false;
        let device = self.stream.device;
        let mut raw = ptr::null_mut();
        // SAFETY: This is the same stream and host thread that started the capture.
        let status = unsafe { (device.api.end_capture)(self.stream.raw, &mut raw) };
        (status, Graph { device, raw })
    }
}

impl Drop for Capture<'_> {
    fn drop(&mut self) {
        if self.active {
            self.finish();
        }
    }
}

struct Graph {
    device: Device,
    raw: Handle,
}

impl Drop for Graph {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: The capture created this graph on the current thread and device.
            unsafe { (self.device.api.graph_destroy)(self.raw) };
        }
    }
}

pub struct GraphExec {
    device: Device,
    raw: Handle,
}

// SAFETY: The graph executable is exclusively owned and released on its device.
unsafe impl Send for GraphExec {}

impl GraphExec {
    /// # Safety
    /// The caller must select the stream's device and keep captured kernels,
    /// memory, and the executable live until the launch completes.
    pub unsafe fn launch(&mut self, stream: &Stream) -> Result<()> {
        assert_eq!(self.device.ordinal, stream.device.ordinal);
        // SAFETY: The caller guarantees all captured resources remain live.
        self.device.check("hipGraphLaunch", unsafe {
            (self.device.api.graph_launch)(self.raw, stream.raw)
        })
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if self.device.select().is_ok() {
            // SAFETY: This executable belongs to Self and is released once.
            unsafe { (self.device.api.exec_destroy)(self.raw) };
        }
    }
}
