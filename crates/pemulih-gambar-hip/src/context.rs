//! Device selection, module lookup, and stream and graph lifetimes.

use std::collections::HashMap;
use std::ffi::CStr;
use std::marker::PhantomData;
use std::ptr;
use std::sync::Mutex;

use crate::loader::HipRuntime;
use crate::sys::hip::{
    HIP_DEVICE_ATTRIBUTE_CLOCK_RATE, HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, HIP_DEVICE_ATTRIBUTE_INTEGRATED,
    HIP_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, HIP_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR,
    HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, HIP_DEVICE_ATTRIBUTE_MEMORY_BUS_WIDTH,
    HIP_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    HIP_DEVICE_ATTRIBUTE_PCI_BUS_ID, HIP_DEVICE_ATTRIBUTE_PCI_DEVICE_ID,
    HIP_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, HIP_DEVICE_ATTRIBUTE_SHARED_MEMORY_PER_MULTIPROCESSOR,
    HIP_DEVICE_ATTRIBUTE_WARP_SIZE, HIP_ERROR_NO_DEVICE, HIP_EVENT_DEFAULT,
    HIP_EVENT_DISABLE_TIMING, HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL, HIP_STREAM_DEFAULT,
    HIP_STREAM_NON_BLOCKING, HIP_SUCCESS, Handle, HipApi,
};
use crate::{Error, Result};

pub(crate) struct KernelImage {
    pub(crate) arch: &'static str,
    pub(crate) no_matmul: bool,
    pub(crate) data: &'static [u8],
}

include!(concat!(env!("OUT_DIR"), "/embedded_kernels.rs"));

#[derive(Clone, Copy)]
pub struct Device {
    pub(crate) api: &'static HipApi,
    pub(crate) ordinal: i32,
}

/// Properties and current memory usage of one HIP device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub index: i32,
    pub device_name: String,
    pub driver_version: i32,
    pub runtime_version: i32,
    pub compute_capability_major: i32,
    pub compute_capability_minor: i32,
    pub multiprocessor_count: i32,
    pub warp_size: i32,
    pub max_threads_per_block: i32,
    pub max_threads_per_multiprocessor: i32,
    pub max_blocks_per_multiprocessor: i32,
    pub clock_rate_khz: i32,
    pub memory_clock_rate_khz: i32,
    pub memory_bus_width_bits: i32,
    pub l2_cache_size_bytes: i32,
    pub max_shared_memory_per_block: i32,
    pub shared_memory_per_multiprocessor: i32,
    pub pci_bus_id: i32,
    pub pci_device_id: i32,
    pub pci_domain_id: i32,
    pub integrated: bool,
    pub total_memory_bytes: usize,
    pub free_memory_bytes: usize,
}

fn check_status(api: &'static HipApi, status: i32, operation: &'static str) -> Result<()> {
    if status == HIP_SUCCESS {
        return Ok(());
    }
    // SAFETY: HIP returns an immutable, NUL-terminated string for an error code.
    let reason = unsafe { CStr::from_ptr((api.hip_get_error_string)(status)) };
    Err(Error::Status {
        operation,
        code: status,
        reason: reason.to_string_lossy().into_owned(),
    })
}

fn attribute(api: &'static HipApi, ordinal: i32, name: i32) -> Result<i32> {
    let mut value = 0i32;
    // SAFETY: Outputs reference live, writable values for the call.
    check_status(
        api,
        unsafe { (api.hip_device_get_attribute)(&mut value, name, ordinal) },
        "hipDeviceGetAttribute",
    )?;
    Ok(value)
}

fn device_info(api: &'static HipApi, ordinal: i32) -> Result<DeviceInfo> {
    let mut name = [0i8; 256];
    // SAFETY: The buffer is writable for 256 bytes and NUL-initialized.
    check_status(
        api,
        unsafe { (api.hip_device_get_name)(name.as_mut_ptr(), name.len() as i32, ordinal) },
        "hipDeviceGetName",
    )?;
    let device_name = unsafe { CStr::from_ptr(name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    let mut driver_version = 0i32;
    let mut runtime_version = 0i32;
    check_status(
        api,
        unsafe { (api.hip_driver_get_version)(&mut driver_version) },
        "hipDriverGetVersion",
    )?;
    check_status(
        api,
        unsafe { (api.hip_runtime_get_version)(&mut runtime_version) },
        "hipRuntimeGetVersion",
    )?;
    let mut total_memory_bytes = 0usize;
    check_status(
        api,
        unsafe { (api.hip_device_total_mem)(&mut total_memory_bytes, ordinal) },
        "hipDeviceTotalMem",
    )?;
    let this = Device { api, ordinal };
    let vram = this.vram_info()?;
    Ok(DeviceInfo {
        index: ordinal,
        device_name,
        driver_version,
        runtime_version,
        compute_capability_major: attribute(
            api,
            ordinal,
            HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        )?,
        compute_capability_minor: attribute(
            api,
            ordinal,
            HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        )?,
        multiprocessor_count: attribute(api, ordinal, HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        warp_size: attribute(api, ordinal, HIP_DEVICE_ATTRIBUTE_WARP_SIZE)?,
        max_threads_per_block: attribute(api, ordinal, HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
        max_threads_per_multiprocessor: attribute(
            api,
            ordinal,
            HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
        )?,
        max_blocks_per_multiprocessor: attribute(
            api,
            ordinal,
            HIP_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR,
        )?,
        clock_rate_khz: attribute(api, ordinal, HIP_DEVICE_ATTRIBUTE_CLOCK_RATE)?,
        memory_clock_rate_khz: attribute(api, ordinal, HIP_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)?,
        memory_bus_width_bits: attribute(api, ordinal, HIP_DEVICE_ATTRIBUTE_MEMORY_BUS_WIDTH)?,
        l2_cache_size_bytes: attribute(api, ordinal, HIP_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?,
        max_shared_memory_per_block: attribute(
            api,
            ordinal,
            HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
        )?,
        shared_memory_per_multiprocessor: attribute(
            api,
            ordinal,
            HIP_DEVICE_ATTRIBUTE_SHARED_MEMORY_PER_MULTIPROCESSOR,
        )?,
        pci_bus_id: attribute(api, ordinal, HIP_DEVICE_ATTRIBUTE_PCI_BUS_ID)?,
        pci_device_id: attribute(api, ordinal, HIP_DEVICE_ATTRIBUTE_PCI_DEVICE_ID)?,
        pci_domain_id: attribute(api, ordinal, HIP_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID)?,
        integrated: attribute(api, ordinal, HIP_DEVICE_ATTRIBUTE_INTEGRATED)? != 0,
        total_memory_bytes,
        free_memory_bytes: vram.free_bytes,
    })
}

pub fn device_count() -> Result<usize> {
    let api = HipRuntime::runtime()?;
    let mut count = 0i32;
    // SAFETY: Output references a live writable value.
    match unsafe { (api.hip_get_device_count)(&mut count) } {
        status if status == HIP_ERROR_NO_DEVICE => Ok(0),
        status => {
            check_status(api, status, "hipGetDeviceCount")?;
            usize::try_from(count).map_err(|_| Error::Load("Invalid HIP device count".into()))
        }
    }
}

/// Checks whether a HIP device can load the embedded kernels, preserving the current device.
pub fn has_supported_device() -> Result<bool> {
    if KERNELS_STUBBED {
        return Ok(false);
    }
    let count = device_count()?;
    if count == 0 || GATERV3_IMAGES.is_empty() {
        return Ok(false);
    }
    let api = HipRuntime::runtime()?;
    let mut current = 0;
    // SAFETY: current is writable and the runtime reports a device count above zero.
    check_status(
        api,
        unsafe { (api.hip_get_device)(&mut current) },
        "hipGetDevice",
    )?;
    let supported = (0..count).any(|ordinal| {
        Device::open(ordinal as i32)
            .and_then(Module::gaterv3)
            .is_ok()
    });
    // SAFETY: current is the device ordinal returned by HIP on this thread.
    check_status(
        api,
        unsafe { (api.hip_set_device)(current) },
        "hipSetDevice",
    )?;
    Ok(supported)
}

/// Enumerate all HIP devices in device_id order, preserving the current device.
pub fn enumerate_devices() -> Result<Vec<DeviceInfo>> {
    let api = HipRuntime::runtime()?;
    let mut current = 0i32;
    check_status(
        api,
        unsafe { (api.hip_get_device)(&mut current) },
        "hipGetDevice",
    )?;
    let count = device_count()?;
    let mut devices = Vec::with_capacity(count);
    for ordinal in 0..count {
        let ordinal =
            i32::try_from(ordinal).map_err(|_| Error::Load("HIP device count overflow".into()))?;
        check_status(
            api,
            unsafe { (api.hip_set_device)(ordinal) },
            "hipSetDevice",
        )?;
        devices.push(device_info(api, ordinal)?);
    }
    check_status(
        api,
        unsafe { (api.hip_set_device)(current) },
        "hipSetDevice",
    )?;
    Ok(devices)
}

impl Device {
    pub fn open(ordinal: i32) -> Result<Self> {
        let device = Self {
            api: HipRuntime::runtime()?,
            ordinal,
        };
        device.select()?;
        Ok(device)
    }

    pub fn count() -> Result<usize> {
        device_count()
    }

    pub fn info(self) -> Result<DeviceInfo> {
        self.select()?;
        device_info(self.api, self.ordinal)
    }

    pub fn vram_info(self) -> Result<crate::memory::VramInfo> {
        self.select()?;
        let (mut free_bytes, mut total_bytes) = (0usize, 0usize);
        // SAFETY: Outputs reference live, writable values for the duration of the call.
        self.check("hipMemGetInfo", unsafe {
            (self.api.hip_mem_get_info)(&mut free_bytes, &mut total_bytes)
        })?;
        Ok(crate::memory::VramInfo {
            free_bytes,
            total_bytes,
        })
    }

    pub fn used_bytes(self) -> Result<u64> {
        let vram = self.vram_info()?;
        Ok(vram.total_bytes.saturating_sub(vram.free_bytes) as u64)
    }

    /// Select this device for subsequent calls on the current host thread.
    pub fn select(self) -> Result<()> {
        // SAFETY: HIP validates the device ordinal.
        self.check("hipSetDevice", unsafe {
            (self.api.hip_set_device)(self.ordinal)
        })
    }

    pub fn memory(self) -> Result<(usize, usize)> {
        let vram = self.vram_info()?;
        Ok((vram.free_bytes, vram.total_bytes))
    }

    pub(crate) fn check(self, operation: &'static str, code: i32) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: HIP returns an immutable, NUL-terminated string for an error code.
        let reason = unsafe { CStr::from_ptr((self.api.hip_get_error_string)(code)) };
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
    functions: Mutex<HashMap<String, usize>>,
    fp32_raw: Mutex<Option<Handle>>,
}

// SAFETY: The module has exclusive ownership and is scoped to the selected device.
unsafe impl Send for Module {}
// SAFETY: module function lookup is synchronized by the HIP runtime.
unsafe impl Sync for Module {}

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
            let code =
                unsafe { (device.api.hip_module_load_data)(&mut raw, image.data.as_ptr().cast()) };
            if code == 0 {
                return Ok(Self {
                    device,
                    raw,
                    no_matmul: image.no_matmul,
                    functions: Mutex::new(HashMap::new()),
                    fp32_raw: Mutex::new(None),
                });
            }
            // SAFETY: HIP returns an immutable, NUL-terminated error string.
            let reason = unsafe { CStr::from_ptr((device.api.hip_get_error_string)(code)) };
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

    pub fn tiling(device: Device) -> Result<Self> {
        Self::load_images(device, TILING_IMAGES, "HIP tiling")
    }

    fn load_aux_image(&self, images: &[KernelImage], what: &str) -> Result<Handle> {
        if images.is_empty() {
            return Err(Error::Load(format!(
                "No {what} HIP code images were built for this device"
            )));
        }
        self.device.select()?;
        let mut errors = Vec::with_capacity(images.len());
        for image in images {
            let mut raw = ptr::null_mut();
            // SAFETY: image.data is an embedded code object that lives for the program.
            let code = unsafe {
                (self.device.api.hip_module_load_data)(&mut raw, image.data.as_ptr().cast())
            };
            if code == 0 {
                return Ok(raw);
            }
            // SAFETY: HIP returns an immutable, NUL-terminated error string.
            let reason = unsafe { CStr::from_ptr((self.device.api.hip_get_error_string)(code)) };
            errors.push(format!(
                "{}: {} ({code})",
                image.arch,
                reason.to_string_lossy()
            ));
        }
        Err(Error::Load(format!(
            "Could not load a {what} HIP code image for this device: {}",
            errors.join("; ")
        )))
    }

    fn fp32_module(&self) -> Result<Handle> {
        let mut slot = self.fp32_raw.lock().expect("FP32 module cache");
        if let Some(raw) = *slot {
            return Ok(raw);
        }
        let raw = self.load_aux_image(FP32_COMMON_IMAGES, "common FP32")?;
        *slot = Some(raw);
        Ok(raw)
    }

    pub fn bind_kernel(&self, name: &CStr) -> Result<KernelHandle> {
        let key = name.to_string_lossy().into_owned();
        if let Some(&cached) = self.functions.lock().expect("kernel cache").get(&key) {
            return Ok(KernelHandle {
                raw: cached as Handle,
            });
        }
        let is_fp32 = key.starts_with("pgrt_f32_");
        let module = if is_fp32 {
            self.fp32_module()?
        } else {
            self.raw
        };
        self.device.select()?;
        let mut raw = ptr::null_mut();
        // SAFETY: The module and NUL-terminated name are live for the call.
        self.device
            .check("hipModuleGetFunction", unsafe {
                (self.device.api.hip_module_get_function)(&mut raw, module, name.as_ptr())
            })
            .map_err(|error| Error::Load(format!("Could not bind HIP kernel {name:?}: {error}")))?;
        self.functions
            .lock()
            .expect("kernel cache")
            .insert(key, raw as usize);
        Ok(KernelHandle { raw })
    }

    pub fn no_matmul(&self) -> bool {
        self.no_matmul
    }

    pub fn kernel(&self, name: &CStr) -> Result<Kernel<'_>> {
        let raw = self.bind_kernel(name)?.raw;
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
            unsafe { (self.device.api.hip_module_unload)(self.raw) };
            if let Some(raw) = *self.fp32_raw.lock().expect("FP32 module cache") {
                // SAFETY: The auxiliary module was loaded on this device and belongs to Self.
                unsafe { (self.device.api.hip_module_unload)(raw) };
            }
        }
    }
}

/// Cached function handle resolved from a [`Module`].
///
/// The module that produced it must stay live while the handle is launched;
/// [`Stream::launch_handle`] takes that module, enforcing the lifetime at call sites.
#[derive(Clone, Copy)]
pub struct KernelHandle {
    raw: Handle,
}

// SAFETY: The handle is an opaque module-scoped value; launching selects its
// owning module's device and requires the module to outlive the launch.
unsafe impl Send for KernelHandle {}
// SAFETY: Handles are immutable identifiers; driver calls are externally synchronized.
unsafe impl Sync for KernelHandle {}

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
    pub fn raw(&self) -> Handle {
        self.raw
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn wait_event(&self, event: &Event) -> Result<()> {
        self.device.select()?;
        // SAFETY: Event and stream belong to the same device and are live.
        self.device.check("hipStreamWaitEvent", unsafe {
            (self.device.api.hip_stream_wait_event)(self.raw, event.raw, HIP_STREAM_DEFAULT)
        })
    }

    pub fn new(device: Device) -> Result<Self> {
        device.select()?;
        let mut raw = ptr::null_mut();
        // SAFETY: HIP writes the stream to a live local.
        device.check("hipStreamCreateWithFlags", unsafe {
            (device.api.hip_stream_create_with_flags)(&mut raw, HIP_STREAM_NON_BLOCKING)
        })?;
        Ok(Self { device, raw })
    }

    pub fn synchronize(&self) -> Result<()> {
        self.device.select()?;
        // SAFETY: The stream is live and its owning device is selected.
        self.device.check("hipStreamSynchronize", unsafe {
            (self.device.api.hip_stream_synchronize)(self.raw)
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
            (self.device.api.hip_module_launch_kernel)(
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

    /// Launch a handle previously resolved from `module`.
    ///
    /// # Safety
    /// Same requirements as [`Stream::launch`], and `module` must be the module
    /// that produced `kernel` and must stay live through execution.
    pub unsafe fn launch_handle(
        &self,
        module: &Module,
        kernel: KernelHandle,
        grid: [u32; 3],
        block: [u32; 3],
        args: &mut [Handle],
    ) -> Result<()> {
        assert_eq!(module.device.ordinal, self.device.ordinal);
        // SAFETY: The caller supplies valid argument storage and guarantees GPU lifetimes.
        self.device.check("hipModuleLaunchKernel", unsafe {
            (self.device.api.hip_module_launch_kernel)(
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
            (self.device.api.hip_stream_begin_capture)(
                self.raw,
                HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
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
            (self.device.api.hip_graph_instantiate)(
                &mut raw,
                graph.raw,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            )
        })?;
        let upload = self.device.check("hipGraphUpload", unsafe {
            (self.device.api.hip_graph_upload)(raw, self.raw)
        });
        if let Err(error) = upload {
            if self.device.select().is_ok() {
                // SAFETY: raw is a valid graph executable created above.
                unsafe { (self.device.api.hip_graph_exec_destroy)(raw) };
            }
            return Err(error);
        }
        let sync = self.device.check("hipStreamSynchronize", unsafe {
            (self.device.api.hip_stream_synchronize)(self.raw)
        });
        if let Err(error) = sync {
            if self.device.select().is_ok() {
                // SAFETY: raw is a valid graph executable created above.
                unsafe { (self.device.api.hip_graph_exec_destroy)(raw) };
            }
            return Err(error);
        }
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
            unsafe { (self.device.api.hip_stream_destroy)(self.raw) };
        }
    }
}

pub struct Event {
    device: Device,
    raw: Handle,
}

// SAFETY: The event is an opaque handle and operations select its device.
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    pub fn new(device: Device, disable_timing: bool) -> Result<Self> {
        device.select()?;
        let mut raw = ptr::null_mut();
        let flags = if disable_timing {
            HIP_EVENT_DISABLE_TIMING
        } else {
            HIP_EVENT_DEFAULT
        };
        // SAFETY: HIP writes the new event to a live local.
        device.check("hipEventCreateWithFlags", unsafe {
            (device.api.hip_event_create_with_flags)(&mut raw, flags)
        })?;
        Ok(Self { device, raw })
    }

    pub fn record(&self, stream: &Stream) -> Result<()> {
        assert_eq!(self.device.ordinal, stream.device.ordinal);
        self.device.select()?;
        // SAFETY: Event and stream are live on the same device.
        self.device.check("hipEventRecord", unsafe {
            (self.device.api.hip_event_record)(self.raw, stream.raw)
        })
    }

    pub fn synchronize(&self) -> Result<()> {
        self.device.select()?;
        // SAFETY: The event handle is live.
        self.device.check("hipEventSynchronize", unsafe {
            (self.device.api.hip_event_synchronize)(self.raw)
        })
    }

    pub fn wait_in(&self, stream: &Stream) -> Result<()> {
        stream.wait_event(self)
    }

    pub fn elapsed_ms_since(&self, start: &Event) -> Result<f32> {
        assert_eq!(self.device.ordinal, start.device.ordinal);
        self.device.select()?;
        let mut elapsed = 0.0f32;
        // SAFETY: Both events are live and belong to the selected device.
        self.device.check("hipEventElapsedTime", unsafe {
            (self.device.api.hip_event_elapsed_time)(&mut elapsed, start.raw, self.raw)
        })?;
        Ok(elapsed)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if self.device.select().is_ok() {
            // SAFETY: The event belongs to Self and the selected device.
            unsafe { (self.device.api.hip_event_destroy)(self.raw) };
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
        let status = unsafe { (device.api.hip_stream_end_capture)(self.stream.raw, &mut raw) };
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
            unsafe { (self.device.api.hip_graph_destroy)(self.raw) };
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
            (self.device.api.hip_graph_launch)(self.raw, stream.raw)
        })
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if self.device.select().is_ok() {
            // SAFETY: This executable belongs to Self and is released once.
            unsafe { (self.device.api.hip_graph_exec_destroy)(self.raw) };
        }
    }
}
