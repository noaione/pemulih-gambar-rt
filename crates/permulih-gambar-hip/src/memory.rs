//! Device allocations, pinned staging, and host/device copies.

use std::ffi::c_void;
use std::ptr::{self, NonNull};

use crate::sys::hip::Handle;
use crate::{Device, Result, Stream};

const HOST_TO_DEVICE: i32 = 1;
const DEVICE_TO_HOST: i32 = 2;

pub struct DeviceBuffer {
    device: Device,
    ptr: NonNull<c_void>,
    bytes: usize,
}

// SAFETY: Ownership is exclusive. Operations select the owning device, and
// access to device memory through the pointer is only possible in unsafe code.
unsafe impl Send for DeviceBuffer {}

impl DeviceBuffer {
    pub fn new(device: Device, bytes: usize) -> Result<Self> {
        device.select()?;
        let mut ptr = ptr::null_mut();
        // SAFETY: HIP writes the allocation pointer to a live local.
        device.check("hipMalloc", unsafe { (device.api.malloc)(&mut ptr, bytes) })?;
        Ok(Self {
            device,
            ptr: NonNull::new(ptr).expect("nonempty HIP allocation"),
            bytes,
        })
    }

    pub fn upload(&mut self, data: &[u8]) -> Result<()> {
        assert!(data.len() <= self.bytes);
        self.device.select()?;
        // SAFETY: The source and destination are valid for this synchronous copy.
        self.device.check("hipMemcpy", unsafe {
            (self.device.api.memcpy)(
                self.as_ptr(),
                data.as_ptr().cast(),
                data.len(),
                HOST_TO_DEVICE,
            )
        })
    }

    pub fn as_ptr(&self) -> Handle {
        self.ptr.as_ptr()
    }

    pub fn at(&self, offset: usize) -> Handle {
        assert!(offset <= self.bytes);
        self.as_ptr().wrapping_byte_add(offset)
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.device.select().is_ok() {
            // SAFETY: This allocation belongs to this buffer.
            unsafe { (self.device.api.free)(self.as_ptr()) };
        }
    }
}

pub struct PinnedBuffer {
    device: Device,
    ptr: NonNull<c_void>,
    bytes: usize,
}

// SAFETY: Ownership is exclusive. Asynchronous DMA is governed by the
// unsafe stream copy API, and Rust only mutates the staging memory exclusively.
unsafe impl Send for PinnedBuffer {}

impl PinnedBuffer {
    pub fn new(device: Device, bytes: usize) -> Result<Self> {
        device.select()?;
        let mut ptr = ptr::null_mut();
        // SAFETY: HIP writes the allocation pointer to a live local.
        device.check("hipHostMalloc", unsafe {
            (device.api.host_malloc)(&mut ptr, bytes, 0)
        })?;
        Ok(Self {
            device,
            ptr: NonNull::new(ptr).expect("nonempty pinned HIP allocation"),
            bytes,
        })
    }

    /// # Safety
    /// No GPU work may access this buffer during the write.
    pub unsafe fn write(&mut self, bytes: &[u8]) {
        assert_eq!(bytes.len(), self.bytes);
        // SAFETY: The allocation matches the source size and the caller excludes DMA.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), self.as_ptr().cast(), self.bytes) };
    }

    /// # Safety
    /// All bytes in the buffer must be initialized and any writes must have completed.
    pub unsafe fn read(&self, bytes: &mut [u8]) {
        assert_eq!(bytes.len(), self.bytes);
        // SAFETY: The caller guarantees initialization and excludes active writes.
        unsafe { ptr::copy_nonoverlapping(self.as_ptr().cast(), bytes.as_mut_ptr(), self.bytes) };
    }

    fn as_ptr(&self) -> Handle {
        self.ptr.as_ptr()
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if self.device.select().is_ok() {
            // SAFETY: This allocation belongs to this buffer.
            unsafe { (self.device.api.host_free)(self.as_ptr()) };
        }
    }
}

impl Stream {
    /// # Safety
    /// Both buffers must stay live and must not be accessed concurrently until
    /// the stream completes the copy. The caller must select the stream's device.
    pub unsafe fn upload(
        &self,
        destination: &mut DeviceBuffer,
        source: &PinnedBuffer,
    ) -> Result<()> {
        assert_eq!(destination.bytes, source.bytes);
        assert_eq!(destination.device.ordinal, self.device.ordinal);
        // SAFETY: The caller guarantees lifetime and ordering, and sizes match.
        self.device
            .check("hipMemcpyAsync (host to device)", unsafe {
                (self.device.api.memcpy_async)(
                    destination.as_ptr(),
                    source.as_ptr(),
                    source.bytes,
                    HOST_TO_DEVICE,
                    self.raw,
                )
            })
    }

    /// # Safety
    /// Both buffers must stay live and must not be accessed concurrently until
    /// the stream completes the copy. The caller must select the stream's device.
    pub unsafe fn download(
        &self,
        destination: &mut PinnedBuffer,
        source: &DeviceBuffer,
    ) -> Result<()> {
        assert_eq!(destination.bytes, source.bytes);
        assert_eq!(source.device.ordinal, self.device.ordinal);
        // SAFETY: The caller guarantees lifetime and ordering, and sizes match.
        self.device
            .check("hipMemcpyAsync (device to host)", unsafe {
                (self.device.api.memcpy_async)(
                    destination.as_ptr(),
                    source.as_ptr(),
                    source.bytes,
                    DEVICE_TO_HOST,
                    self.raw,
                )
            })
    }
}
