//! Device allocations, pinned staging, and host/device copies.

use std::ffi::c_void;
use std::ptr::{self, NonNull};

use crate::sys::hip::{HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE, Handle};
use crate::{Device, Result, Stream};

/// Free and total device memory in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VramInfo {
    pub free_bytes: usize,
    pub total_bytes: usize,
}

pub fn device_vram_info(device: Device) -> Result<VramInfo> {
    device.vram_info()
}

pub fn device_used_bytes(device: Device) -> Result<u64> {
    device.used_bytes()
}

pub fn require_device_memory(required: usize, what: &'static str, device: Device) -> Result<()> {
    if required == 0 {
        return Ok(());
    }
    let info = device.vram_info()?;
    if required > info.free_bytes {
        return Err(crate::Error::Status {
            operation: what,
            code: crate::sys::hip::HIP_ERROR_OUT_OF_MEMORY,
            reason: "not enough free device memory".into(),
        });
    }
    Ok(())
}

pub struct DeviceBuffer {
    device: Device,
    ptr: NonNull<c_void>,
    bytes: usize,
}

// SAFETY: Ownership is exclusive. Operations select the owning device, and
// access to device memory through the pointer is only possible in unsafe code.
unsafe impl Send for DeviceBuffer {}
// SAFETY: device pointers are opaque and all access is externally synchronized.
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn new(device: Device, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                device,
                ptr: NonNull::dangling(),
                bytes: 0,
            });
        }
        device.select()?;
        let mut ptr = ptr::null_mut();
        // SAFETY: HIP writes the allocation pointer to a live local.
        device.check("hipMalloc", unsafe {
            (device.api.hip_malloc)(&mut ptr, bytes)
        })?;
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
            (self.device.api.hip_memcpy)(
                self.as_ptr(),
                data.as_ptr().cast(),
                data.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        })
    }

    pub fn upload_at(&mut self, offset: usize, data: &[u8]) -> Result<()> {
        assert!(offset <= self.bytes && data.len() <= self.bytes - offset);
        self.device.select()?;
        // SAFETY: The source and destination ranges are valid for the copy.
        self.device.check("hipMemcpy", unsafe {
            (self.device.api.hip_memcpy)(
                self.at(offset),
                data.as_ptr().cast(),
                data.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        })
    }

    pub fn capacity(&self) -> usize {
        self.bytes
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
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
        if self.bytes != 0 && self.device.select().is_ok() {
            // SAFETY: This allocation belongs to this buffer.
            unsafe { (self.device.api.hip_free)(self.as_ptr()) };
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
        if bytes == 0 {
            return Ok(Self {
                device,
                ptr: NonNull::dangling(),
                bytes: 0,
            });
        }
        device.select()?;
        let mut ptr = ptr::null_mut();
        // SAFETY: HIP writes the allocation pointer to a live local.
        device.check("hipHostMalloc", unsafe {
            (device.api.hip_host_malloc)(&mut ptr, bytes, 0)
        })?;
        Ok(Self {
            device,
            ptr: NonNull::new(ptr).expect("nonempty pinned HIP allocation"),
            bytes,
        })
    }

    pub fn capacity(&self) -> usize {
        self.bytes
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// # Safety
    /// No GPU work may access this buffer during the write.
    pub unsafe fn write(&mut self, bytes: &[u8]) {
        assert!(bytes.len() <= self.bytes);
        // SAFETY: The destination capacity covers the source slice and the caller excludes DMA.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), self.as_ptr().cast(), bytes.len()) };
    }

    /// # Safety
    /// All bytes in the buffer must be initialized and any writes must have completed.
    pub unsafe fn read(&self, bytes: &mut [u8]) {
        assert!(bytes.len() <= self.bytes);
        // SAFETY: The destination capacity covers the source slice and DMA is idle.
        unsafe { ptr::copy_nonoverlapping(self.as_ptr().cast(), bytes.as_mut_ptr(), bytes.len()) };
    }

    fn as_ptr(&self) -> Handle {
        self.ptr.as_ptr()
    }

    /// Pinned host slice for one completed copy.
    ///
    /// # Safety
    /// No GPU copy may access this buffer while the slice is alive.
    pub unsafe fn as_slice(&self, offset: usize, bytes: usize) -> &[u8] {
        assert!(offset <= self.bytes && bytes <= self.bytes - offset);
        // SAFETY: The range is initialized and not concurrently accessed by DMA.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().cast::<u8>().add(offset), bytes) }
    }

    /// Mutable pinned host slice for one pending copy.
    ///
    /// # Safety
    /// No GPU copy may access this buffer while the slice is alive.
    pub unsafe fn as_mut_slice(&mut self, offset: usize, bytes: usize) -> &mut [u8] {
        assert!(offset <= self.bytes && bytes <= self.bytes - offset);
        // SAFETY: The range is writable and not concurrently accessed by DMA.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<u8>().add(offset), bytes) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if self.bytes != 0 && self.device.select().is_ok() {
            // SAFETY: This allocation belongs to this buffer.
            unsafe { (self.device.api.hip_host_free)(self.as_ptr()) };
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
        // SAFETY: The caller guarantees lifetime and ordering.
        unsafe { self.upload_at(destination, 0, source, 0, source.bytes) }
    }

    /// Enqueue a copy from the start of a pinned buffer to an offset in device memory.
    ///
    /// # Safety
    /// The source prefix must be initialized. No conflicting access may occur
    /// until the copy completes. Both buffers must stay live and the stream's
    /// device must be selected.
    pub unsafe fn upload_at(
        &self,
        destination: &mut DeviceBuffer,
        destination_offset: usize,
        source: &PinnedBuffer,
        source_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        assert!(
            destination_offset <= destination.bytes
                && bytes <= destination.bytes - destination_offset
        );
        assert!(source_offset <= source.bytes && bytes <= source.bytes - source_offset);
        assert_eq!(destination.device.ordinal, self.device.ordinal);
        // SAFETY: The caller guarantees lifetime and ordering, and sizes match.
        self.device
            .check("hipMemcpyAsync (host to device)", unsafe {
                (self.device.api.hip_memcpy_async)(
                    destination.at(destination_offset),
                    source.as_ptr().cast::<u8>().add(source_offset).cast(),
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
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
        // SAFETY: The caller guarantees lifetime and ordering.
        unsafe { self.download_at(destination, 0, source, 0, source.bytes) }
    }

    /// Enqueue a copy from a device buffer offset to the start of a pinned buffer.
    ///
    /// # Safety
    /// The source range must be initialized. No conflicting access may occur
    /// until the copy completes. Both buffers must stay live and the stream's
    /// device must be selected.
    pub unsafe fn download_at(
        &self,
        destination: &mut PinnedBuffer,
        destination_offset: usize,
        source: &DeviceBuffer,
        source_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        assert!(source_offset <= source.bytes && bytes <= source.bytes - source_offset);
        assert!(
            destination_offset <= destination.bytes
                && bytes <= destination.bytes - destination_offset
        );
        assert_eq!(source.device.ordinal, self.device.ordinal);
        // SAFETY: The caller guarantees lifetime and ordering, and sizes match.
        self.device
            .check("hipMemcpyAsync (device to host)", unsafe {
                (self.device.api.hip_memcpy_async)(
                    destination
                        .as_ptr()
                        .cast::<u8>()
                        .add(destination_offset)
                        .cast(),
                    source.at(source_offset),
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    self.raw,
                )
            })
    }

    /// # Safety
    /// No conflicting access may occur until the operation completes. The
    /// buffer must stay live and the stream's device must be selected.
    pub unsafe fn zero_at(
        &self,
        buffer: &mut DeviceBuffer,
        offset: usize,
        bytes: usize,
    ) -> Result<()> {
        assert!(offset <= buffer.bytes && bytes <= buffer.bytes - offset);
        assert_eq!(buffer.device.ordinal, self.device.ordinal);
        // SAFETY: The caller guarantees lifetime and ordering, and the range fits.
        self.device.check("hipMemsetAsync", unsafe {
            (self.device.api.hip_memset_async)(buffer.at(offset), 0, bytes, self.raw)
        })
    }
}

/// Converts an IEEE-754 f32 to IEEE-754 binary16 with round-to-nearest-even.
pub fn float_to_half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let magnitude = bits & 0x7fff_ffff;
    if magnitude >= 0x7f80_0000 {
        return sign | 0x7c00 | if magnitude > 0x7f80_0000 { 0x0200 } else { 0 };
    }
    if magnitude >= 0x477f_f000 {
        return sign | 0x7c00;
    }
    if magnitude < 0x3880_0000 {
        if magnitude < 0x3300_0000 {
            return sign;
        }
        let exponent = magnitude >> 23;
        let mantissa = (magnitude & 0x007f_ffff) | 0x0080_0000;
        let shift = 126 - exponent;
        let mut result = mantissa >> shift;
        let rest = mantissa & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rest > halfway || (rest == halfway && (result & 1) != 0) {
            result += 1;
        }
        return sign | u16::try_from(result).unwrap_or(0x7c00);
    }
    let mut result = (magnitude - 0x3800_0000) >> 13;
    let rest = magnitude & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && (result & 1) != 0) {
        result += 1;
    }
    sign | u16::try_from(result).unwrap_or(0x7c00)
}
