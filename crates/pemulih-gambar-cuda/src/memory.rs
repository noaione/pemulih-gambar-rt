pub use pemulih_gambar_common::float_to_half;

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use crate::context::{ContextScope, check_cuda};
use crate::error::{CudaError, Result};
use crate::loader::CudaRuntime;
use crate::sys::cuda::{CUDA_SUCCESS, CUcontext, CUdevice, CUdeviceptr, CUstream, CUuuid};
use crate::sys::nvml::NvmlMemory;

#[derive(Debug, Clone, Copy, Default)]
pub struct VramInfo {
    pub free_bytes: usize,
    pub total_bytes: usize,
}

pub fn device_used_bytes() -> Result<u64> {
    let api = CudaRuntime::driver()?;
    let (mut available, mut total) = (0usize, 0usize);
    check_cuda(
        unsafe { (api.cu_mem_get_info)(&mut available, &mut total) },
        "cuMemGetInfo",
    )?;
    Ok((total.saturating_sub(available)) as u64)
}

pub fn device_vram_info(device: CUdevice) -> Result<VramInfo> {
    let api = CudaRuntime::driver()?;
    let (mut free_bytes, mut total_bytes) = (0usize, 0usize);
    check_cuda(
        unsafe { (api.cu_mem_get_info)(&mut free_bytes, &mut total_bytes) },
        "cuMemGetInfo",
    )?;
    if let Some(nvml) = CudaRuntime::nvml() {
        let mut uuid = CUuuid::default();
        if unsafe { (api.cu_device_get_uuid)(&mut uuid, device) } == CUDA_SUCCESS {
            let b = uuid.bytes;
            let text = std::ffi::CString::new(format!(
                "GPU-{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
            ))
            .ok();
            if let Some(uuid_c) = text {
                let mut handle: *mut c_void = ptr::null_mut();
                if unsafe { (nvml.handle_by_uuid)(uuid_c.as_ptr(), &mut handle) } == 0
                    && !handle.is_null()
                {
                    let mut mem = NvmlMemory::default();
                    if unsafe { (nvml.memory_info)(handle, &mut mem) } == 0 {
                        free_bytes =
                            free_bytes.min(usize::try_from(mem.free).unwrap_or(usize::MAX));
                    }
                }
            }
        }
    }
    Ok(VramInfo {
        free_bytes,
        total_bytes,
    })
}

pub fn require_device_memory(required: usize, what: &'static str, device: CUdevice) -> Result<()> {
    if required == 0 {
        return Ok(());
    }
    let info = device_vram_info(device)?;
    if required > info.free_bytes {
        return Err(CudaError::OutOfMemory { operation: what });
    }
    Ok(())
}

/// RAII device memory allocation bound to its owning CUDA context.
pub struct DeviceBuffer {
    context: CUcontext,
    ptr: CUdeviceptr,
    bytes: usize,
}

impl DeviceBuffer {
    pub const fn empty(context: CUcontext) -> Self {
        Self {
            context,
            ptr: 0,
            bytes: 0,
        }
    }

    pub fn alloc(
        context: CUcontext,
        device: CUdevice,
        bytes: usize,
        what: &'static str,
    ) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self::empty(context));
        }
        let _scope = ContextScope::push(context)?;
        require_device_memory(bytes, what, device)?;
        let api = CudaRuntime::driver()?;
        let mut ptr: CUdeviceptr = 0;
        check_cuda(unsafe { (api.cu_mem_alloc)(&mut ptr, bytes) }, what)?;
        Ok(Self {
            context,
            ptr,
            bytes,
        })
    }

    pub fn alloc_unchecked(context: CUcontext, bytes: usize, what: &'static str) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self::empty(context));
        }
        let _scope = ContextScope::push(context)?;
        let api = CudaRuntime::driver()?;
        let mut ptr: CUdeviceptr = 0;
        check_cuda(unsafe { (api.cu_mem_alloc)(&mut ptr, bytes) }, what)?;
        Ok(Self {
            context,
            ptr,
            bytes,
        })
    }

    pub fn upload(&self, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let api = CudaRuntime::driver()?;
        check_cuda(
            unsafe { (api.cu_memcpy_h_to_d)(self.ptr, data.as_ptr().cast(), data.len()) },
            "cuMemcpyHtoD",
        )
    }

    pub fn upload_at(&self, offset: usize, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let api = CudaRuntime::driver()?;
        check_cuda(
            unsafe {
                (api.cu_memcpy_h_to_d)(self.ptr + offset as u64, data.as_ptr().cast(), data.len())
            },
            "cuMemcpyHtoD",
        )
    }

    pub fn upload_async(&self, data: &[u8], stream: CUstream) -> Result<()> {
        memcpy_h_to_d_async(self.ptr, data, stream)
    }

    pub fn download_async(&self, dst: &mut [u8], stream: CUstream) -> Result<()> {
        memcpy_d_to_h_async(dst, self.ptr, stream)
    }

    pub fn ensure_scratch(&mut self, stream: CUstream, required: usize) -> Result<bool> {
        if required <= self.bytes {
            return Ok(true);
        }
        let api = CudaRuntime::driver()?;
        let mut owner: CUcontext = CUcontext::NULL;
        check_cuda(
            unsafe { (api.cu_stream_get_ctx)(stream, &mut owner) },
            "cuStreamGetCtx",
        )?;
        let _scope = ContextScope::push(owner)?;
        check_cuda(
            unsafe { (api.cu_stream_synchronize)(stream) },
            "cuStreamSynchronize",
        )?;
        if self.ptr != 0 {
            check_cuda(unsafe { (api.cu_mem_free)(self.ptr) }, "cuMemFree")?;
            self.ptr = 0;
            self.bytes = 0;
        }
        let mut dev = 0;
        check_cuda(
            unsafe { (api.cu_ctx_get_device)(&mut dev) },
            "cuCtxGetDevice",
        )?;
        if required > device_vram_info(dev)?.free_bytes {
            return Ok(false);
        }
        let mut ptr: CUdeviceptr = 0;
        let status = unsafe { (api.cu_mem_alloc)(&mut ptr, required) };
        if status == crate::sys::cuda::CUDA_ERROR_OUT_OF_MEMORY {
            return Ok(false);
        }
        check_cuda(status, "cuMemAlloc")?;
        self.context = owner;
        self.ptr = ptr;
        self.bytes = required;
        Ok(true)
    }

    pub const fn as_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    pub const fn len(&self) -> usize {
        self.bytes
    }

    pub const fn is_empty(&self) -> bool {
        self.bytes == 0
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr != 0
            && let Ok(api) = CudaRuntime::driver()
        {
            let _scope = ContextScope::push(self.context);
            unsafe {
                (api.cu_mem_free)(self.ptr);
            }
        }
    }
}

/// Activation buffers that a session shares with its clones. They run one after the other, and none
/// keeps anything in these buffers between runs.
#[derive(Default)]
pub struct SharedBuffers(Mutex<HashMap<usize, Weak<DeviceBuffer>>>);

impl SharedBuffers {
    /// The live buffer of `slot` if it holds `bytes`, else a new one that later calls can share.
    pub fn alloc(
        &self,
        context: CUcontext,
        device: CUdevice,
        slot: usize,
        bytes: usize,
        what: &'static str,
    ) -> Result<Arc<DeviceBuffer>> {
        let mut slots = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(buffer) = slots.get(&slot).and_then(Weak::upgrade)
            && buffer.len() >= bytes
        {
            return Ok(buffer);
        }
        let buffer = Arc::new(DeviceBuffer::alloc(context, device, bytes, what)?);
        slots.insert(slot, Arc::downgrade(&buffer));
        Ok(buffer)
    }
}

/// Enqueues a copy of `src` to device address `dst` on `stream`.
///
/// The copy may still read `src` after this returns: synchronize `stream`
/// before `src` is dropped or written.
pub fn memcpy_h_to_d_async(dst: CUdeviceptr, src: &[u8], stream: CUstream) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let api = CudaRuntime::driver()?;
    check_cuda(
        unsafe { (api.cu_memcpy_h_to_d_async)(dst, src.as_ptr().cast(), src.len(), stream) },
        "cuMemcpyHtoDAsync",
    )
}

/// Enqueues a copy of `dst.len()` bytes from device address `src` into `dst`.
///
/// The copy may still write `dst` after this returns: synchronize `stream`
/// before `dst` is read, dropped or reused.
pub fn memcpy_d_to_h_async(dst: &mut [u8], src: CUdeviceptr, stream: CUstream) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let api = CudaRuntime::driver()?;
    check_cuda(
        unsafe { (api.cu_memcpy_d_to_h_async)(dst.as_mut_ptr().cast(), src, dst.len(), stream) },
        "cuMemcpyDtoHAsync",
    )
}

pub fn memcpy_d_to_d_async(
    dst: CUdeviceptr,
    src: CUdeviceptr,
    bytes: usize,
    stream: CUstream,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let api = CudaRuntime::driver()?;
    check_cuda(
        unsafe { (api.cu_memcpy_d_to_d_async)(dst, src, bytes, stream) },
        "cuMemcpyDtoDAsync",
    )
}

pub fn memset_d8_async(dst: CUdeviceptr, value: u8, count: usize, stream: CUstream) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let api = CudaRuntime::driver()?;
    check_cuda(
        unsafe { (api.cu_memset_d8_async)(dst, value, count, stream) },
        "cuMemsetD8Async",
    )
}

pub fn memset_d16_async(
    dst: CUdeviceptr,
    value: u16,
    count: usize,
    stream: CUstream,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let api = CudaRuntime::driver()?;
    check_cuda(
        unsafe { (api.cu_memset_d16_async)(dst, value, count, stream) },
        "cuMemsetD16Async",
    )
}

pub fn memset_d32_async(
    dst: CUdeviceptr,
    value: u32,
    count: usize,
    stream: CUstream,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let api = CudaRuntime::driver()?;
    check_cuda(
        unsafe { (api.cu_memset_d32_async)(dst, value, count, stream) },
        "cuMemsetD32Async",
    )
}

/// RAII pinned host memory buffer allocated via `cuMemAllocHost`.
pub struct PinnedBuffer {
    ptr: *mut c_void,
    bytes: usize,
}

// SAFETY: the pinned host allocation is owned exclusively by this value and is only
// reached through `&self`/`&mut self`, so moving the owner between threads is sound.
unsafe impl Send for PinnedBuffer {}

impl PinnedBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                bytes: 0,
            });
        }
        let api = CudaRuntime::driver()?;
        let mut ptr: *mut c_void = ptr::null_mut();
        check_cuda(
            unsafe { (api.cu_mem_alloc_host)(&mut ptr, bytes) },
            "cuMemAllocHost",
        )?;
        Ok(Self { ptr, bytes })
    }

    pub const fn as_ptr(&self) -> *const c_void {
        self.ptr
    }

    pub const fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
    }

    pub const fn len(&self) -> usize {
        self.bytes
    }

    pub const fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.bytes == 0 || self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.bytes) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.bytes == 0 || self.ptr.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<u8>(), self.bytes) }
        }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null()
            && let Ok(api) = CudaRuntime::driver()
        {
            unsafe {
                (api.cu_mem_free_host)(self.ptr);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_buffers_reuse_live_buffers_that_fit() {
        let shared = SharedBuffers::default();
        let base = Arc::new(DeviceBuffer {
            context: CUcontext::NULL,
            ptr: 0,
            bytes: 100,
        });
        let insert = |slot| shared.0.lock().unwrap().insert(slot, Arc::downgrade(&base));
        insert(0);
        let alloc = |slot, bytes| shared.alloc(CUcontext::NULL, 0, slot, bytes, "test");
        assert!(Arc::ptr_eq(&alloc(0, 100).unwrap(), &base));
        assert!(!Arc::ptr_eq(&alloc(1, 0).unwrap(), &base));
        drop(base);
        assert_eq!(alloc(0, 0).unwrap().len(), 0);
    }
}
