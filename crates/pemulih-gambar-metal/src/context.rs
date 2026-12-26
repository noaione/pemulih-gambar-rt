//! Metal device context, command queue, shader library, pipeline cache, and buffers.

use std::collections::HashMap;
use std::ptr::NonNull;

use dispatch2::DispatchData;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLibrary,
    MTLResourceOptions, MTLSize,
};

use crate::{DeviceInfo, MetalError, Result, device_info, open_device};

/// Embedded AOT-compiled Metal IR library for baseline (MSL 3.1) kernels.
pub const METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
/// Embedded separate Metal 4 MPP TensorOps library (may be empty if SDK lacks MSL 4.0).
pub const MPP_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mpp.metallib"));

/// A retained Metal buffer allocated in shared memory on Apple Silicon.
pub struct Buffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    bytes: usize,
}

// SAFETY: Metal buffers are owned by `Buffer` and only mutated through `&mut self`
// after GPU completion synchronization.
unsafe impl Send for Buffer {}

impl Buffer {
    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn contents(&self) -> &[u8] {
        if self.bytes == 0 {
            return &[];
        }
        let ptr = self.raw.contents().as_ptr().cast::<u8>();
        // SAFETY: `self.raw` is a StorageModeShared buffer of length >= `self.bytes`.
        unsafe { std::slice::from_raw_parts(ptr, self.bytes) }
    }

    pub fn contents_mut(&mut self) -> &mut [u8] {
        if self.bytes == 0 {
            return &mut [];
        }
        let ptr = self.raw.contents().as_ptr().cast::<u8>();
        // SAFETY: `self.raw` is a StorageModeShared buffer of length >= `self.bytes`,
        // exclusively borrowed by `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(ptr, self.bytes) }
    }
}

/// One Metal device, command queue, compiled library, and cached compute pipelines.
pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    mpp_library: Option<Retained<ProtocolObject<dyn MTLLibrary>>>,
    pipelines: HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    pub info: DeviceInfo,
}

// SAFETY: `MTLDevice`, `MTLCommandQueue`, `MTLLibrary`, and `MTLComputePipelineState` are
// thread-safe per Metal documentation; `&mut self` guards the pipeline cache map.
unsafe impl Send for MetalContext {}

impl MetalContext {
    pub fn open(device_id: i32) -> Result<Self> {
        autoreleasepool(|_| {
            let device = open_device(device_id)?;
            let info = device_info(device_id.max(0) as usize, &device);
            let queue = device.newCommandQueue().ok_or_else(|| {
                MetalError::Runtime("Failed to create Metal command queue".into())
            })?;
            let data = DispatchData::from_static_bytes(METALLIB);
            let library = device.newLibraryWithData_error(&data).map_err(|err| {
                MetalError::Runtime(format!("Failed to load Metal shader library: {err}"))
            })?;
            let mpp_library = if info.supports_metal4 && !MPP_METALLIB.is_empty() {
                let mpp_data = DispatchData::from_static_bytes(MPP_METALLIB);
                device.newLibraryWithData_error(&mpp_data).ok()
            } else {
                None
            };
            Ok(Self {
                device,
                queue,
                library,
                mpp_library,
                pipelines: HashMap::new(),
                info,
            })
        })
    }

    pub fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }

    pub fn current_allocated_size(&self) -> u64 {
        self.device.currentAllocatedSize() as u64
    }

    pub fn recommended_max_working_set_size(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    pub fn vram_info(&self) -> crate::VramInfo {
        let total_bytes = self.recommended_max_working_set_size();
        let used_bytes = self.current_allocated_size();
        crate::VramInfo {
            free_bytes: total_bytes.saturating_sub(used_bytes),
            total_bytes,
        }
    }

    pub fn new_buffer(&self, bytes: usize) -> Result<Buffer> {
        self.new_buffer_mode(bytes, MTLResourceOptions::StorageModeShared)
    }

    pub fn new_private_buffer(&self, bytes: usize) -> Result<Buffer> {
        self.new_buffer_mode(bytes, MTLResourceOptions::StorageModePrivate)
    }

    fn new_buffer_mode(&self, bytes: usize, options: MTLResourceOptions) -> Result<Buffer> {
        let alloc_bytes = bytes.max(16);
        let limit = self.device.maxBufferLength();
        if alloc_bytes > limit {
            return Err(MetalError::OutOfMemory(format!(
                "Requested Metal buffer ({alloc_bytes} bytes) exceeds device maxBufferLength ({limit} bytes)"
            )));
        }
        let raw = self
            .device
            .newBufferWithLength_options(alloc_bytes, options)
            .ok_or_else(|| {
                MetalError::OutOfMemory(format!(
                    "Failed to allocate Metal buffer ({alloc_bytes} bytes)"
                ))
            })?;
        Ok(Buffer {
            raw,
            bytes: alloc_bytes,
        })
    }

    pub fn new_private_buffer_with_data(&self, data: &[u8]) -> Result<Buffer> {
        let staging = self.new_buffer_with_data(data)?;
        let dst = self.new_private_buffer(data.len())?;
        self.submit_and_wait(|cmd| {
            let blit = cmd.blitCommandEncoder().ok_or_else(|| {
                MetalError::Runtime("Failed to create Metal blit command encoder".into())
            })?;
            // SAFETY: staging and dst remain alive until submit_and_wait returns.
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    staging.raw(),
                    0,
                    dst.raw(),
                    0,
                    data.len(),
                );
            }
            blit.endEncoding();
            Ok(())
        })?;
        Ok(dst)
    }

    pub fn new_buffer_with_data(&self, data: &[u8]) -> Result<Buffer> {
        let mut buf = self.new_buffer(data.len())?;
        if !data.is_empty() {
            buf.contents_mut()[..data.len()].copy_from_slice(data);
        }
        Ok(buf)
    }

    pub fn supports_tensor_ops(&self) -> bool {
        self.mpp_library.is_some()
    }

    /// Looks up or compiles a compute pipeline state by entry point name.
    pub fn pipeline(
        &mut self,
        name: &'static str,
    ) -> Result<&ProtocolObject<dyn MTLComputePipelineState>> {
        if !self.pipelines.contains_key(name) {
            let lib = if name.contains("_mpp_") {
                self.mpp_library.as_ref().ok_or_else(|| {
                    MetalError::Unsupported(format!(
                        "Metal 4 MPP TensorOps library is unavailable for '{name}'"
                    ))
                })?
            } else {
                &self.library
            };
            let state = autoreleasepool(|_| {
                let ns_name = NSString::from_str(name);
                let function = lib.newFunctionWithName(&ns_name).ok_or_else(|| {
                    MetalError::Runtime(format!("Metal kernel function not found: {name}"))
                })?;
                self.device
                    .newComputePipelineStateWithFunction_error(&function)
                    .map_err(|err| {
                        MetalError::Runtime(format!(
                            "Failed to create Metal pipeline '{name}': {err}"
                        ))
                    })
            })?;
            self.pipelines.insert(name, state);
        }
        Ok(self.pipelines.get(name).expect("inserted above"))
    }

    /// Records commands inside an autorelease pool, submits once, and waits for completion.
    pub fn submit_and_wait<F>(&self, record: F) -> Result<()>
    where
        F: FnOnce(&ProtocolObject<dyn MTLCommandBuffer>) -> Result<()>,
    {
        autoreleasepool(|_| {
            let cmd = self.queue.commandBuffer().ok_or_else(|| {
                MetalError::Runtime("Failed to create Metal command buffer".into())
            })?;
            record(&cmd)?;
            cmd.commit();
            cmd.waitUntilCompleted();
            if cmd.status() == MTLCommandBufferStatus::Error {
                let detail = cmd
                    .error()
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "unknown error".into());
                return Err(MetalError::Runtime(format!(
                    "Metal command buffer failed: {detail}"
                )));
            }
            Ok(())
        })
    }

    /// Records commands inside an autorelease pool, submits once, waits, and returns GPU ms.
    pub fn submit_and_time<F>(&self, record: F) -> Result<f64>
    where
        F: FnOnce(&ProtocolObject<dyn MTLCommandBuffer>) -> Result<()>,
    {
        autoreleasepool(|_| {
            let cmd = self.queue.commandBuffer().ok_or_else(|| {
                MetalError::Runtime("Failed to create Metal command buffer".into())
            })?;
            record(&cmd)?;
            cmd.commit();
            cmd.waitUntilCompleted();
            if cmd.status() == MTLCommandBufferStatus::Error {
                let detail = cmd
                    .error()
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "unknown error".into());
                return Err(MetalError::Runtime(format!(
                    "Metal command buffer failed: {detail}"
                )));
            }
            Ok((cmd.GPUEndTime() - cmd.GPUStartTime()) * 1000.0)
        })
    }

    /// Zero-fills a byte range on `buf` using a blit command encoder.
    pub fn fill_zero(cmd: &ProtocolObject<dyn MTLCommandBuffer>, buf: &Buffer, offset: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let blit = cmd.blitCommandEncoder().ok_or_else(|| {
            MetalError::Runtime("Failed to create Metal blit command encoder".into())
        })?;
        blit.fillBuffer_range_value(buf.raw(), NSRange::new(offset, len), 0);
        blit.endEncoding();
        Ok(())
    }

    /// Dispatches a compute kernel with `buffer(0..=3)` and inline `bytes` at `buffer(4)`.
    ///
    /// # Safety
    /// Callers must ensure buffers outlive command buffer execution and indices are in bounds.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dispatch_with_bytes<P: Copy>(
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[&ProtocolObject<dyn MTLBuffer>],
        push: &P,
        threadgroups: [usize; 3],
        threads_per_group: [usize; 3],
    ) {
        encoder.setComputePipelineState(pipeline);
        for (index, buffer) in buffers.iter().enumerate() {
            // SAFETY: caller ensures buffer lifetimes cover command execution.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(*buffer), 0, index);
            }
        }
        let ptr = NonNull::from(push).cast::<std::ffi::c_void>();
        // SAFETY: `push` is Copy and copied inline by Metal during encoding.
        unsafe {
            encoder.setBytes_length_atIndex(ptr, size_of::<P>(), buffers.len());
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: threadgroups[0],
                height: threadgroups[1],
                depth: threadgroups[2],
            },
            MTLSize {
                width: threads_per_group[0],
                height: threads_per_group[1],
                depth: threads_per_group[2],
            },
        );
    }
}
