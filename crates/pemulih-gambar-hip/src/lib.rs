//! HIP module, memory, stream, graph, and device-info API backed by a dynamically loaded runtime.

#![cfg(feature = "rocm")]

pub mod error;
pub mod fft;
pub mod loader;
pub mod sys;

mod context;
mod memory;

pub use context::{
    Device, DeviceInfo, Event, GraphExec, KERNELS_STUBBED, Kernel, KernelHandle, Module, Stream,
    device_count, enumerate_devices, has_supported_device,
};
pub use error::{Error, Result};
pub use fft::FftPlan;
pub use loader::{HipRuntime, load_hip_libraries};
pub use memory::{
    DeviceBuffer, PinnedBuffer, VramInfo, device_used_bytes, device_vram_info,
    require_device_memory,
};
pub use pemulih_gambar_common::float_to_half;

// Every RAII wrapper can move to another thread; only immutable or
// driver-synchronized ones are also Sync. This stops compiling if a field
// change silently drops either guarantee.
const _: () = {
    const fn send<T: Send>() {}
    const fn sync<T: Sync>() {}
    send::<Device>();
    send::<DeviceInfo>();
    send::<Module>();
    send::<Stream>();
    send::<GraphExec>();
    send::<Event>();
    send::<DeviceBuffer>();
    send::<PinnedBuffer>();
    send::<FftPlan>();
    sync::<Device>();
    sync::<Module>();
    sync::<Event>();
    sync::<DeviceBuffer>();
    sync::<FftPlan>();
};
