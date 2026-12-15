pub mod context;
pub mod cublaslt;
pub mod cudnn_graph;
pub mod cufft;
pub mod error;
pub mod kernels;
pub mod loader;
pub mod memory;
pub mod plan_cache;
pub mod sys;

pub use context::{
    ContextScope, CudaEvent, CudaGraphExec, CudaModule, CudaStream, KernelImage, PlanKeyBuilder,
    PrimaryContext, check_cuda, device_uuid, drain_failure, func_num_regs, hash_driver_version,
    hash_plan_environment, launch_kernel, module_function, set_func_max_dynamic_shared_size,
    set_func_max_shared_carveout,
};
pub use cublaslt::{
    CublasLtGemmPlan, CublasLtHandleGuard, CublasLtPreferenceGuard, GemmDesc, GemmIo, MatrixShape,
    check_cublas, cublaslt_version,
};
pub use cudnn_graph::{
    ConvGraphSpec, ConvShape, CudnnBackendPlan, CudnnCandidate, CudnnConvGraph, CudnnConvRun,
    CudnnDescriptor, CudnnHandleGuard, CudnnLegacyConv, SiluFusion, bind_conv_variant, check_cudnn,
    cudnn_backend_execute, cudnn_set_stream, cudnn_version, finalize_cudnn_plan_json,
    restore_cudnn_plan_json, run_cudnn_backend_plan, select_fastest_cudnn_plan,
    time_cudnn_backend_plan,
};
pub use cufft::{CufftPlan, check_cufft, cufft_version, estimate_many_2d};
pub use error::{CudaError, Result};
pub use loader::{CudaRuntime, load_cuda_libraries};
pub use memory::{
    DeviceBuffer, PinnedBuffer, VramInfo, device_used_bytes, device_vram_info, float_to_half,
    memcpy_d_to_d_async, memcpy_d_to_h_async, memcpy_h_to_d_async, memset_d8_async,
    memset_d16_async, memset_d32_async, require_device_memory,
};
pub use plan_cache::{
    ConvChoice, CudaPlanCache, GemmChoice, JsonPlanChoice, PlanCacheStatus, PlanShape,
};

// Every RAII wrapper can move to another thread; only immutable or
// driver-synchronized ones are also Sync. This stops compiling if a field
// change silently drops either guarantee.
const _: () = {
    const fn send<T: Send>() {}
    const fn sync<T: Sync>() {}
    send::<PrimaryContext>();
    send::<CudaModule>();
    send::<CudaStream>();
    send::<CudaEvent>();
    send::<CudaGraphExec>();
    send::<DeviceBuffer>();
    send::<PinnedBuffer>();
    send::<CublasLtHandleGuard>();
    send::<CublasLtPreferenceGuard>();
    send::<CublasLtGemmPlan>();
    send::<CudnnHandleGuard>();
    send::<CudnnDescriptor>();
    send::<CudnnBackendPlan>();
    send::<CudnnConvGraph>();
    send::<CudnnLegacyConv>();
    send::<CufftPlan>();
    sync::<PrimaryContext>();
    sync::<CudaModule>();
    sync::<DeviceBuffer>();
};
