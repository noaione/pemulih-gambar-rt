//! Shared Vulkan execution backends: the NHWC FP16/mixed/FP32 runtime and
//! the legacy scalar baseline for models not yet ported.

pub(in crate::kernels) mod legacy;
pub(in crate::kernels) mod nhwc;

pub(in crate::kernels) use legacy::*;
