use std::ffi::{c_char, c_int, c_void};

use crate::sys::cuda::CUstream;

pub type CudnnStatus = c_int;
crate::opaque_handle!(CudnnHandle);
pub type CudnnTensorDescriptor = *mut c_void;
pub type CudnnFilterDescriptor = *mut c_void;
pub type CudnnConvolutionDescriptor = *mut c_void;
pub type CudnnBackendDescriptor = *mut c_void;

pub const CUDNN_STATUS_SUCCESS: CudnnStatus = 0;
pub const CUDNN_STATUS_ALLOC_FAILED: CudnnStatus = 4;
pub const CUDNN_STATUS_NOT_SUPPORTED: CudnnStatus = 3000;
pub const CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN: CudnnStatus = 3001;
pub const CUDNN_STATUS_NOT_SUPPORTED_SHAPE: CudnnStatus = 3002;
pub const CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE: CudnnStatus = 3003;
pub const CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH: CudnnStatus = 3007;

// cudnnDataType_t
pub const CUDNN_DATA_FLOAT: c_int = 0;
pub const CUDNN_DATA_HALF: c_int = 2;

// cudnnTensorFormat_t
pub const CUDNN_TENSOR_NCHW: c_int = 0;
pub const CUDNN_TENSOR_NHWC: c_int = 1;

// cudnnConvolutionMode_t
pub const CUDNN_CROSS_CORRELATION: c_int = 1;

// cudnnConvolutionFwdAlgo_t
pub const CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM: c_int = 0;
pub const CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD: c_int = 6;
pub const CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED: c_int = 7;
pub const CUDNN_CONVOLUTION_FWD_ALGO_COUNT: usize = 8;

// cudnnMathType_t
pub const CUDNN_DEFAULT_MATH: c_int = 0;
pub const CUDNN_TENSOR_OP_MATH: c_int = 1;
pub const CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION: c_int = 2;
pub const CUDNN_FMA_MATH: c_int = 3;

// cudnnPointwiseMode_t
pub const CUDNN_POINTWISE_ADD: c_int = 0;
pub const CUDNN_POINTWISE_RELU_FWD: c_int = 100;
pub const CUDNN_POINTWISE_SWISH_FWD: c_int = 106;

// cudnnBackendHeurMode_t
pub const CUDNN_HEUR_MODE_B: c_int = 1;
pub const CUDNN_HEUR_MODE_FALLBACK: c_int = 2;
pub const CUDNN_HEUR_MODE_A: c_int = 3;

// cudnnBackendNumericalNote_t
pub const CUDNN_NUMERICAL_NOTE_TENSOR_CORE: c_int = 0;
pub const CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS: c_int = 1;
pub const CUDNN_NUMERICAL_NOTE_REDUCED_PRECISION_REDUCTION: c_int = 2;
pub const CUDNN_NUMERICAL_NOTE_TYPE_COUNT: usize = 10;

// cudnnBackendDescriptorType_t
pub const CUDNN_BACKEND_POINTWISE_DESCRIPTOR: c_int = 0;
pub const CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR: c_int = 1;
pub const CUDNN_BACKEND_ENGINE_DESCRIPTOR: c_int = 2;
pub const CUDNN_BACKEND_ENGINECFG_DESCRIPTOR: c_int = 3;
pub const CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR: c_int = 4;
pub const CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR: c_int = 5;
pub const CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR: c_int = 10;
pub const CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR: c_int = 13;
pub const CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR: c_int = 15;
pub const CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR: c_int = 16;
pub const CUDNN_BACKEND_TENSOR_DESCRIPTOR: c_int = 17;

// cudnnBackendAttributeType_t
pub const CUDNN_TYPE_HANDLE: c_int = 0;
pub const CUDNN_TYPE_DATA_TYPE: c_int = 1;
pub const CUDNN_TYPE_BOOLEAN: c_int = 2;
pub const CUDNN_TYPE_INT64: c_int = 3;
pub const CUDNN_TYPE_FLOAT: c_int = 4;
pub const CUDNN_TYPE_VOID_PTR: c_int = 6;
pub const CUDNN_TYPE_CONVOLUTION_MODE: c_int = 7;
pub const CUDNN_TYPE_HEUR_MODE: c_int = 8;
pub const CUDNN_TYPE_NUMERICAL_NOTE: c_int = 11;
pub const CUDNN_TYPE_POINTWISE_MODE: c_int = 14;
pub const CUDNN_TYPE_BACKEND_DESCRIPTOR: c_int = 15;
pub const CUDNN_TYPE_CHAR: c_int = 24;

// cudnnBackendAttributeName_t
pub const CUDNN_ATTR_POINTWISE_MODE: c_int = 0;
pub const CUDNN_ATTR_POINTWISE_MATH_PREC: c_int = 1;
pub const CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE: c_int = 5;
pub const CUDNN_ATTR_POINTWISE_SWISH_BETA: c_int = 8;

pub const CUDNN_ATTR_CONVOLUTION_COMP_TYPE: c_int = 100;
pub const CUDNN_ATTR_CONVOLUTION_CONV_MODE: c_int = 101;
pub const CUDNN_ATTR_CONVOLUTION_DILATIONS: c_int = 102;
pub const CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES: c_int = 103;
pub const CUDNN_ATTR_CONVOLUTION_POST_PADDINGS: c_int = 104;
pub const CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS: c_int = 105;
pub const CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS: c_int = 106;

pub const CUDNN_ATTR_ENGINEHEUR_MODE: c_int = 200;
pub const CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH: c_int = 201;
pub const CUDNN_ATTR_ENGINEHEUR_RESULTS: c_int = 202;

pub const CUDNN_ATTR_ENGINECFG_ENGINE: c_int = 300;

pub const CUDNN_ATTR_EXECUTION_PLAN_HANDLE: c_int = 400;
pub const CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG: c_int = 401;
pub const CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE: c_int = 402;
pub const CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION: c_int = 405;

pub const CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA: c_int = 700;
pub const CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA: c_int = 701;
pub const CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC: c_int = 702;
pub const CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W: c_int = 703;
pub const CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X: c_int = 704;
pub const CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y: c_int = 705;

pub const CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR: c_int = 750;
pub const CUDNN_ATTR_OPERATION_POINTWISE_XDESC: c_int = 751;
pub const CUDNN_ATTR_OPERATION_POINTWISE_BDESC: c_int = 752;
pub const CUDNN_ATTR_OPERATION_POINTWISE_YDESC: c_int = 753;

pub const CUDNN_ATTR_OPERATIONGRAPH_HANDLE: c_int = 800;
pub const CUDNN_ATTR_OPERATIONGRAPH_OPS: c_int = 801;

pub const CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT: c_int = 900;
pub const CUDNN_ATTR_TENSOR_DATA_TYPE: c_int = 901;
pub const CUDNN_ATTR_TENSOR_DIMENSIONS: c_int = 902;
pub const CUDNN_ATTR_TENSOR_STRIDES: c_int = 903;
pub const CUDNN_ATTR_TENSOR_UNIQUE_ID: c_int = 906;
pub const CUDNN_ATTR_TENSOR_IS_VIRTUAL: c_int = 907;

pub const CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS: c_int = 1000;
pub const CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS: c_int = 1001;
pub const CUDNN_ATTR_VARIANT_PACK_WORKSPACE: c_int = 1003;

pub const CUDNN_ATTR_ENGINE_NUMERICAL_NOTE: c_int = 1303;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudnnConvolutionFwdAlgoPerf {
    pub algo: c_int,
    pub status: CudnnStatus,
    pub time: f32,
    pub memory: usize,
    pub determinism: c_int,
    pub math_type: c_int,
    pub reserved: [c_int; 3],
}

pub struct CudnnApi {
    pub get_version: unsafe extern "system" fn() -> usize,
    pub get_error_string: unsafe extern "system" fn(CudnnStatus) -> *const c_char,
    pub create: unsafe extern "system" fn(*mut CudnnHandle) -> CudnnStatus,
    pub destroy: unsafe extern "system" fn(CudnnHandle) -> CudnnStatus,
    pub set_stream: unsafe extern "system" fn(CudnnHandle, CUstream) -> CudnnStatus,

    // Legacy 2D convolution descriptors (used by GateRV3/GateRV2/etc.)
    pub create_tensor_descriptor:
        unsafe extern "system" fn(*mut CudnnTensorDescriptor) -> CudnnStatus,
    pub destroy_tensor_descriptor: unsafe extern "system" fn(CudnnTensorDescriptor) -> CudnnStatus,
    pub set_tensor4d_descriptor: unsafe extern "system" fn(
        CudnnTensorDescriptor,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> CudnnStatus,
    pub create_filter_descriptor:
        unsafe extern "system" fn(*mut CudnnFilterDescriptor) -> CudnnStatus,
    pub destroy_filter_descriptor: unsafe extern "system" fn(CudnnFilterDescriptor) -> CudnnStatus,
    pub set_filter4d_descriptor: unsafe extern "system" fn(
        CudnnFilterDescriptor,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> CudnnStatus,
    pub create_convolution_descriptor:
        unsafe extern "system" fn(*mut CudnnConvolutionDescriptor) -> CudnnStatus,
    pub destroy_convolution_descriptor:
        unsafe extern "system" fn(CudnnConvolutionDescriptor) -> CudnnStatus,
    pub set_convolution2d_descriptor: unsafe extern "system" fn(
        CudnnConvolutionDescriptor,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> CudnnStatus,
    pub set_convolution_math_type:
        unsafe extern "system" fn(CudnnConvolutionDescriptor, c_int) -> CudnnStatus,
    pub get_convolution_forward_algorithm_v7: unsafe extern "system" fn(
        CudnnHandle,
        CudnnTensorDescriptor,
        CudnnFilterDescriptor,
        CudnnConvolutionDescriptor,
        CudnnTensorDescriptor,
        c_int,
        *mut c_int,
        *mut CudnnConvolutionFwdAlgoPerf,
    ) -> CudnnStatus,
    pub get_convolution_forward_workspace_size: unsafe extern "system" fn(
        CudnnHandle,
        CudnnTensorDescriptor,
        CudnnFilterDescriptor,
        CudnnConvolutionDescriptor,
        CudnnTensorDescriptor,
        c_int,
        *mut usize,
    ) -> CudnnStatus,
    pub convolution_forward: unsafe extern "system" fn(
        CudnnHandle,
        *const c_void,
        CudnnTensorDescriptor,
        *const c_void,
        CudnnFilterDescriptor,
        *const c_void,
        CudnnConvolutionDescriptor,
        c_int,
        *mut c_void,
        usize,
        *const c_void,
        CudnnTensorDescriptor,
        *mut c_void,
    ) -> CudnnStatus,

    // cuDNN 9 Backend Graph API
    pub backend_create_descriptor:
        unsafe extern "system" fn(c_int, *mut CudnnBackendDescriptor) -> CudnnStatus,
    pub backend_destroy_descriptor:
        unsafe extern "system" fn(CudnnBackendDescriptor) -> CudnnStatus,
    pub backend_set_attribute: unsafe extern "system" fn(
        CudnnBackendDescriptor,
        c_int,
        c_int,
        i64,
        *const c_void,
    ) -> CudnnStatus,
    pub backend_get_attribute: unsafe extern "system" fn(
        CudnnBackendDescriptor,
        c_int,
        c_int,
        i64,
        *mut i64,
        *mut c_void,
    ) -> CudnnStatus,
    pub backend_finalize: unsafe extern "system" fn(CudnnBackendDescriptor) -> CudnnStatus,
    pub backend_execute: unsafe extern "system" fn(
        CudnnHandle,
        CudnnBackendDescriptor,
        CudnnBackendDescriptor,
    ) -> CudnnStatus,
}
