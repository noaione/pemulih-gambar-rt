use std::ffi::{CStr, c_int, c_void};
use std::ptr;

use crate::context::{CudaEvent, check_cuda};
use crate::error::{CudaError, Result};
use crate::loader::CudaRuntime;
use crate::memory::DeviceBuffer;
use crate::sys::cuda::{CUdeviceptr, CUstream};
use crate::sys::cudnn::*;

pub fn check_cudnn(status: CudnnStatus, operation: &'static str) -> Result<()> {
    if status == CUDNN_STATUS_SUCCESS {
        return Ok(());
    }
    if status == CUDNN_STATUS_ALLOC_FAILED {
        return Err(CudaError::OutOfMemory { operation });
    }
    let detail = CudaRuntime::cudnn()
        .ok()
        .and_then(|api| {
            let msg = unsafe { (api.get_error_string)(status) };
            if msg.is_null() {
                None
            } else {
                Some(
                    unsafe { CStr::from_ptr(msg) }
                        .to_string_lossy()
                        .into_owned(),
                )
            }
        })
        .unwrap_or_else(|| format!("cuDNN status {status}"));
    Err(CudaError::Cudnn {
        operation,
        code: status,
        detail,
    })
}

/// An element count reported by cuDNN; a negative count reads as zero.
fn count_usize(count: i64) -> usize {
    usize::try_from(count).unwrap_or(0)
}

/// A buffer length as the `i64` cuDNN expects for element counts.
fn count_i64(len: usize) -> i64 {
    i64::try_from(len).unwrap_or(i64::MAX)
}

pub struct CudnnHandleGuard {
    handle: CudnnHandle,
}

impl CudnnHandleGuard {
    pub fn create() -> Result<Self> {
        let api = CudaRuntime::cudnn()?;
        let mut handle: CudnnHandle = CudnnHandle::NULL;
        check_cudnn(unsafe { (api.create)(&mut handle) }, "cudnnCreate")?;
        Ok(Self { handle })
    }

    pub const fn raw(&self) -> CudnnHandle {
        self.handle
    }

    pub fn set_stream(&self, stream: CUstream) -> Result<()> {
        cudnn_set_stream(self.handle, stream)
    }
}

impl Drop for CudnnHandleGuard {
    fn drop(&mut self) {
        if !self.handle.is_null()
            && let Ok(api) = CudaRuntime::cudnn()
        {
            unsafe {
                (api.destroy)(self.handle);
            }
        }
    }
}

/// Sets the stream that `handle` enqueues work on.
pub fn cudnn_set_stream(handle: CudnnHandle, stream: CUstream) -> Result<()> {
    let api = CudaRuntime::cudnn()?;
    check_cudnn(
        unsafe { (api.set_stream)(handle, stream) },
        "cudnnSetStream",
    )
}

/// Runs finalized backend `plan` on the tensors bound in `variant`.
pub fn cudnn_backend_execute(
    handle: CudnnHandle,
    plan: &CudnnDescriptor,
    variant: &CudnnDescriptor,
) -> Result<()> {
    let api = CudaRuntime::cudnn()?;
    check_cudnn(
        unsafe { (api.backend_execute)(handle, plan.raw(), variant.raw()) },
        "cudnnBackendExecute",
    )
}

/// Version number of the loaded cuDNN library.
pub fn cudnn_version() -> Result<usize> {
    let api = CudaRuntime::cudnn()?;
    Ok(unsafe { (api.get_version)() })
}

pub struct CudnnDescriptor {
    handle: CudnnBackendDescriptor,
}

// SAFETY: cuDNN descriptors are plain heap objects owned by this value; cuDNN allows
// using them from any thread as long as no two threads use one at the same time.
unsafe impl Send for CudnnDescriptor {}

impl CudnnDescriptor {
    pub fn new(kind: c_int) -> Result<Self> {
        let api = CudaRuntime::cudnn()?;
        let mut handle: CudnnBackendDescriptor = ptr::null_mut();
        check_cudnn(
            unsafe { (api.backend_create_descriptor)(kind, &mut handle) },
            "cudnnBackendCreateDescriptor",
        )?;
        Ok(Self { handle })
    }

    pub const fn raw(&self) -> CudnnBackendDescriptor {
        self.handle
    }

    /// Sets a backend descriptor attribute from a raw value array.
    ///
    /// # Safety
    ///
    /// `values` must point to `count` readable elements of the cuDNN type
    /// named by `attr_type`, valid for the duration of the call.
    pub unsafe fn set_raw(
        &self,
        name: c_int,
        attr_type: c_int,
        count: i64,
        values: *const c_void,
    ) -> Result<()> {
        let api = CudaRuntime::cudnn()?;
        check_cudnn(
            unsafe { (api.backend_set_attribute)(self.handle, name, attr_type, count, values) },
            "cudnnBackendSetAttribute",
        )
    }

    pub fn set_ref(&self, name: c_int, target: &CudnnDescriptor) -> Result<()> {
        let raw = target.raw();
        unsafe {
            self.set_raw(
                name,
                CUDNN_TYPE_BACKEND_DESCRIPTOR,
                1,
                (&raw as *const CudnnBackendDescriptor).cast(),
            )
        }
    }

    pub fn try_finalize(&self) -> Result<CudnnStatus> {
        let api = CudaRuntime::cudnn()?;
        Ok(unsafe { (api.backend_finalize)(self.handle) })
    }

    pub fn finalize(&self) -> Result<()> {
        let status = self.try_finalize()?;
        check_cudnn(status, "cudnnBackendFinalize")
    }
}

impl Drop for CudnnDescriptor {
    fn drop(&mut self) {
        if !self.handle.is_null()
            && let Ok(api) = CudaRuntime::cudnn()
        {
            unsafe {
                (api.backend_destroy_descriptor)(self.handle);
            }
        }
    }
}

pub struct CudnnCandidate {
    pub plan: CudnnDescriptor,
    pub workspace: usize,
    pub name: String,
}

pub struct CudnnBackendPlan {
    pub graph: Option<CudnnConvGraph>,
    pub plan: CudnnDescriptor,
    pub workspace: usize,
}

pub struct CudnnConvGraph {
    _descriptors: Vec<CudnnDescriptor>,
    graph: Option<CudnnDescriptor>,
    strict_float: bool,
    format: c_int,
}

/// NCHW-style extents of one 2-D convolution: batch, spatial size, channels, kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvShape {
    pub n: i32,
    pub h: i32,
    pub w: i32,
    pub cin: i32,
    pub cout: i32,
    pub kh: i32,
    pub kw: i32,
}

/// Fused convolution epilogue mode for [`CudnnConvGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SiluFusion {
    #[default]
    None,
    BiasFree,
    WithBias {
        float_bias: bool,
    },
    LeakyReluWithBias {
        float_bias: bool,
    },
    BiasOnly {
        float_bias: bool,
    },
}

/// Construction parameters for [`CudnnConvGraph`].
#[derive(Debug, Clone, Copy)]
pub struct ConvGraphSpec {
    pub shape: ConvShape,
    pub groups: i32,
    pub io_type: c_int,
    pub fp16_compute: bool,
    pub layout: c_int,
    pub silu: SiluFusion,
}

/// Handle, stream and device operands for executing or timing a backend conv plan.
#[derive(Debug, Clone, Copy)]
pub struct CudnnConvRun {
    pub cudnn: CudnnHandle,
    pub stream: CUstream,
    pub input: CUdeviceptr,
    pub weight: CUdeviceptr,
    pub output: CUdeviceptr,
    /// Bias operand; 0 when the plan has no bias.
    pub bias: CUdeviceptr,
}

impl CudnnConvGraph {
    pub fn new(handle: CudnnHandle, spec: &ConvGraphSpec) -> Result<Self> {
        Self::new_strided(handle, spec, None, None)
    }

    pub fn new_strided(
        handle: CudnnHandle,
        spec: &ConvGraphSpec,
        x_stride_w: Option<i64>,
        y_stride_w: Option<i64>,
    ) -> Result<Self> {
        let ConvGraphSpec {
            shape,
            groups,
            io_type,
            fp16_compute,
            layout,
            silu,
        } = *spec;
        let fused_silu = !matches!(silu, SiluFusion::None);
        let ConvShape {
            n,
            h,
            w,
            cin,
            cout,
            kh,
            kw,
        } = shape;
        let mut descriptors = Vec::new();
        let make_tensor_strided = |descriptors: &mut Vec<CudnnDescriptor>,
                                   uid: i64,
                                   tn: i64,
                                   tc: i64,
                                   th: i64,
                                   tw: i64,
                                   dtype: c_int,
                                   is_virtual: bool,
                                   stride_w_override: Option<i64>|
         -> Result<CudnnBackendDescriptor> {
            let desc = CudnnDescriptor::new(CUDNN_BACKEND_TENSOR_DESCRIPTOR)?;
            let alignment: i64 = 16;
            let dims = [tn, tc, th, tw];
            let strides = if layout == CUDNN_TENSOR_NCHW {
                [tc * th * tw, th * tw, tw, 1]
            } else {
                let sw = stride_w_override.unwrap_or(tc);
                [th * tw * sw, 1, tw * sw, sw]
            };
            let virt: u8 = u8::from(is_virtual);
            unsafe {
                desc.set_raw(
                    CUDNN_ATTR_TENSOR_UNIQUE_ID,
                    CUDNN_TYPE_INT64,
                    1,
                    (&uid as *const i64).cast(),
                )?;
                desc.set_raw(
                    CUDNN_ATTR_TENSOR_DATA_TYPE,
                    CUDNN_TYPE_DATA_TYPE,
                    1,
                    (&dtype as *const c_int).cast(),
                )?;
                desc.set_raw(
                    CUDNN_ATTR_TENSOR_DIMENSIONS,
                    CUDNN_TYPE_INT64,
                    4,
                    dims.as_ptr().cast(),
                )?;
                desc.set_raw(
                    CUDNN_ATTR_TENSOR_STRIDES,
                    CUDNN_TYPE_INT64,
                    4,
                    strides.as_ptr().cast(),
                )?;
                desc.set_raw(
                    CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,
                    CUDNN_TYPE_INT64,
                    1,
                    (&alignment as *const i64).cast(),
                )?;
                desc.set_raw(
                    CUDNN_ATTR_TENSOR_IS_VIRTUAL,
                    CUDNN_TYPE_BOOLEAN,
                    1,
                    (&virt as *const u8).cast(),
                )?;
            }
            desc.finalize()?;
            let raw = desc.raw();
            descriptors.push(desc);
            Ok(raw)
        };
        let make_tensor = |descriptors: &mut Vec<CudnnDescriptor>,
                           uid: i64,
                           tn: i64,
                           tc: i64,
                           th: i64,
                           tw: i64,
                           dtype: c_int,
                           is_virtual: bool|
         -> Result<CudnnBackendDescriptor> {
            make_tensor_strided(descriptors, uid, tn, tc, th, tw, dtype, is_virtual, None)
        };

        let x = make_tensor_strided(
            &mut descriptors,
            1,
            n.into(),
            cin.into(),
            h.into(),
            w.into(),
            io_type,
            false,
            x_stride_w,
        )?;
        let filter = make_tensor(
            &mut descriptors,
            2,
            cout.into(),
            (cin / groups).into(),
            kh.into(),
            kw.into(),
            io_type,
            false,
        )?;
        let y_uid = match silu {
            SiluFusion::BiasFree => 4,
            _ => 3,
        };
        let y = make_tensor_strided(
            &mut descriptors,
            y_uid,
            n.into(),
            cout.into(),
            h.into(),
            w.into(),
            io_type,
            fused_silu,
            if fused_silu { None } else { y_stride_w },
        )?;

        let compute = if io_type == CUDNN_DATA_HALF && fp16_compute {
            CUDNN_DATA_HALF
        } else {
            CUDNN_DATA_FLOAT
        };
        let conv = CudnnDescriptor::new(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR)?;
        let spatial: i64 = 2;
        let unit = [1i64, 1];
        let pad = [i64::from(kh / 2), i64::from(kw / 2)];
        let mode = CUDNN_CROSS_CORRELATION;
        unsafe {
            conv.set_raw(
                CUDNN_ATTR_CONVOLUTION_COMP_TYPE,
                CUDNN_TYPE_DATA_TYPE,
                1,
                (&compute as *const c_int).cast(),
            )?;
            conv.set_raw(
                CUDNN_ATTR_CONVOLUTION_CONV_MODE,
                CUDNN_TYPE_CONVOLUTION_MODE,
                1,
                (&mode as *const c_int).cast(),
            )?;
            conv.set_raw(
                CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS,
                CUDNN_TYPE_INT64,
                1,
                (&spatial as *const i64).cast(),
            )?;
            conv.set_raw(
                CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS,
                CUDNN_TYPE_INT64,
                2,
                pad.as_ptr().cast(),
            )?;
            conv.set_raw(
                CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,
                CUDNN_TYPE_INT64,
                2,
                pad.as_ptr().cast(),
            )?;
            conv.set_raw(
                CUDNN_ATTR_CONVOLUTION_DILATIONS,
                CUDNN_TYPE_INT64,
                2,
                unit.as_ptr().cast(),
            )?;
            conv.set_raw(
                CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES,
                CUDNN_TYPE_INT64,
                2,
                unit.as_ptr().cast(),
            )?;
        }
        conv.finalize()?;
        let conv_raw = conv.raw();
        descriptors.push(conv);

        let op = CudnnDescriptor::new(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR)?;
        let one: f32 = 1.0;
        let zero: f32 = 0.0;
        unsafe {
            op.set_raw(
                CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA,
                CUDNN_TYPE_FLOAT,
                1,
                (&one as *const f32).cast(),
            )?;
            op.set_raw(
                CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA,
                CUDNN_TYPE_FLOAT,
                1,
                (&zero as *const f32).cast(),
            )?;
            op.set_raw(
                CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC,
                CUDNN_TYPE_BACKEND_DESCRIPTOR,
                1,
                (&conv_raw as *const CudnnBackendDescriptor).cast(),
            )?;
            op.set_raw(
                CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X,
                CUDNN_TYPE_BACKEND_DESCRIPTOR,
                1,
                (&x as *const CudnnBackendDescriptor).cast(),
            )?;
            op.set_raw(
                CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W,
                CUDNN_TYPE_BACKEND_DESCRIPTOR,
                1,
                (&filter as *const CudnnBackendDescriptor).cast(),
            )?;
            op.set_raw(
                CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y,
                CUDNN_TYPE_BACKEND_DESCRIPTOR,
                1,
                (&y as *const CudnnBackendDescriptor).cast(),
            )?;
        }
        op.finalize()?;
        let mut ops = [op.raw(), ptr::null_mut(), ptr::null_mut()];
        descriptors.push(op);

        let op_count = match silu {
            SiluFusion::None => 1,
            SiluFusion::BiasFree => {
                let result = make_tensor(
                    &mut descriptors,
                    3,
                    n.into(),
                    cout.into(),
                    h.into(),
                    w.into(),
                    io_type,
                    false,
                )?;
                let pw = CudnnDescriptor::new(CUDNN_BACKEND_POINTWISE_DESCRIPTOR)?;
                let swish = CUDNN_POINTWISE_SWISH_FWD;
                let beta: f32 = 1.0;
                unsafe {
                    pw.set_raw(
                        CUDNN_ATTR_POINTWISE_MODE,
                        CUDNN_TYPE_POINTWISE_MODE,
                        1,
                        (&swish as *const c_int).cast(),
                    )?;
                    pw.set_raw(
                        CUDNN_ATTR_POINTWISE_MATH_PREC,
                        CUDNN_TYPE_DATA_TYPE,
                        1,
                        (&compute as *const c_int).cast(),
                    )?;
                    pw.set_raw(
                        CUDNN_ATTR_POINTWISE_SWISH_BETA,
                        CUDNN_TYPE_FLOAT,
                        1,
                        (&beta as *const f32).cast(),
                    )?;
                }
                pw.finalize()?;
                let pw_raw = pw.raw();
                descriptors.push(pw);

                let pw_op = CudnnDescriptor::new(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR)?;
                unsafe {
                    pw_op.set_raw(
                        CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
                        CUDNN_TYPE_BACKEND_DESCRIPTOR,
                        1,
                        (&pw_raw as *const CudnnBackendDescriptor).cast(),
                    )?;
                    pw_op.set_raw(
                        CUDNN_ATTR_OPERATION_POINTWISE_XDESC,
                        CUDNN_TYPE_BACKEND_DESCRIPTOR,
                        1,
                        (&y as *const CudnnBackendDescriptor).cast(),
                    )?;
                    pw_op.set_raw(
                        CUDNN_ATTR_OPERATION_POINTWISE_YDESC,
                        CUDNN_TYPE_BACKEND_DESCRIPTOR,
                        1,
                        (&result as *const CudnnBackendDescriptor).cast(),
                    )?;
                }
                pw_op.finalize()?;
                ops[1] = pw_op.raw();
                descriptors.push(pw_op);
                2
            }
            SiluFusion::WithBias { float_bias }
            | SiluFusion::LeakyReluWithBias { float_bias } => {
                let is_leaky = matches!(silu, SiluFusion::LeakyReluWithBias { .. });
                let bias_type = if float_bias {
                    CUDNN_DATA_FLOAT
                } else {
                    io_type
                };
                let biased = make_tensor(
                    &mut descriptors,
                    4,
                    n.into(),
                    cout.into(),
                    h.into(),
                    w.into(),
                    bias_type,
                    true,
                )?;
                let bias =
                    make_tensor(&mut descriptors, 5, 1, cout.into(), 1, 1, bias_type, false)?;
                let result = make_tensor_strided(
                    &mut descriptors,
                    6,
                    n.into(),
                    cout.into(),
                    h.into(),
                    w.into(),
                    io_type,
                    false,
                    y_stride_w,
                )?;

                let mut make_pw = |pw_mode: c_int,
                                   x_desc: CudnnBackendDescriptor,
                                   y_desc: CudnnBackendDescriptor,
                                   b_desc: Option<CudnnBackendDescriptor>|
                 -> Result<CudnnBackendDescriptor> {
                    let pw = CudnnDescriptor::new(CUDNN_BACKEND_POINTWISE_DESCRIPTOR)?;
                    let math = CUDNN_DATA_FLOAT;
                    unsafe {
                        pw.set_raw(
                            CUDNN_ATTR_POINTWISE_MODE,
                            CUDNN_TYPE_POINTWISE_MODE,
                            1,
                            (&pw_mode as *const c_int).cast(),
                        )?;
                        pw.set_raw(
                            CUDNN_ATTR_POINTWISE_MATH_PREC,
                            CUDNN_TYPE_DATA_TYPE,
                            1,
                            (&math as *const c_int).cast(),
                        )?;
                        if pw_mode == CUDNN_POINTWISE_SWISH_FWD {
                            let beta: f32 = 1.0;
                            pw.set_raw(
                                CUDNN_ATTR_POINTWISE_SWISH_BETA,
                                CUDNN_TYPE_FLOAT,
                                1,
                                (&beta as *const f32).cast(),
                            )?;
                        } else if pw_mode == CUDNN_POINTWISE_RELU_FWD {
                            let slope: f32 = 0.2;
                            pw.set_raw(
                                CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE,
                                CUDNN_TYPE_FLOAT,
                                1,
                                (&slope as *const f32).cast(),
                            )?;
                        }
                    }
                    pw.finalize()?;
                    let pw_raw = pw.raw();
                    descriptors.push(pw);

                    let pw_op = CudnnDescriptor::new(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR)?;
                    unsafe {
                        pw_op.set_raw(
                            CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
                            CUDNN_TYPE_BACKEND_DESCRIPTOR,
                            1,
                            (&pw_raw as *const CudnnBackendDescriptor).cast(),
                        )?;
                        pw_op.set_raw(
                            CUDNN_ATTR_OPERATION_POINTWISE_XDESC,
                            CUDNN_TYPE_BACKEND_DESCRIPTOR,
                            1,
                            (&x_desc as *const CudnnBackendDescriptor).cast(),
                        )?;
                        pw_op.set_raw(
                            CUDNN_ATTR_OPERATION_POINTWISE_YDESC,
                            CUDNN_TYPE_BACKEND_DESCRIPTOR,
                            1,
                            (&y_desc as *const CudnnBackendDescriptor).cast(),
                        )?;
                        if let Some(b) = b_desc {
                            pw_op.set_raw(
                                CUDNN_ATTR_OPERATION_POINTWISE_BDESC,
                                CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                1,
                                (&b as *const CudnnBackendDescriptor).cast(),
                            )?;
                        }
                    }
                    pw_op.finalize()?;
                    let raw = pw_op.raw();
                    descriptors.push(pw_op);
                    Ok(raw)
                };

                ops[1] = make_pw(CUDNN_POINTWISE_ADD, y, biased, Some(bias))?;
                ops[2] = make_pw(
                    if is_leaky {
                        CUDNN_POINTWISE_RELU_FWD
                    } else {
                        CUDNN_POINTWISE_SWISH_FWD
                    },
                    biased,
                    result,
                    None,
                )?;
                3
            }
            SiluFusion::BiasOnly { float_bias } => {
                let bias_type = if float_bias {
                    CUDNN_DATA_FLOAT
                } else {
                    io_type
                };
                let bias =
                    make_tensor(&mut descriptors, 5, 1, cout.into(), 1, 1, bias_type, false)?;
                let result = make_tensor_strided(
                    &mut descriptors,
                    6,
                    n.into(),
                    cout.into(),
                    h.into(),
                    w.into(),
                    io_type,
                    false,
                    y_stride_w,
                )?;
                let pw = CudnnDescriptor::new(CUDNN_BACKEND_POINTWISE_DESCRIPTOR)?;
                let add_mode = CUDNN_POINTWISE_ADD;
                let math = CUDNN_DATA_FLOAT;
                unsafe {
                    pw.set_raw(
                        CUDNN_ATTR_POINTWISE_MODE,
                        CUDNN_TYPE_POINTWISE_MODE,
                        1,
                        (&add_mode as *const c_int).cast(),
                    )?;
                    pw.set_raw(
                        CUDNN_ATTR_POINTWISE_MATH_PREC,
                        CUDNN_TYPE_DATA_TYPE,
                        1,
                        (&math as *const c_int).cast(),
                    )?;
                }
                pw.finalize()?;
                let pw_raw = pw.raw();
                descriptors.push(pw);

                let pw_op = CudnnDescriptor::new(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR)?;
                unsafe {
                    pw_op.set_raw(
                        CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
                        CUDNN_TYPE_BACKEND_DESCRIPTOR,
                        1,
                        (&pw_raw as *const CudnnBackendDescriptor).cast(),
                    )?;
                    pw_op.set_raw(
                        CUDNN_ATTR_OPERATION_POINTWISE_XDESC,
                        CUDNN_TYPE_BACKEND_DESCRIPTOR,
                        1,
                        (&y as *const CudnnBackendDescriptor).cast(),
                    )?;
                    pw_op.set_raw(
                        CUDNN_ATTR_OPERATION_POINTWISE_YDESC,
                        CUDNN_TYPE_BACKEND_DESCRIPTOR,
                        1,
                        (&result as *const CudnnBackendDescriptor).cast(),
                    )?;
                    pw_op.set_raw(
                        CUDNN_ATTR_OPERATION_POINTWISE_BDESC,
                        CUDNN_TYPE_BACKEND_DESCRIPTOR,
                        1,
                        (&bias as *const CudnnBackendDescriptor).cast(),
                    )?;
                }
                pw_op.finalize()?;
                ops[1] = pw_op.raw();
                descriptors.push(pw_op);
                2
            }
        };
        let graph = CudnnDescriptor::new(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR)?;
        unsafe {
            graph.set_raw(
                CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                CUDNN_TYPE_HANDLE,
                1,
                (&handle as *const CudnnHandle).cast(),
            )?;
            graph.set_raw(
                CUDNN_ATTR_OPERATIONGRAPH_OPS,
                CUDNN_TYPE_BACKEND_DESCRIPTOR,
                op_count,
                ops.as_ptr().cast(),
            )?;
        }
        let status = graph.try_finalize()?;
        let finalized_graph = if fused_silu
            && matches!(
                status,
                CUDNN_STATUS_NOT_SUPPORTED
                    | CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN
                    | CUDNN_STATUS_NOT_SUPPORTED_SHAPE
                    | CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE
                    | CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH
            ) {
            None
        } else {
            check_cudnn(status, "cudnnBackendFinalize")?;
            Some(graph)
        };

        Ok(Self {
            _descriptors: descriptors,
            graph: finalized_graph,
            strict_float: io_type == CUDNN_DATA_FLOAT,
            format: layout,
        })
    }

    pub const fn layout(&self) -> c_int {
        self.format
    }

    fn preserves_float(config: CudnnBackendDescriptor) -> bool {
        let Ok(api) = CudaRuntime::cudnn() else {
            return false;
        };
        let Ok(engine) = CudnnDescriptor::new(CUDNN_BACKEND_ENGINE_DESCRIPTOR) else {
            return false;
        };
        let mut raw_engine = engine.raw();
        let mut count = 0i64;
        if unsafe {
            (api.backend_get_attribute)(
                config,
                CUDNN_ATTR_ENGINECFG_ENGINE,
                CUDNN_TYPE_BACKEND_DESCRIPTOR,
                1,
                &mut count,
                (&mut raw_engine as *mut CudnnBackendDescriptor).cast(),
            )
        } != CUDNN_STATUS_SUCCESS
            || count != 1
        {
            return false;
        }
        let mut notes = [0i32; CUDNN_NUMERICAL_NOTE_TYPE_COUNT];
        if unsafe {
            (api.backend_get_attribute)(
                engine.raw(),
                CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
                CUDNN_TYPE_NUMERICAL_NOTE,
                count_i64(notes.len()),
                &mut count,
                notes.as_mut_ptr().cast(),
            )
        } != CUDNN_STATUS_SUCCESS
        {
            return false;
        }
        for &note in &notes[..count_usize(count).min(notes.len())] {
            if matches!(
                note,
                CUDNN_NUMERICAL_NOTE_TENSOR_CORE
                    | CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS
                    | CUDNN_NUMERICAL_NOTE_REDUCED_PRECISION_REDUCTION
            ) {
                return false;
            }
        }
        true
    }

    pub fn plan_json(plan: &CudnnDescriptor) -> Option<String> {
        let api = CudaRuntime::cudnn().ok()?;
        let mut size = 0i64;
        if unsafe {
            (api.backend_get_attribute)(
                plan.raw(),
                CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION,
                CUDNN_TYPE_CHAR,
                0,
                &mut size,
                ptr::null_mut(),
            )
        } != CUDNN_STATUS_SUCCESS
            || size <= 0
        {
            return None;
        }
        let mut buf = vec![0u8; usize::try_from(size).ok()?];
        if unsafe {
            (api.backend_get_attribute)(
                plan.raw(),
                CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION,
                CUDNN_TYPE_CHAR,
                size,
                &mut size,
                buf.as_mut_ptr().cast(),
            )
        } != CUDNN_STATUS_SUCCESS
        {
            return None;
        }
        let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Some(String::from_utf8_lossy(&buf[..nul]).into_owned())
    }

    pub fn candidates(
        &self,
        handle: CudnnHandle,
        limit: usize,
        first_only: bool,
        stop_before_fallback: bool,
    ) -> Result<Vec<CudnnCandidate>> {
        self.candidates_matching(
            handle,
            limit,
            usize::from(first_only),
            |_, _| true,
            stop_before_fallback,
        )
    }

    pub fn candidates_matching<F>(
        &self,
        handle: CudnnHandle,
        limit: usize,
        max_results: usize,
        accept: F,
        stop_before_fallback: bool,
    ) -> Result<Vec<CudnnCandidate>>
    where
        F: FnMut(&CudnnDescriptor, usize) -> bool,
    {
        self.candidates_with_modes(
            handle,
            &[CUDNN_HEUR_MODE_A, CUDNN_HEUR_MODE_FALLBACK],
            limit,
            max_results,
            accept,
            stop_before_fallback,
        )
    }

    pub fn candidates_with_modes<F>(
        &self,
        handle: CudnnHandle,
        modes: &[c_int],
        limit: usize,
        max_results: usize,
        mut accept: F,
        stop_before_fallback: bool,
    ) -> Result<Vec<CudnnCandidate>>
    where
        F: FnMut(&CudnnDescriptor, usize) -> bool,
    {
        let mut result = Vec::new();
        let Some(graph) = &self.graph else {
            return Ok(result);
        };
        let api = CudaRuntime::cudnn()?;
        for &mode in modes {
            if mode == CUDNN_HEUR_MODE_FALLBACK
                && !result.is_empty()
                && (max_results > 0 || stop_before_fallback)
            {
                break;
            }
            let heuristic = CudnnDescriptor::new(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR)?;
            unsafe {
                heuristic.set_raw(
                    CUDNN_ATTR_ENGINEHEUR_MODE,
                    CUDNN_TYPE_HEUR_MODE,
                    1,
                    (&mode as *const c_int).cast(),
                )?;
            }
            heuristic.set_ref(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, graph)?;
            if heuristic.try_finalize()? != CUDNN_STATUS_SUCCESS {
                continue;
            }
            let mut found = 0i64;
            if unsafe {
                (api.backend_get_attribute)(
                    heuristic.raw(),
                    CUDNN_ATTR_ENGINEHEUR_RESULTS,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR,
                    0,
                    &mut found,
                    ptr::null_mut(),
                )
            } != CUDNN_STATUS_SUCCESS
                || found <= 0
            {
                continue;
            }
            let cap = count_usize(found.min(64));
            let mut configs = Vec::with_capacity(cap);
            let mut raw_configs = Vec::with_capacity(cap);
            for _ in 0..cap {
                let cfg = CudnnDescriptor::new(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR)?;
                raw_configs.push(cfg.raw());
                configs.push(cfg);
            }
            let mut returned = 0i64;
            if unsafe {
                (api.backend_get_attribute)(
                    heuristic.raw(),
                    CUDNN_ATTR_ENGINEHEUR_RESULTS,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR,
                    count_i64(cap),
                    &mut returned,
                    raw_configs.as_mut_ptr().cast(),
                )
            } != CUDNN_STATUS_SUCCESS
            {
                continue;
            }
            for (i, &cfg) in raw_configs[..count_usize(returned).min(cap)]
                .iter()
                .enumerate()
            {
                if self.strict_float && !Self::preserves_float(cfg) {
                    continue;
                }
                let plan = CudnnDescriptor::new(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR)?;
                unsafe {
                    plan.set_raw(
                        CUDNN_ATTR_EXECUTION_PLAN_HANDLE,
                        CUDNN_TYPE_HANDLE,
                        1,
                        (&handle as *const CudnnHandle).cast(),
                    )?;
                    plan.set_raw(
                        CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                        CUDNN_TYPE_BACKEND_DESCRIPTOR,
                        1,
                        (&cfg as *const CudnnBackendDescriptor).cast(),
                    )?;
                }
                if plan.try_finalize()? != CUDNN_STATUS_SUCCESS {
                    continue;
                }
                let mut bytes = 0i64;
                let mut count = 0i64;
                if unsafe {
                    (api.backend_get_attribute)(
                        plan.raw(),
                        CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                        CUDNN_TYPE_INT64,
                        1,
                        &mut count,
                        (&mut bytes as *mut i64).cast(),
                    )
                } != CUDNN_STATUS_SUCCESS
                {
                    continue;
                }
                let Some(workspace) = usize::try_from(bytes).ok().filter(|&w| w <= limit) else {
                    continue;
                };
                if max_results == 1 {
                    if !accept(&plan, workspace) {
                        continue;
                    }
                    result.push(CudnnCandidate {
                        plan,
                        workspace,
                        name: String::new(),
                    });
                    return Ok(result);
                }
                let name = Self::plan_json(&plan)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("{}/{}", result.len(), i));
                if result.iter().any(|seen: &CudnnCandidate| seen.name == name) {
                    continue;
                }
                if !accept(&plan, workspace) {
                    continue;
                }
                result.push(CudnnCandidate {
                    plan,
                    workspace,
                    name,
                });
                if max_results > 0 && result.len() >= max_results {
                    return Ok(result);
                }
            }
        }
        Ok(result)
    }
}

pub fn bind_conv_variant(
    x: CUdeviceptr,
    filter: CUdeviceptr,
    y: CUdeviceptr,
    workspace: CUdeviceptr,
    bias: CUdeviceptr,
) -> Result<CudnnDescriptor> {
    let variant = CudnnDescriptor::new(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR)?;
    let ids = [1i64, 2, if bias != 0 { 6 } else { 3 }, 5];
    let data = [
        x as *mut c_void,
        filter as *mut c_void,
        y as *mut c_void,
        bias as *mut c_void,
    ];
    let count = if bias != 0 { 4 } else { 3 };
    let ws = workspace as *mut c_void;
    unsafe {
        variant.set_raw(
            CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
            CUDNN_TYPE_INT64,
            count,
            ids.as_ptr().cast(),
        )?;
        variant.set_raw(
            CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
            CUDNN_TYPE_VOID_PTR,
            count,
            data.as_ptr().cast(),
        )?;
        variant.set_raw(
            CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
            CUDNN_TYPE_VOID_PTR,
            1,
            (&ws as *const *mut c_void).cast(),
        )?;
    }
    variant.finalize()?;
    Ok(variant)
}

pub fn run_cudnn_backend_plan(
    run: &CudnnConvRun,
    plan: &CudnnDescriptor,
    workspace: usize,
    scratch: &mut DeviceBuffer,
) -> Result<bool> {
    let CudnnConvRun {
        cudnn,
        stream,
        input: in_buf,
        weight: weight_buf,
        output: out_buf,
        bias,
    } = *run;
    if !scratch.ensure_scratch(stream, workspace)? {
        return Ok(false);
    }
    let variant = bind_conv_variant(in_buf, weight_buf, out_buf, scratch.as_ptr(), bias)?;
    let api = CudaRuntime::cudnn()?;
    if unsafe { (api.backend_execute)(cudnn, plan.raw(), variant.raw()) } == CUDNN_STATUS_SUCCESS {
        return Ok(true);
    }
    let driver = CudaRuntime::driver()?;
    check_cuda(
        unsafe { (driver.cu_stream_synchronize)(stream) },
        "cuStreamSynchronize",
    )?;
    Ok(false)
}

pub fn time_cudnn_backend_plan(
    run: &CudnnConvRun,
    timing: &[CudaEvent; 2],
    plan: &CudnnDescriptor,
    workspace: usize,
    scratch: &mut DeviceBuffer,
    best: f32,
) -> Result<f32> {
    let CudnnConvRun {
        cudnn,
        stream,
        input: in_buf,
        weight: weight_buf,
        output: out_buf,
        bias,
    } = *run;
    if !run_cudnn_backend_plan(run, plan, workspace, scratch)? {
        return Ok(f32::INFINITY);
    }
    let variant = bind_conv_variant(in_buf, weight_buf, out_buf, scratch.as_ptr(), bias)?;
    let api = CudaRuntime::cudnn()?;
    let driver = CudaRuntime::driver()?;

    let measure = |repeats: usize| -> Result<Option<f32>> {
        timing[0].record(stream)?;
        for _ in 0..repeats {
            if unsafe { (api.backend_execute)(cudnn, plan.raw(), variant.raw()) }
                != CUDNN_STATUS_SUCCESS
            {
                check_cuda(
                    unsafe { (driver.cu_stream_synchronize)(stream) },
                    "cuStreamSynchronize",
                )?;
                return Ok(None);
            }
        }
        timing[1].record(stream)?;
        timing[1].synchronize()?;
        Ok(Some(
            timing[1].elapsed_ms_since(&timing[0])? / (repeats as f32),
        ))
    };

    // Warm up the candidate twice before probing so lazy paging, clock ramp, or first-launch overhead
    // does not disqualify fast engines or skew the 2x cutoff.
    for _ in 0..2 {
        if unsafe { (api.backend_execute)(cudnn, plan.raw(), variant.raw()) } != CUDNN_STATUS_SUCCESS
        {
            check_cuda(
                unsafe { (driver.cu_stream_synchronize)(stream) },
                "cuStreamSynchronize",
            )?;
            return Ok(f32::INFINITY);
        }
    }
    check_cuda(
        unsafe { (driver.cu_stream_synchronize)(stream) },
        "cuStreamSynchronize",
    )?;

    let Some(first) = measure(1)? else {
        return Ok(f32::INFINITY);
    };
    // Also stops early when either value is NaN.
    if first.partial_cmp(&(2.0 * best)) != Some(std::cmp::Ordering::Less) {
        return Ok(first);
    }
    let repeats = if first < 0.25 {
        25
    } else if first < 1.0 {
        12
    } else {
        5
    };
    let mut samples = [0.0f32; 5];
    for sample in &mut samples {
        let Some(ms) = measure(repeats)? else {
            return Ok(f32::INFINITY);
        };
        *sample = ms;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    Ok(samples[2])
}

pub fn finalize_cudnn_plan_json(
    cudnn: CudnnHandle,
    json: &str,
    limit: usize,
) -> Option<(CudnnDescriptor, usize)> {
    if json.is_empty() || json.contains('\0') {
        return None;
    }
    let mut buf = json.as_bytes().to_vec();
    buf.push(0);
    let plan = CudnnDescriptor::new(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR).ok()?;
    unsafe {
        plan.set_raw(
            CUDNN_ATTR_EXECUTION_PLAN_HANDLE,
            CUDNN_TYPE_HANDLE,
            1,
            (&cudnn as *const CudnnHandle).cast(),
        )
        .ok()?;
        plan.set_raw(
            CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION,
            CUDNN_TYPE_CHAR,
            count_i64(buf.len()),
            buf.as_ptr().cast(),
        )
        .ok()?;
    }
    plan.finalize().ok()?;
    let api = CudaRuntime::cudnn().ok()?;
    let mut bytes = 0i64;
    let mut count = 0i64;
    let status = unsafe {
        (api.backend_get_attribute)(
            plan.raw(),
            CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
            CUDNN_TYPE_INT64,
            1,
            &mut count,
            (&mut bytes as *mut i64).cast(),
        )
    };
    if status != CUDNN_STATUS_SUCCESS || count != 1 {
        return None;
    }
    let workspace = usize::try_from(bytes).ok().filter(|&w| w <= limit)?;
    Some((plan, workspace))
}

pub fn restore_cudnn_plan_json(
    run: &CudnnConvRun,
    json: &str,
    expected_workspace: u64,
    limit: usize,
    scratch: &mut DeviceBuffer,
) -> Result<Option<(CudnnDescriptor, usize)>> {
    if expected_workspace > limit as u64 {
        return Ok(None);
    }
    let Some((plan, workspace)) = finalize_cudnn_plan_json(run.cudnn, json, limit) else {
        return Ok(None);
    };
    if workspace as u64 != expected_workspace {
        return Ok(None);
    }
    if !run_cudnn_backend_plan(run, &plan, workspace, scratch)? {
        return Ok(None);
    }
    Ok(Some((plan, workspace)))
}

pub fn select_fastest_cudnn_plan(
    run: &CudnnConvRun,
    timing: &[CudaEvent; 2],
    candidates: &mut Vec<CudnnCandidate>,
    scratch: &mut DeviceBuffer,
) -> Result<Option<(CudnnDescriptor, usize, f32)>> {
    let mut best = f32::INFINITY;
    let mut fastest = candidates.len();
    for (i, candidate) in candidates.iter().enumerate() {
        let elapsed = time_cudnn_backend_plan(
            run,
            timing,
            &candidate.plan,
            candidate.workspace,
            scratch,
            best,
        )?;
        if elapsed < best {
            best = elapsed;
            fastest = i;
        }
    }
    if fastest >= candidates.len() {
        return Ok(None);
    }
    let winner = candidates.swap_remove(fastest);
    Ok(Some((winner.plan, winner.workspace, best)))
}

pub struct CudnnLegacyConv {
    input: CudnnTensorDescriptor,
    output: CudnnTensorDescriptor,
    filter: CudnnFilterDescriptor,
    convolution: CudnnConvolutionDescriptor,
    pub algorithm: c_int,
    pub workspace: usize,
}

// SAFETY: the tensor, filter and convolution descriptors are owned by this value;
// cuDNN allows any thread to use them while access is not concurrent.
unsafe impl Send for CudnnLegacyConv {}

impl CudnnLegacyConv {
    pub fn new(
        cudnn: CudnnHandle,
        shape: ConvShape,
        data_type: c_int,
        layout: c_int,
        math_type: c_int,
        preferred_algo: c_int,
    ) -> Result<Self> {
        let ConvShape {
            n,
            h,
            w,
            cin,
            cout,
            kh,
            kw,
        } = shape;
        let api = CudaRuntime::cudnn()?;
        let mut conv = Self {
            input: ptr::null_mut(),
            output: ptr::null_mut(),
            filter: ptr::null_mut(),
            convolution: ptr::null_mut(),
            algorithm: preferred_algo,
            workspace: 0,
        };
        check_cudnn(
            unsafe { (api.create_tensor_descriptor)(&mut conv.input) },
            "cudnnCreateTensorDescriptor",
        )?;
        check_cudnn(
            unsafe { (api.create_tensor_descriptor)(&mut conv.output) },
            "cudnnCreateTensorDescriptor",
        )?;
        check_cudnn(
            unsafe { (api.create_filter_descriptor)(&mut conv.filter) },
            "cudnnCreateFilterDescriptor",
        )?;
        check_cudnn(
            unsafe { (api.create_convolution_descriptor)(&mut conv.convolution) },
            "cudnnCreateConvolutionDescriptor",
        )?;
        check_cudnn(
            unsafe { (api.set_tensor4d_descriptor)(conv.input, layout, data_type, n, cin, h, w) },
            "cudnnSetTensor4dDescriptor",
        )?;
        check_cudnn(
            unsafe { (api.set_tensor4d_descriptor)(conv.output, layout, data_type, n, cout, h, w) },
            "cudnnSetTensor4dDescriptor",
        )?;
        check_cudnn(
            unsafe {
                (api.set_filter4d_descriptor)(conv.filter, data_type, layout, cout, cin, kh, kw)
            },
            "cudnnSetFilter4dDescriptor",
        )?;
        check_cudnn(
            unsafe {
                (api.set_convolution2d_descriptor)(
                    conv.convolution,
                    kh / 2,
                    kw / 2,
                    1,
                    1,
                    1,
                    1,
                    CUDNN_CROSS_CORRELATION,
                    data_type,
                )
            },
            "cudnnSetConvolution2dDescriptor",
        )?;
        check_cudnn(
            unsafe { (api.set_convolution_math_type)(conv.convolution, math_type) },
            "cudnnSetConvolutionMathType",
        )?;

        let mut status = unsafe {
            (api.get_convolution_forward_workspace_size)(
                cudnn,
                conv.input,
                conv.filter,
                conv.convolution,
                conv.output,
                conv.algorithm,
                &mut conv.workspace,
            )
        };
        if status != CUDNN_STATUS_SUCCESS {
            if status != CUDNN_STATUS_NOT_SUPPORTED {
                check_cudnn(status, "cudnnGetConvolutionForwardWorkspaceSize")?;
            }
            conv.algorithm = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
            status = unsafe {
                (api.get_convolution_forward_workspace_size)(
                    cudnn,
                    conv.input,
                    conv.filter,
                    conv.convolution,
                    conv.output,
                    conv.algorithm,
                    &mut conv.workspace,
                )
            };
            check_cudnn(status, "cudnnGetConvolutionForwardWorkspaceSize")?;
        }
        Ok(conv)
    }

    pub fn new_unselected(
        shape: ConvShape,
        tensor_type: c_int,
        compute_type: c_int,
        layout: c_int,
    ) -> Result<Self> {
        let ConvShape {
            n,
            h,
            w,
            cin,
            cout,
            kh,
            kw,
        } = shape;
        let api = CudaRuntime::cudnn()?;
        let mut conv = Self {
            input: ptr::null_mut(),
            output: ptr::null_mut(),
            filter: ptr::null_mut(),
            convolution: ptr::null_mut(),
            algorithm: CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
            workspace: 0,
        };
        check_cudnn(
            unsafe { (api.create_tensor_descriptor)(&mut conv.input) },
            "cudnnCreateTensorDescriptor",
        )?;
        check_cudnn(
            unsafe { (api.create_tensor_descriptor)(&mut conv.output) },
            "cudnnCreateTensorDescriptor",
        )?;
        check_cudnn(
            unsafe { (api.create_filter_descriptor)(&mut conv.filter) },
            "cudnnCreateFilterDescriptor",
        )?;
        check_cudnn(
            unsafe { (api.create_convolution_descriptor)(&mut conv.convolution) },
            "cudnnCreateConvolutionDescriptor",
        )?;
        check_cudnn(
            unsafe { (api.set_tensor4d_descriptor)(conv.input, layout, tensor_type, n, cin, h, w) },
            "cudnnSetTensor4dDescriptor",
        )?;
        check_cudnn(
            unsafe {
                (api.set_tensor4d_descriptor)(conv.output, layout, tensor_type, n, cout, h, w)
            },
            "cudnnSetTensor4dDescriptor",
        )?;
        check_cudnn(
            unsafe {
                (api.set_filter4d_descriptor)(conv.filter, tensor_type, layout, cout, cin, kh, kw)
            },
            "cudnnSetFilter4dDescriptor",
        )?;
        check_cudnn(
            unsafe {
                (api.set_convolution2d_descriptor)(
                    conv.convolution,
                    kh / 2,
                    kw / 2,
                    1,
                    1,
                    1,
                    1,
                    CUDNN_CROSS_CORRELATION,
                    compute_type,
                )
            },
            "cudnnSetConvolution2dDescriptor",
        )?;
        Ok(conv)
    }

    pub fn try_configure_algo(
        &mut self,
        cudnn: CudnnHandle,
        algo: c_int,
        math: c_int,
    ) -> Option<usize> {
        let api = CudaRuntime::cudnn().ok()?;
        if unsafe { (api.set_convolution_math_type)(self.convolution, math) }
            != CUDNN_STATUS_SUCCESS
        {
            return None;
        }
        let mut required = 0usize;
        if unsafe {
            (api.get_convolution_forward_workspace_size)(
                cudnn,
                self.input,
                self.filter,
                self.convolution,
                self.output,
                algo,
                &mut required,
            )
        } != CUDNN_STATUS_SUCCESS
        {
            return None;
        }
        self.algorithm = algo;
        self.workspace = required;
        Some(required)
    }

    pub fn set_math_type(&self, math: c_int) -> Result<()> {
        let api = CudaRuntime::cudnn()?;
        check_cudnn(
            unsafe { (api.set_convolution_math_type)(self.convolution, math) },
            "cudnnSetConvolutionMathType",
        )
    }

    pub fn heuristic_algorithms(
        &self,
        cudnn: CudnnHandle,
    ) -> Result<Vec<CudnnConvolutionFwdAlgoPerf>> {
        let api = CudaRuntime::cudnn()?;
        let mut results = [CudnnConvolutionFwdAlgoPerf {
            algo: 0,
            status: 0,
            time: 0.0,
            memory: 0,
            determinism: 0,
            math_type: 0,
            reserved: [0; 3],
        }; CUDNN_CONVOLUTION_FWD_ALGO_COUNT];
        let mut count: c_int = 0;
        check_cudnn(
            unsafe {
                (api.get_convolution_forward_algorithm_v7)(
                    cudnn,
                    self.input,
                    self.filter,
                    self.convolution,
                    self.output,
                    c_int::try_from(results.len()).unwrap_or(c_int::MAX),
                    &mut count,
                    results.as_mut_ptr(),
                )
            },
            "cudnnGetConvolutionForwardAlgorithm_v7",
        )?;
        Ok(results[..usize::try_from(count).unwrap_or(0).min(results.len())].to_vec())
    }

    pub fn forward_status(
        &self,
        cudnn: CudnnHandle,
        input: CUdeviceptr,
        weight: CUdeviceptr,
        scratch: CUdeviceptr,
        scratch_bytes: usize,
        output: CUdeviceptr,
    ) -> Result<CudnnStatus> {
        let api = CudaRuntime::cudnn()?;
        let one = 1.0f32;
        let zero = 0.0f32;
        Ok(unsafe {
            (api.convolution_forward)(
                cudnn,
                (&one as *const f32).cast(),
                self.input,
                input as *const c_void,
                self.filter,
                weight as *const c_void,
                self.convolution,
                self.algorithm,
                if scratch_bytes > 0 {
                    scratch as *mut c_void
                } else {
                    ptr::null_mut()
                },
                scratch_bytes,
                (&zero as *const f32).cast(),
                self.output,
                output as *mut c_void,
            )
        })
    }

    pub fn forward(
        &self,
        cudnn: CudnnHandle,
        input: CUdeviceptr,
        weight: CUdeviceptr,
        scratch: CUdeviceptr,
        scratch_bytes: usize,
        output: CUdeviceptr,
    ) -> Result<()> {
        let status = self.forward_status(cudnn, input, weight, scratch, scratch_bytes, output)?;
        check_cudnn(status, "cudnnConvolutionForward")
    }
}

impl Drop for CudnnLegacyConv {
    fn drop(&mut self) {
        if let Ok(api) = CudaRuntime::cudnn() {
            unsafe {
                if !self.convolution.is_null() {
                    (api.destroy_convolution_descriptor)(self.convolution);
                }
                if !self.filter.is_null() {
                    (api.destroy_filter_descriptor)(self.filter);
                }
                if !self.output.is_null() {
                    (api.destroy_tensor_descriptor)(self.output);
                }
                if !self.input.is_null() {
                    (api.destroy_tensor_descriptor)(self.input);
                }
            }
        }
    }
}
