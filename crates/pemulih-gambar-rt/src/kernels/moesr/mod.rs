//! MoESR CUDA session: shared resources, session state, and the `KernelSession` implementation.

#[cfg(feature = "cuda")]
mod forward;
#[cfg(feature = "cuda")]
mod forward_fp32;
#[cfg(feature = "hip")]
pub(super) mod hip;
mod memory;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(super) mod metal;
mod network;
#[cfg(feature = "cuda")]
mod plan;
#[cfg(any(feature = "cuda", feature = "hip"))]
mod weights;

#[cfg(feature = "cuda")]
use std::collections::{BTreeMap, HashMap};
#[cfg(feature = "cuda")]
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use pemulih_gambar_common::Shape;
#[cfg(feature = "cuda")]
use pemulih_gambar_common::binary::BinaryReader;
#[cfg(feature = "cuda")]
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
#[cfg(feature = "cuda")]
use pemulih_gambar_common::{
    Digest, ModelFamily, ModelInfo, ModelPackage, Precision, TilingConstraints,
};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::cudnn_set_stream;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::kernels::kernel_images;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUfunction, CUstream};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::{
    CudaEvent, CudaGraphExec, CudaModule, CudaPlanCache, CudaStream, CudnnBackendPlan,
    CudnnDescriptor, CudnnHandleGuard, DeviceBuffer, PlanCacheStatus, PlanShape, PrimaryContext,
    SharedBuffers, device_vram_info, set_func_max_dynamic_shared_size,
};

#[cfg(feature = "cuda")]
use crate::error::{InferError, Result, narrow};
#[cfg(feature = "cuda")]
use crate::kernel::KernelSession;
#[cfg(feature = "cuda")]
use crate::kernels::{drain_on_failure, flag_option, mib_option};
#[cfg(feature = "cuda")]
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};

#[cfg(feature = "cuda")]
use self::memory::checked_shape;
#[cfg(feature = "cuda")]
use self::network::Network;
#[cfg(feature = "cuda")]
use self::weights::{device_weights, fp32_fused_weights, fp32_weights};

// The architecture constants are defined as `u32` because the model file stores them as `u32`;
// the `usize` forms widen losslessly.
const CHANNELS_U32: u32 = 64;
const FULL_HIDDEN_U32: u32 = 170;
const REDUCED_HIDDEN_U32: u32 = 96;
const CHANNELS: usize = CHANNELS_U32 as usize;
const SCALE: i32 = 4;
const FULL_HIDDEN: usize = FULL_HIDDEN_U32 as usize;
const REDUCED_HIDDEN: usize = REDUCED_HIDDEN_U32 as usize;
const THREADS: i32 = 256;
const RGB_LANES: usize = 8;
#[cfg(feature = "cuda")]
const FUSED_ROWS: i32 = 8;
#[cfg(feature = "cuda")]
const FUSED_COLS: i32 = 16;
#[cfg(feature = "cuda")]
const HALO_HALVES: u32 = 180 * 64;
#[cfg(feature = "cuda")]
const FUSED_SHARED_FULL_F16: u32 = (HALO_HALVES + 2 * 192 * 32) * 2;
#[cfg(feature = "cuda")]
const FUSED_SHARED_FULL_F32: u32 = (HALO_HALVES + 3 * 88 * 32) * 2;
#[cfg(feature = "cuda")]
const FUSED_SHARED_REDUCED_F16: u32 = (HALO_HALVES + 2 * 192 * 32) * 2;
#[cfg(feature = "cuda")]
const FUSED_SHARED_REDUCED_F32: u32 = (HALO_HALVES + 3 * 96 * 32) * 2;
#[cfg(feature = "cuda")]
const PROJECT_SHARED_BYTES: u32 = (2 * 324 * 16 + 2 * 3 * 64 * 16) * 2;
#[cfg(feature = "cuda")]
const EXPAND_FP32_SHARED_BYTES: u32 = (16 * 8 * 16 + 16 * 8 * 32) * 4; // 24 KiB
#[cfg(feature = "cuda")]
const PROJECT_FP32_SHARED_BYTES: u32 = (16 * 8 * 16 + 16 * 8 * 32 + 64 * 64) * 4; // 40 KiB
#[cfg(feature = "cuda")]
const DEFAULT_WORKSPACE_MIB: u64 = 512;
#[cfg(feature = "cuda")]
const MAX_WORKSPACE_MIB: u64 = 4096;
#[cfg(feature = "cuda")]
const PLAN_SCHEMA: u32 = 11;
#[cfg(feature = "cuda")]
const SAVED_PLAN_MARKER: u32 = 0x4d42;
const CONFIGURATION: [u32; 10] = [
    3,
    3,
    SCALE as u32,
    2,
    CHANNELS_U32,
    9,
    4,
    3,
    FULL_HIDDEN_U32,
    REDUCED_HIDDEN_U32,
];

#[cfg(feature = "cuda")]
/// Per-pixel element count as the `int` multiplier kernels expect.
fn count_per_pixel(per_pixel: usize) -> Result<i32> {
    narrow(per_pixel, "MoESR per-pixel element count")
}

#[cfg(feature = "cuda")]
fn saturating_i64(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

const fn lanes(count: usize) -> usize {
    (count + 7) & !7
}

const fn expand_width(hidden: usize) -> usize {
    8 * hidden.div_ceil(4)
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum KernelFn {
    PackF32 = 0,
    PackF16 = 1,
    InputBiasNorm = 2,
    GateFull = 3,
    GateReduced = 4,
    Residual = 5,
    ResidualNorm = 6,
    ReduceNorm = 7,
    ExpandResidualNorm = 8,
    ExpandResidualAdd = 9,
    OutputF32 = 10,
    OutputF16 = 11,
    FillNoise = 12,
    GateBranchFull = 13,
    GateBranchReduced = 14,
    ExpandGateFullF16 = 15,
    ExpandGateFullF32 = 16,
    ExpandGateReducedF16 = 17,
    ExpandGateReducedF32 = 18,
    ProjectFullNormF16 = 19,
    ProjectFullResF16 = 20,
    ProjectFullNormF32 = 21,
    ProjectFullResF32 = 22,
    ProjectReducedNormF16 = 23,
    ProjectReducedResF16 = 24,
    ProjectReducedNormF32 = 25,
    ProjectReducedResF32 = 26,
    FillNoiseFp32 = 27,
    PackRgbFp32 = 28,
    InputBiasNormFp32 = 29,
    MishGateFp32 = 30,
    ResidualFp32 = 31,
    ResidualNormFp32 = 32,
    ReduceNormFp32 = 33,
    ExpandResidualNormFp32 = 34,
    ExpandResidualAddFp32 = 35,
    OutputFp32 = 36,
    ExpandGateFp32 = 37,
    GateBranchFp32 = 38,
    ProjectNormFp32 = 39,
    ProjectResFp32 = 40,
}

#[cfg(feature = "cuda")]
const KERNEL_NAMES: [&str; 41] = [
    "pack_rgb_f32",
    "pack_rgb_f16",
    "input_bias_norm",
    "gate_full_nhwc",
    "gate_reduced_nhwc",
    "gated_residual_nhwc",
    "residual_norm_nhwc",
    "reduce_norm_nhwc",
    "expand_residual_norm_nhwc",
    "expand_residual_add_nhwc",
    "output_nhwc_f32",
    "output_nhwc_f16",
    "fill_noise",
    "gate_branch_tiled_full",
    "gate_branch_tiled_reduced",
    "expand_gate_full_f16",
    "expand_gate_full_f32",
    "expand_gate_reduced_f16",
    "expand_gate_reduced_f32",
    "project_full_norm_f16",
    "project_full_res_f16",
    "project_full_norm_f32",
    "project_full_res_f32",
    "project_reduced_norm_f16",
    "project_reduced_res_f16",
    "project_reduced_norm_f32",
    "project_reduced_res_f32",
    "fill_noise_fp32",
    "pack_rgb_fp32",
    "input_bias_norm_fp32",
    "mish_gate_fp32",
    "residual_fp32",
    "residual_norm_fp32",
    "reduce_norm_fp32",
    "expand_residual_norm_fp32",
    "expand_residual_add_fp32",
    "output_fp32",
    "expand_gate_fp32",
    "gate_branch_fp32",
    "project_norm_fp32",
    "project_res_fp32",
];

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct MoesrShape {
    n: i32,
    h: i32,
    w: i32,
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl MoesrShape {
    const fn padded(self) -> Self {
        Self {
            n: self.n,
            h: (self.h + 1) & !1,
            w: (self.w + 1) & !1,
        }
    }

    // `checked_shape` guarantees n, h and w are positive, so the sign reinterpretations below
    // are lossless.
    const fn pixels(self) -> usize {
        (self.n.cast_unsigned() as usize)
            * (self.h.cast_unsigned() as usize)
            * (self.w.cast_unsigned() as usize)
    }

    /// Pixel count for kernel arguments. `checked_shape` bounds the padded pixel count times
    /// the widest per-pixel element count (344) below `i32::MAX`, so this cannot overflow.
    const fn pixels_i32(self) -> i32 {
        self.n * self.h * self.w
    }

    const fn rgb_len(self, fp16: bool) -> usize {
        self.pixels() * 3 * if fp16 { 2 } else { 4 }
    }

    const fn rgb_bytes(self, fp16: bool) -> u64 {
        self.rgb_len(fp16) as u64
    }

    #[cfg(feature = "cuda")]
    const fn nchw(self) -> Shape {
        Shape::nchw(
            self.n.cast_unsigned(),
            3,
            self.h.cast_unsigned(),
            self.w.cast_unsigned(),
        )
    }
}

#[cfg(feature = "cuda")]
struct SharedWeightBuffer {
    _buf: DeviceBuffer,
}

#[cfg(feature = "cuda")]
struct SharedResources {
    primary: PrimaryContext,
    activations: SharedBuffers,
    _module: CudaModule,
    functions: [CUfunction; 41],
    _weights: DeviceBuffer,
    cudnn_shared: Option<CudnnHandleGuard>,
}

// SAFETY: only the cuDNN/cuBLASLt handles here are `!Sync`. They are used solely by
// the session that created these resources; clones open their own handles, so no
// two threads ever use a shared handle at once. Everything else here is `Sync`.
#[cfg(feature = "cuda")]
unsafe impl Sync for SharedResources {}

#[cfg(feature = "cuda")]
pub struct MoesrSession {
    shared: Arc<SharedResources>,
    unfused_weights: Option<Arc<SharedWeightBuffer>>,
    weights: CUdeviceptr,
    cudnn_owned: Option<CudnnHandleGuard>,
    stream: CudaStream,
    complete: CudaEvent,
    timing: [CudaEvent; 2],
    model: Network,
    device_model: Network,
    model_path: Option<PathBuf>,
    model_digest: Digest,
    schema: u32,
    fp16: bool,
    fp32: bool,
    accumulate_fp16: bool,
    fused_gate: bool,
    graph: bool,
    pending: bool,
    workspace_limit: u64,
    executable: Option<CudaGraphExec>,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    scratch: DeviceBuffer,
    initial: Arc<DeviceBuffer>,
    state: Arc<DeviceBuffer>,
    reduced: Arc<DeviceBuffer>,
    normalized: Arc<DeviceBuffer>,
    projected: Arc<DeviceBuffer>,
    gated: Arc<DeviceBuffer>,
    shape: MoesrShape,
    padded: MoesrShape,
    activation_bytes: usize,
    workspace_bytes: usize,
    peak_workspace_bytes: usize,
    timed_plans: i32,
    setup_ms: [f64; 4],
    device_used: [u64; 4],
    cache_dir: Option<PathBuf>,
    cache_environment: Digest,
    plan_key: Digest,
    cache_environment_error: String,
    plan_cache: CudaPlanCache,
    warnings: Vec<String>,
    plans: BTreeMap<PlanShape, CudnnBackendPlan>,
    variants: HashMap<[CUdeviceptr; 4], CudnnDescriptor>,
}

#[cfg(feature = "cuda")]
impl MoesrSession {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 && package.schema != ModelFamily::MoESR.expected_schema() {
            return Err(InferError::InvalidArgument(
                "Unsupported MoESR model payload version".into(),
            ));
        }
        let mut reader = BinaryReader::new(package.section(1));
        for &expected in &CONFIGURATION {
            if reader.read_u32()? != expected {
                return Err(InferError::InvalidArgument(
                    "Unsupported MoESR model architecture".into(),
                ));
            }
        }
        if reader.remaining_len() != 0 || package.section(4).len() != 32 {
            return Err(InferError::InvalidArgument("Invalid MoESR metadata".into()));
        }
        let schema = package.schema;
        let src_elem = if schema == 1 { 2 } else { 4 };
        let model = Network::source(schema);
        let data = package.section(3);
        if !package.section(2).is_empty() || data.len() != model.bytes {
            return Err(InferError::InvalidArgument(
                "Invalid MoESR weight layout".into(),
            ));
        }
        if !matches!(
            options.precision,
            Precision::Mixed | Precision::Fp16 | Precision::Fp32
        ) {
            return Err(InferError::InvalidArgument(
                "Unsupported MoESR session precision".into(),
            ));
        }

        let mut workspace_limit = DEFAULT_WORKSPACE_MIB << 20;
        let mut fused_gate = true;
        for (name, &value) in &options.kernel_options {
            match name.as_str() {
                "workspace_mib" => {
                    workspace_limit = mib_option("MoESR option", name, value, MAX_WORKSPACE_MIB)?;
                }
                "fused_gate" => fused_gate = flag_option("MoESR option", name, value)?,
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Unknown MoESR option: {name} (expected workspace_mib or fused_gate)"
                    )));
                }
            }
        }

        let fp16 = options.precision == Precision::Fp16;
        let fp32 = options.precision == Precision::Fp32;
        let accumulate_fp16 = fp16;
        let device_model = if fp32 {
            if fused_gate {
                Network::fp32_fused()
            } else {
                Network::fp32()
            }
        } else {
            Network::new(true, fused_gate)
        };

        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::MoESR);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; 41];
        for (i, name) in KERNEL_NAMES.iter().enumerate() {
            functions[i] = module.function(name)?;
        }
        for (kernel, shared_bytes) in [
            (KernelFn::ExpandGateFullF16, FUSED_SHARED_FULL_F16),
            (KernelFn::ExpandGateFullF32, FUSED_SHARED_FULL_F32),
            (KernelFn::ExpandGateReducedF16, FUSED_SHARED_REDUCED_F16),
            (KernelFn::ExpandGateReducedF32, FUSED_SHARED_REDUCED_F32),
            (KernelFn::ProjectFullNormF16, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectFullResF16, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectFullNormF32, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectFullResF32, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectReducedNormF16, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectReducedResF16, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectReducedNormF32, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectReducedResF32, PROJECT_SHARED_BYTES),
            (KernelFn::ExpandGateFp32, EXPAND_FP32_SHARED_BYTES),
            (KernelFn::ProjectNormFp32, PROJECT_FP32_SHARED_BYTES),
            (KernelFn::ProjectResFp32, PROJECT_FP32_SHARED_BYTES),
        ] {
            set_func_max_dynamic_shared_size(functions[kernel as usize], shared_bytes as usize)?;
        }

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let timing = [
            CudaEvent::new(primary.context, false)?,
            CudaEvent::new(primary.context, false)?,
        ];
        let cudnn_shared = CudnnHandleGuard::create()?;

        let packed = if fp32 {
            if fused_gate {
                fp32_fused_weights(&model, &device_model, data, src_elem)
            } else {
                fp32_weights(&model, &device_model, data, src_elem)
            }
        } else {
            device_weights(
                &model,
                &device_model,
                data,
                fused_gate,
                accumulate_fp16,
                src_elem,
            )
        };
        let dev_weights = DeviceBuffer::alloc(
            primary.context,
            primary.device,
            packed.len(),
            "MoESR device weights",
        )?;
        dev_weights.upload(&packed)?;
        let weights_ptr = dev_weights.as_ptr();

        let (cache_environment, cache_environment_error) = if let Some(dir) = &options.cache_dir
            && !dir.as_os_str().is_empty()
        {
            match Self::compute_cache_env(
                &package.digest,
                image,
                primary.device,
                fp16,
                fp32,
                fused_gate,
                workspace_limit,
            ) {
                Ok(digest) => (digest, String::new()),
                Err(err) => ([0u8; 32], err.to_string()),
            }
        } else {
            ([0u8; 32], String::new())
        };

        let ctx = primary.context;
        let shared = Arc::new(SharedResources {
            primary,
            activations: SharedBuffers::default(),
            _module: module,
            functions,
            _weights: dev_weights,
            cudnn_shared: Some(cudnn_shared),
        });

        Ok(Self {
            shared,
            unfused_weights: None,
            weights: weights_ptr,
            cudnn_owned: None,
            stream,
            complete,
            timing,
            model,
            device_model,
            model_path: package.path.clone(),
            model_digest: package.digest,
            schema,
            fp16,
            fp32,
            accumulate_fp16,
            fused_gate,
            graph: options.enable_cuda_graph,
            pending: false,
            workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            initial: DeviceBuffer::empty(ctx).into(),
            state: DeviceBuffer::empty(ctx).into(),
            reduced: DeviceBuffer::empty(ctx).into(),
            normalized: DeviceBuffer::empty(ctx).into(),
            projected: DeviceBuffer::empty(ctx).into(),
            gated: DeviceBuffer::empty(ctx).into(),
            shape: MoesrShape::default(),
            padded: MoesrShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            timed_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: options
                .cache_dir
                .clone()
                .filter(|p| !p.as_os_str().is_empty()),
            cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error,
            plan_cache: CudaPlanCache::new(ModelFamily::MoESR.id(), PLAN_SCHEMA, true),
            warnings: Vec::new(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        })
    }

    fn cudnn_raw(&self) -> pemulih_gambar_cuda::sys::cudnn::CudnnHandle {
        self.cudnn_owned
            .as_ref()
            .or(self.shared.cudnn_shared.as_ref())
            .expect("cuDNN handle initialized")
            .raw()
    }

    fn bind_stream(&self, stream: CUstream) -> Result<()> {
        cudnn_set_stream(self.cudnn_raw(), stream)?;
        Ok(())
    }

    fn wait(&mut self) -> Result<()> {
        if self.pending {
            self.complete.synchronize()?;
            self.pending = false;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl Drop for MoesrSession {
    fn drop(&mut self) {
        if self.shared.primary.scope().is_ok() {
            if self.pending {
                let _ = self.complete.synchronize();
            }
            let _ = self.stream.synchronize();
            self.release_shape();
        }
    }
}

#[cfg(feature = "cuda")]
impl MoesrSession {
    /// Uploads `input`, runs the prepared shape on the session stream, and
    /// downloads into `output`, returning once the copy back has finished.
    fn round_trip(&mut self, input: &[u8], output: &mut [u8]) -> Result<()> {
        let stream = self.stream.raw();
        self.stage_in.upload_async(input, stream)?;
        self.execute(self.stage_in.as_ptr(), self.stage_out.as_ptr(), stream)?;
        self.stage_out.download_async(output, stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Orders `stream` after this session's previous batch, then enqueues the next one.
    fn enqueue_after_pending(&mut self, input: u64, output: u64, stream: CUstream) -> Result<()> {
        if self.pending {
            self.complete.wait_in(stream)?;
        }
        self.execute(input, output, stream)?;
        self.pending = true;
        self.complete.record(stream)?;
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl KernelSession for MoesrSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "moesr",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 2,
            minimum: 2,
            internal_border: 0,
            fixed_spatial_through: 0,
        }
    }

    fn tensors(&self) -> IoDesc {
        let dtype = if self.fp16 {
            Dtype::Float16
        } else {
            Dtype::Float32
        };
        IoDesc {
            input: TensorDesc {
                name: "input",
                shape: Shape {
                    rank: 4,
                    dimensions: [0, 3, 0, 0],
                },
                dtype,
                bytes: 0,
            },
            output: TensorDesc {
                name: "output",
                shape: Shape {
                    rank: 4,
                    dimensions: [0, 3, 0, 0],
                },
                dtype,
                bytes: 0,
            },
        }
    }

    fn describe(&self, request: Shape) -> Result<IoDesc> {
        let concrete = checked_shape(request)?;
        let mut io = self.tensors();
        io.input.shape = request;
        io.input.bytes = concrete.rgb_bytes(self.fp16);
        io.output.shape = MoesrShape {
            n: concrete.n,
            h: SCALE * concrete.h,
            w: SCALE * concrete.w,
        }
        .nchw();
        io.output.bytes = io.input.bytes * ((SCALE as u64) * (SCALE as u64));
        Ok(io)
    }

    fn estimate_memory(&self, request: Shape) -> Result<MemoryInfo> {
        let concrete = checked_shape(request)?;
        let p = concrete.padded();
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let sizes = self.activation_sizes(p);
        let act_bytes: usize = sizes.iter().sum();
        Ok(MemoryInfo {
            buffer_bytes: [
                self.device_model.bytes as u64,
                act_bytes as u64,
                if self.shape == concrete {
                    self.workspace_bytes as u64
                } else {
                    self.workspace_limit
                },
                if self.graph {
                    concrete.rgb_bytes(self.fp16) * (1 + (SCALE as u64) * (SCALE as u64))
                } else {
                    0
                },
            ],
            device_free: vram.free_bytes as u64,
            device_total: vram.total_bytes as u64,
        })
    }

    fn prepare_shape(&mut self, request: Shape) -> Result<()> {
        let concrete = checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare_with_fallback(concrete)
    }

    fn run_host(&mut self, request: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let concrete = checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare_with_fallback(concrete)?;
        self.wait()?;
        self.ensure_staging()?;
        let input_bytes = concrete.rgb_len(self.fp16);
        let output_bytes = input_bytes * (SCALE as usize) * (SCALE as usize);
        self.round_trip(&input[..input_bytes], &mut output[..output_bytes])
            .inspect_err(|_| {
                let _ = self.stream.synchronize();
            })
    }

    fn enqueue_device(
        &mut self,
        request: Shape,
        input: u64,
        output: u64,
        stream: CUstream,
    ) -> Result<()> {
        let concrete = checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare_with_fallback(concrete)?;
        let res = self.enqueue_after_pending(input, output, stream);
        drain_on_failure(res, stream, &mut self.pending, &mut self.warnings)
    }

    fn device_io(&self, request: Shape) -> Result<Option<(u64, u64)>> {
        let shape = checked_shape(request)?;
        Ok((self.executable.is_some() && self.shape == shape)
            .then(|| (self.stage_in.as_ptr(), self.stage_out.as_ptr())))
    }

    fn session_info(&self) -> SessionInfo {
        let status = match self.plan_cache.status {
            PlanCacheStatus::Disabled => CacheStatus::Disabled,
            PlanCacheStatus::Miss => CacheStatus::Miss,
            PlanCacheStatus::Hit => CacheStatus::Hit,
            PlanCacheStatus::Rebuilt => CacheStatus::Rebuilt,
            PlanCacheStatus::Unavailable => CacheStatus::Unavailable,
        };
        let mut info = SessionInfo {
            cache_status: status,
            prepared_input: None,
            buffer_bytes: [self.device_model.bytes as u64, 0, 0, 0],
            startup_device_used_bytes: [0; 4],
            model_load_ms: 0.0,
            shape_setup_ms: [0.0; 4],
        };
        if self.shape.n > 0 {
            info.prepared_input = Some(self.padded.nchw());
            info.buffer_bytes[1] = self.activation_bytes as u64;
            info.buffer_bytes[2] = self.workspace_bytes as u64;
            info.buffer_bytes[3] = if self.stage_in.as_ptr() != 0 {
                self.shape.rgb_bytes(self.fp16) * (1 + (SCALE as u64) * (SCALE as u64))
            } else {
                0
            };
            info.startup_device_used_bytes = self.device_used;
            info.shape_setup_ms = self.setup_ms;
        }
        info
    }

    fn cache_message(&self) -> &str {
        &self.plan_cache.diagnostic
    }

    fn kernel_message(&self) -> String {
        let base = if self.fp32 {
            if self.fused_gate {
                "MoESR fused NHWC FP32 (strict IEEE, no TF32)"
            } else {
                "MoESR NHWC FP32 (strict IEEE, no TF32)"
            }
        } else if self.fp16 {
            if self.fused_gate {
                "MoESR fused NHWC FP16"
            } else {
                "MoESR NHWC FP16"
            }
        } else if self.fused_gate {
            "MoESR fused NHWC mixed precision"
        } else {
            "MoESR NHWC mixed precision"
        };
        if self.warnings.is_empty() {
            base.to_string()
        } else {
            format!("{base}; {}", self.warnings.join("; "))
        }
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        vec![
            ("timed_plans", i64::from(self.timed_plans)),
            ("plan_workspace_bytes", saturating_i64(self.workspace_bytes)),
            ("fused_gate", i64::from(self.fused_gate)),
            (
                "peak_plan_workspace_bytes",
                saturating_i64(self.peak_workspace_bytes),
            ),
        ]
    }

    fn clone_shared(&self) -> Option<Box<dyn KernelSession>> {
        let _scope = self.shared.primary.scope().ok()?;
        let ctx = self.shared.primary.context;
        let cudnn_owned = CudnnHandleGuard::create().ok()?;
        let stream = CudaStream::new_non_blocking(ctx).ok()?;
        let complete = CudaEvent::new(ctx, true).ok()?;
        let timing = [
            CudaEvent::new(ctx, false).ok()?,
            CudaEvent::new(ctx, false).ok()?,
        ];
        Some(Box::new(Self {
            shared: Arc::clone(&self.shared),
            unfused_weights: self.unfused_weights.as_ref().map(Arc::clone),
            weights: self.weights,
            cudnn_owned: Some(cudnn_owned),
            stream,
            complete,
            timing,
            model: self.model.clone(),
            device_model: self.device_model.clone(),
            model_path: self.model_path.clone(),
            model_digest: self.model_digest,
            schema: self.schema,
            fp16: self.fp16,
            fp32: self.fp32,
            accumulate_fp16: self.accumulate_fp16,
            fused_gate: self.fused_gate,
            graph: self.graph,
            pending: false,
            workspace_limit: self.workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            initial: DeviceBuffer::empty(ctx).into(),
            state: DeviceBuffer::empty(ctx).into(),
            reduced: DeviceBuffer::empty(ctx).into(),
            normalized: DeviceBuffer::empty(ctx).into(),
            projected: DeviceBuffer::empty(ctx).into(),
            gated: DeviceBuffer::empty(ctx).into(),
            shape: MoesrShape::default(),
            padded: MoesrShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            timed_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: self.cache_dir.clone(),
            cache_environment: self.cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error: self.cache_environment_error.clone(),
            plan_cache: CudaPlanCache::new(ModelFamily::MoESR.id(), PLAN_SCHEMA, true),
            warnings: self.warnings.clone(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        }))
    }
}

#[cfg(feature = "vulkan")]
pub(super) mod vulkan;
