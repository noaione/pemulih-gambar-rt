//! FiGSR kernel session: shared CUDA resources, construction, and the `KernelSession` implementation.

#[cfg(feature = "cuda")]
mod forward;
#[cfg(feature = "hip")]
pub(super) mod hip;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(super) mod metal;
mod memory;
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
use pemulih_gambar_common::binary::BinaryReader;
#[cfg(feature = "cuda")]
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
#[cfg(feature = "cuda")]
use pemulih_gambar_common::{
    Digest, ModelFamily, ModelInfo, ModelPackage, Precision, Shape, TilingConstraints,
};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::kernels::kernel_images;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUfunction, CUstream};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::sys::cufft::{CUFFT_C2R, CUFFT_R2C};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::{
    CudaEvent, CudaGraphExec, CudaModule, CudaPlanCache, CudaRuntime, CudaStream, CudnnBackendPlan,
    CudnnDescriptor, CudnnHandleGuard, CufftPlan, DeviceBuffer, PlanCacheStatus, PlanKeyBuilder,
    PrimaryContext, SharedBuffers, device_vram_info, estimate_many_2d,
    set_func_max_shared_carveout,
};

#[cfg(feature = "cuda")]
use self::forward::{KERNEL_NAMES, KernelFn};
#[cfg(feature = "cuda")]
use self::memory::{FigsrShape, checked_shape};
#[cfg(feature = "cuda")]
use self::network::Network;
#[cfg(feature = "cuda")]
use crate::error::{InferError, Result};
#[cfg(feature = "cuda")]
use crate::kernel::KernelSession;
#[cfg(feature = "cuda")]
use crate::kernels::drain_on_failure;
#[cfg(feature = "cuda")]
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};

const SCALE: i32 = 2;
const BORDER: i32 = 4;
const FEATURES: i32 = 32;
const HIDDEN: i32 = 80;
const FOURIER: i32 = 8;
const GROUP_BLOCKS: u32 = 12;
#[cfg(feature = "cuda")]
const COMPACT_EXPANSION: usize = 7 * (FOURIER as usize);
#[cfg(feature = "cuda")]
const PLAN_SCHEMA: u32 = 2;
#[cfg(feature = "cuda")]
const SAVED_PLAN_MARKER: u32 = 0x4647;
const CONFIGURATION: [u32; 11] = [
    3,
    3,
    SCALE as u32,
    BORDER as u32,
    2,
    FEATURES as u32,
    GROUP_BLOCKS,
    HIDDEN as u32,
    FOURIER as u32,
    13,
    17,
];

#[cfg(feature = "cuda")]
struct SharedResources {
    primary: PrimaryContext,
    activations: SharedBuffers,
    _module: CudaModule,
    _cudnn: CudnnHandleGuard,
    weights: DeviceBuffer,
    functions: [CUfunction; KERNEL_NAMES.len()],
}

// SAFETY: only the cuDNN/cuBLASLt handles here are `!Sync`. They are used solely by
// the session that created these resources; clones open their own handles, so no
// two threads ever use a shared handle at once. Everything else here is `Sync`.
#[cfg(feature = "cuda")]
unsafe impl Sync for SharedResources {}

#[cfg(feature = "cuda")]
pub struct FigsrSession {
    shared: Arc<SharedResources>,
    cudnn: Option<CudnnHandleGuard>,
    stream: CudaStream,
    complete: CudaEvent,
    tuning_events: Option<[CudaEvent; 2]>,
    fft_plans: Option<[CufftPlan; 2]>,
    net: Network,
    fp16: bool,
    fp32: bool,
    graph: bool,
    pending: bool,
    tune_convolutions: bool,
    fp32_nchw: bool,
    fp16_expand_accumulation: bool,
    fuse_row_gate: bool,
    fuse_spatial_branch: bool,
    fuse_expand_gate: bool,
    executable: Option<CudaGraphExec>,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    conv_workspace: DeviceBuffer,
    fft_workspace: Arc<DeviceBuffer>,
    buffers: Vec<Arc<DeviceBuffer>>,
    buffer_ptrs: [CUdeviceptr; 10],
    shape: FigsrShape,
    activation_bytes: usize,
    conv_bytes: usize,
    fft_bytes: usize,
    fp32_fallbacks: i32,
    timed_candidates: i32,
    changed_plans: i32,
    setup_ms: [f64; 4],
    device_used: [u64; 4],
    cache_dir: Option<PathBuf>,
    cache_environment: Digest,
    plan_key: Digest,
    cache_environment_error: String,
    plan_cache: CudaPlanCache,
    warnings: Vec<String>,
    plans: BTreeMap<[i32; 7], CudnnBackendPlan>,
    variants: HashMap<[CUdeviceptr; 3], CudnnDescriptor>,
}

#[cfg(feature = "cuda")]
impl FigsrSession {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 {
            return Err(InferError::InvalidArgument(
                "Unsupported FiGSR model payload version".into(),
            ));
        }
        let source_net = Network::new(4);
        let mut arch = BinaryReader::new(package.section(1));
        for expected in CONFIGURATION {
            if arch.read_u32()? != expected {
                return Err(InferError::InvalidArgument(
                    "Unsupported FiGSR architecture".into(),
                ));
            }
        }
        let data = package.section(3);
        if !arch.is_empty()
            || !package.section(2).is_empty()
            || package.section(4).len() != 32
            || data.len() != source_net.bytes
        {
            return Err(InferError::InvalidArgument(
                "Invalid FiGSR metadata or weights".into(),
            ));
        }

        let fp16 = options.precision == Precision::Fp16;
        let fp32 = options.precision == Precision::Fp32;

        let mut tune_convolutions = false;
        let mut fp32_nchw = false;
        let mut fp16_expand_accumulation = false;
        let mut fuse_row_gate = false;
        // On by default in the half modes: 12% (fp16) and 27% (mixed) faster at the same PSNR.
        let mut fuse_expand_gate = !fp32;
        let mut fuse_spatial_branch = !fp32;
        let (
            mut tune_seen,
            mut layout_seen,
            mut expand_seen,
            mut row_seen,
            mut fusion_seen,
            mut spatial_seen,
        ) = (false, false, false, false, false, false);

        for (name, &value) in &options.kernel_options {
            if value != 0 && value != 1 {
                return Err(InferError::InvalidArgument(
                    "FiGSR kernel options require a value of 0 or 1".into(),
                ));
            }
            match name.as_str() {
                "tune_convolutions" if !tune_seen => {
                    tune_seen = true;
                    tune_convolutions = value != 0;
                }
                "fp32_nchw" if !layout_seen => {
                    layout_seen = true;
                    fp32_nchw = value != 0;
                }
                "fp16_expand_accumulation" if !expand_seen => {
                    expand_seen = true;
                    fp16_expand_accumulation = value != 0;
                }
                "fuse_row_gate" if !row_seen => {
                    row_seen = true;
                    fuse_row_gate = value != 0;
                }
                "fuse_expand_gate" if !fusion_seen => {
                    fusion_seen = true;
                    fuse_expand_gate = value != 0;
                }
                "fuse_spatial_branch" if !spatial_seen => {
                    spatial_seen = true;
                    fuse_spatial_branch = value != 0;
                }
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Invalid or duplicate FiGSR kernel option: {name}"
                    )));
                }
            }
        }

        let mut warnings = Vec::new();
        if !fp32 && fp32_nchw {
            warnings.push("Disabled FiGSR fp32_nchw: requires FP32 precision".into());
            fp32_nchw = false;
        }
        if (fp16 || fp32) && fp16_expand_accumulation {
            warnings
                .push("Disabled FiGSR fp16_expand_accumulation: requires mixed precision".into());
            fp16_expand_accumulation = false;
        }
        if (fp16 || fp32) && fuse_row_gate {
            warnings.push("Disabled FiGSR fuse_row_gate: requires mixed precision".into());
            fuse_row_gate = false;
        }
        if fp32 && fuse_expand_gate {
            warnings
                .push("Disabled FiGSR fuse_expand_gate: requires mixed or FP16 precision".into());
            fuse_expand_gate = false;
        }
        if fp32 && fuse_spatial_branch {
            warnings.push(
                "Disabled FiGSR fuse_spatial_branch: requires mixed or FP16 precision".into(),
            );
            fuse_spatial_branch = false;
        }
        if fuse_spatial_branch && fuse_row_gate {
            warnings.push(
                "Disabled FiGSR fuse_row_gate: fuse_spatial_branch covers the row branch".into(),
            );
            fuse_row_gate = false;
        }

        let net = if fp32 {
            source_net.clone()
        } else {
            Network::new(2)
        };

        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        // Verify cuFFT 12 is loadable upfront (matches CufftApi constructor in C++).
        let _ = CudaRuntime::cufft()?;
        let (cubins, ptx) = kernel_images(ModelFamily::FiGSR);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; KERNEL_NAMES.len()];
        for (idx, name) in KERNEL_NAMES.iter().enumerate() {
            functions[idx] = module.function(name)?;
        }
        for kernel in [
            KernelFn::ExpandGateF16,
            KernelFn::ExpandGateF32,
            KernelFn::SpatialBranches,
            KernelFn::ProjectResidualF16,
            KernelFn::ProjectResidualF32,
            KernelFn::SpectralMix,
        ] {
            set_func_max_shared_carveout(functions[kernel as usize])?;
        }

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let tuning_events = if tune_convolutions {
            Some([
                CudaEvent::new(primary.context, false)?,
                CudaEvent::new(primary.context, false)?,
            ])
        } else {
            None
        };
        let cudnn_guard = CudnnHandleGuard::create()?;
        let weight_bytes = if fp32 {
            net.bytes
        } else {
            net.spatial_weights(net.blocks.len())
        };
        let weights =
            DeviceBuffer::alloc_unchecked(primary.context, weight_bytes, "FiGSR weights")?;
        if fp32_nchw {
            let packed = net.nchw_body_weights(data);
            weights.upload(&packed)?;
        } else if fp32 {
            weights.upload(data)?;
        } else {
            let mut packed = net.half_weights(&source_net, data)?;
            net.push_kernel_weights(&mut packed);
            weights.upload(&packed)?;
        }

        let mut cache_dir = None;
        let mut cache_environment = [0u8; 32];
        let mut cache_environment_error = String::new();
        if tune_convolutions && let Some(dir) = &options.cache_dir {
            match PlanKeyBuilder::new(
                ModelFamily::FiGSR.id(),
                PLAN_SCHEMA,
                &package.digest,
                image,
                primary.device,
            ) {
                Ok(key) => {
                    cache_dir = Some(dir.clone());
                    cache_environment = key
                        .flag(fp32)
                        .flag(fp16)
                        .flag(fp32_nchw)
                        .flag(fp16_expand_accumulation)
                        .flag(fuse_row_gate)
                        .flag(fuse_expand_gate)
                        .flag(fuse_spatial_branch)
                        .finish();
                }
                Err(e) => cache_environment_error = e.to_string(),
            }
        }

        let context = primary.context;
        let shared = Arc::new(SharedResources {
            primary,
            activations: SharedBuffers::default(),
            _module: module,
            _cudnn: cudnn_guard,
            weights,
            functions,
        });

        Ok(Self {
            shared,
            cudnn: None,
            stream,
            complete,
            tuning_events,
            fft_plans: None,
            net,
            fp16,
            fp32,
            graph: options.enable_cuda_graph,
            pending: false,
            tune_convolutions,
            fp32_nchw,
            fp16_expand_accumulation,
            fuse_row_gate,
            fuse_expand_gate,
            fuse_spatial_branch,
            executable: None,
            stage_in: DeviceBuffer::empty(context),
            stage_out: DeviceBuffer::empty(context),
            conv_workspace: DeviceBuffer::empty(context),
            fft_workspace: DeviceBuffer::empty(context).into(),
            buffers: Vec::new(),
            buffer_ptrs: [0; 10],
            shape: FigsrShape::default(),
            activation_bytes: 0,
            conv_bytes: 0,
            fft_bytes: 0,
            fp32_fallbacks: 0,
            timed_candidates: 0,
            changed_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir,
            cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error,
            plan_cache: CudaPlanCache::new(ModelFamily::FiGSR.id(), PLAN_SCHEMA, true),
            warnings,
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        })
    }

    fn cudnn_raw(&self) -> pemulih_gambar_cuda::sys::cudnn::CudnnHandle {
        self.cudnn.as_ref().unwrap_or(&self.shared._cudnn).raw()
    }

    fn wait(&mut self) -> Result<()> {
        if !self.pending {
            return Ok(());
        }
        self.complete.synchronize()?;
        self.pending = false;
        Ok(())
    }

    fn release_shape(&mut self) {
        self.executable = None;
        self.variants.clear();
        self.plans.clear();
        self.plan_cache = CudaPlanCache::new(ModelFamily::FiGSR.id(), PLAN_SCHEMA, true);
        self.fft_plans = None;
        let ctx = self.shared.primary.context;
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.conv_workspace = DeviceBuffer::empty(ctx);
        self.fft_workspace = DeviceBuffer::empty(ctx).into();
        self.buffers.clear();
        self.buffer_ptrs = [0; 10];
        self.shape = FigsrShape::default();
        self.activation_bytes = 0;
        self.conv_bytes = 0;
        self.fft_bytes = 0;
        self.fp32_fallbacks = 0;
        self.timed_candidates = 0;
        self.changed_plans = 0;
        self.setup_ms = [0.0; 4];
        self.device_used = [0; 4];
    }
}

#[cfg(feature = "cuda")]
impl Drop for FigsrSession {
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
impl FigsrSession {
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
impl KernelSession for FigsrSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "figsr",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 2,
            minimum: 6,
            internal_border: 8,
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
                    dimensions: [0, 3, 0, 0],
                    rank: 4,
                },
                dtype,
                bytes: 0,
            },
            output: TensorDesc {
                name: "output",
                shape: Shape {
                    dimensions: [0, 3, 0, 0],
                    rank: 4,
                },
                dtype,
                bytes: 0,
            },
        }
    }

    fn describe(&self, request: Shape) -> Result<IoDesc> {
        let input = checked_shape(request)?;
        let mut io = self.tensors();
        io.input.shape = request;
        io.input.bytes = self.rgb_bytes(input) as u64;
        io.output.shape = FigsrShape {
            n: input.n,
            h: input.h * SCALE,
            w: input.w * SCALE,
        }
        .nchw();
        io.output.bytes = io.input.bytes * (SCALE as u64) * (SCALE as u64);
        Ok(io)
    }

    fn estimate_memory(&self, request: Shape) -> Result<MemoryInfo> {
        let input = checked_shape(request)?;
        let padded = input.padded();
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let sizes = self.activation_sizes(padded);
        let act_bytes: u64 = sizes.iter().map(|&s| s as u64).sum();
        let workspace = if self.shape == input {
            (self.conv_bytes + self.fft_bytes) as u64
        } else {
            let dims = [padded.h, padded.w];
            let batch = padded.n * FOURIER;
            let r2c = estimate_many_2d(dims, CUFFT_R2C, batch)?;
            let c2r = estimate_many_2d(dims, CUFFT_C2R, batch)?;
            ((vram.free_bytes / 2).min(256usize << 20) + r2c.max(c2r)) as u64
        };
        let io_bytes = if self.graph {
            (self.rgb_bytes(input) * (1 + (SCALE as usize) * (SCALE as usize))) as u64
        } else {
            0
        };
        Ok(MemoryInfo {
            buffer_bytes: [
                self.shared.weights.len() as u64,
                act_bytes,
                workspace,
                io_bytes,
            ],
            device_free: vram.free_bytes as u64,
            device_total: vram.total_bytes as u64,
        })
    }

    fn prepare_shape(&mut self, request: Shape) -> Result<()> {
        let _scope = self.shared.primary.scope()?;
        let shape = checked_shape(request)?;
        self.prepare_with_fallback(shape)
    }

    fn run_host(&mut self, request: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let _scope = self.shared.primary.scope()?;
        let shape = checked_shape(request)?;
        self.prepare_with_fallback(shape)?;
        self.wait()?;
        self.ensure_staging()?;
        let bytes = self.rgb_bytes(self.shape);
        let out_bytes = bytes * (SCALE as usize) * (SCALE as usize);
        self.round_trip(&input[..bytes], &mut output[..out_bytes])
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
        let _scope = self.shared.primary.scope()?;
        let shape = checked_shape(request)?;
        self.prepare_with_fallback(shape)?;
        let res = self.enqueue_after_pending(input, output, stream);
        drain_on_failure(res, stream, &mut self.pending, &mut self.warnings)
    }

    fn device_io(&self, request: Shape) -> Result<Option<(u64, u64)>> {
        let shape = checked_shape(request)?;
        Ok((self.executable.is_some() && self.shape == shape)
            .then(|| (self.stage_in.as_ptr(), self.stage_out.as_ptr())))
    }

    fn session_info(&self) -> SessionInfo {
        let cache_status = if !self.tune_convolutions {
            CacheStatus::Disabled
        } else {
            match self.plan_cache.status {
                PlanCacheStatus::Disabled => CacheStatus::Disabled,
                PlanCacheStatus::Miss => CacheStatus::Miss,
                PlanCacheStatus::Hit => CacheStatus::Hit,
                PlanCacheStatus::Rebuilt => CacheStatus::Rebuilt,
                PlanCacheStatus::Unavailable => CacheStatus::Unavailable,
            }
        };
        SessionInfo {
            cache_status,
            prepared_input: (self.shape.n != 0).then(|| self.shape.padded().nchw()),
            buffer_bytes: [
                self.shared.weights.len() as u64,
                if self.shape.n != 0 {
                    self.activation_bytes as u64
                } else {
                    0
                },
                if self.shape.n != 0 {
                    (self.conv_bytes + self.fft_bytes) as u64
                } else {
                    0
                },
                if self.shape.n != 0 && !self.stage_in.is_empty() {
                    (self.rgb_bytes(self.shape) * (1 + (SCALE as usize) * (SCALE as usize))) as u64
                } else {
                    0
                },
            ],
            startup_device_used_bytes: if self.shape.n != 0 {
                self.device_used
            } else {
                [0; 4]
            },
            model_load_ms: 0.0,
            shape_setup_ms: if self.shape.n != 0 {
                self.setup_ms
            } else {
                [0.0; 4]
            },
        }
    }

    fn cache_message(&self) -> &str {
        &self.plan_cache.diagnostic
    }

    fn kernel_message(&self) -> String {
        let base = if self.fp32_nchw {
            "FiGSR FP32 with NCHW expansion and projection and FP32 cuFFT"
        } else if self.fp32 {
            "FiGSR NHWC FP32 with FP32 cuFFT"
        } else if self.fp16 {
            "FiGSR NHWC FP16 with FP32 cuFFT"
        } else {
            "FiGSR NHWC mixed precision with FP32 cuFFT"
        };
        if self.warnings.is_empty() {
            base.to_string()
        } else {
            format!("{base}; {}", self.warnings.join("; "))
        }
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        let mut out = vec![
            (
                "fp32_accumulation_fallbacks",
                i64::from(self.fp32_fallbacks),
            ),
            (
                "cufft_workspace_bytes",
                i64::try_from(self.fft_bytes).unwrap_or(i64::MAX),
            ),
        ];
        if self.tune_convolutions {
            out.push((
                "timed_convolution_candidates",
                i64::from(self.timed_candidates),
            ));
            out.push(("changed_convolution_plans", i64::from(self.changed_plans)));
        }
        out
    }

    fn clone_shared(&self) -> Option<Box<dyn KernelSession>> {
        let _scope = self.shared.primary.scope().ok()?;
        let ctx = self.shared.primary.context;
        let cudnn = CudnnHandleGuard::create().ok()?;
        let stream = CudaStream::new_non_blocking(ctx).ok()?;
        let complete = CudaEvent::new(ctx, true).ok()?;
        let tuning_events = if self.tune_convolutions {
            Some([
                CudaEvent::new(ctx, false).ok()?,
                CudaEvent::new(ctx, false).ok()?,
            ])
        } else {
            None
        };
        Some(Box::new(Self {
            shared: Arc::clone(&self.shared),
            cudnn: Some(cudnn),
            stream,
            complete,
            tuning_events,
            fft_plans: None,
            net: self.net.clone(),
            fp16: self.fp16,
            fp32: self.fp32,
            graph: self.graph,
            pending: false,
            tune_convolutions: self.tune_convolutions,
            fp32_nchw: self.fp32_nchw,
            fp16_expand_accumulation: self.fp16_expand_accumulation,
            fuse_row_gate: self.fuse_row_gate,
            fuse_expand_gate: self.fuse_expand_gate,
            fuse_spatial_branch: self.fuse_spatial_branch,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            conv_workspace: DeviceBuffer::empty(ctx),
            fft_workspace: DeviceBuffer::empty(ctx).into(),
            buffers: Vec::new(),
            buffer_ptrs: [0; 10],
            shape: FigsrShape::default(),
            activation_bytes: 0,
            conv_bytes: 0,
            fft_bytes: 0,
            fp32_fallbacks: 0,
            timed_candidates: 0,
            changed_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: self.cache_dir.clone(),
            cache_environment: self.cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error: self.cache_environment_error.clone(),
            plan_cache: CudaPlanCache::new(ModelFamily::FiGSR.id(), PLAN_SCHEMA, true),
            warnings: self.warnings.clone(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        }))
    }
}

#[cfg(feature = "vulkan")]
pub(super) mod vulkan;
