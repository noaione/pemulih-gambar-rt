//! GateRV2 session: shared resources, `open`, and the `KernelSession` implementation.

#[cfg(feature = "cuda")]
mod forward;
#[cfg(feature = "cuda")]
mod fp32;
#[cfg(feature = "hip")]
pub(super) mod hip;
#[cfg(feature = "hip")]
mod hip_weights;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(super) mod metal;
#[cfg(feature = "cuda")]
mod layers;
#[cfg(feature = "cuda")]
mod memory;
mod network;
#[cfg(feature = "cuda")]
mod options;
#[cfg(feature = "cuda")]
mod plan;
#[cfg(feature = "cuda")]
mod weights;

#[cfg(feature = "cuda")]
use std::collections::{BTreeMap, HashMap};
#[cfg(feature = "cuda")]
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::sync::Arc;

use pemulih_gambar_common::ModelPackage;
use pemulih_gambar_common::binary::BinaryReader;
#[cfg(feature = "cuda")]
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
#[cfg(feature = "cuda")]
use pemulih_gambar_common::{Digest, ModelFamily, ModelInfo, Precision, Shape, TilingConstraints};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::kernels::kernel_images;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUfunction, CUstream};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::{
    CublasLtGemmPlan, CublasLtHandleGuard, CudaEvent, CudaGraphExec, CudaModule, CudaPlanCache,
    CudaStream, CudnnBackendPlan, CudnnDescriptor, CudnnHandleGuard, CudnnLegacyConv, DeviceBuffer,
    PlanCacheStatus, PlanShape, PrimaryContext, SharedBuffers, device_vram_info,
};

#[cfg(feature = "cuda")]
use self::network::{Architecture, Network, parse_architecture};
#[cfg(feature = "cuda")]
use self::weights::UploadedWeights;
use crate::error::{InferError, Result, narrow};
#[cfg(feature = "cuda")]
use crate::kernel::KernelSession;
#[cfg(feature = "cuda")]
use crate::kernels::drain_on_failure;
#[cfg(feature = "cuda")]
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};

#[cfg(feature = "cuda")]
const THREADS: i32 = 256;
const MAX_LEVELS: usize = 4;
#[cfg(feature = "cuda")]
const BAD_TIMING: f32 = 1e30;
#[cfg(feature = "cuda")]
const PLAN_SCHEMA: u32 = 3;

#[cfg(feature = "cuda")]
/// Diagnostic byte counts saturate instead of wrapping.
fn gauge(bytes: usize) -> i64 {
    i64::try_from(bytes).unwrap_or(i64::MAX)
}

#[cfg(any(feature = "cuda", feature = "hip"))]
/// Every field is positive: `checked` rejects zero and `padded` only rounds up,
/// so `as u32`/`as u64`/`as usize` on them only drops a sign that is always clear.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct GaterShape {
    n: i32,
    h: i32,
    w: i32,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, PartialEq, Eq)]
/// Indexes `KERNEL_NAMES`, so variants stay in its order with default discriminants.
enum KernelFn {
    InputF32,
    InputF16,
    OutputF32,
    OutputF16,
    NormCopy,
    NormUnshuffle,
    NormMish,
    NormScaled,
    Mish32,
    NormMish32,
    NormScaled32,
    LocalGate,
    LocalGate32,
    PoolProject,
    InceptionGate,
    InceptionAligned,
    InceptionGate32,
    AttentionPrepare,
    AttentionReduce,
    AttentionGate,
    ShuffleConcat,
    InputF32ToF32,
    OutputF32ToF32,
    NormCopyFp32,
    NormUnshuffleFp32,
    NormMishFp32,
    NormScaledFp32,
    LocalGateFp32,
    InceptionGateFp32,
    AttentionGateFp32,
    ShuffleConcatFp32,
    LocalGate32Fp32,
    InceptionGateAlignedFp32,
}

#[cfg(feature = "cuda")]
const KERNEL_NAMES: [&str; 33] = [
    "input_conv_f32",
    "input_conv_f16",
    "output_conv_f32",
    "output_conv_f16",
    "pixel_norm_0",
    "pixel_norm_1",
    "pixel_norm_2",
    "pixel_norm_3",
    "pixel_mish32",
    "pixel_norm_mish32",
    "pixel_norm_scaled32",
    "local_gate",
    "local_gate32",
    "pool_project",
    "inception_gate",
    "inception_gate_aligned",
    "inception_gate32",
    "attention_prepare",
    "attention_reduce",
    "attention_gate",
    "shuffle_concat",
    "input_conv_fp32",
    "output_conv_fp32",
    "pixel_norm_fp32_0",
    "pixel_norm_fp32_1",
    "pixel_norm_fp32_2",
    "pixel_norm_fp32_3",
    "local_gate_fp32",
    "inception_gate_fp32",
    "attention_gate_fp32",
    "shuffle_concat_fp32",
    "local_gate32_fp32",
    "inception_gate_aligned_fp32",
];

#[cfg(feature = "cuda")]
const _: () = assert!(KernelFn::InceptionGateAlignedFp32 as usize + 1 == KERNEL_NAMES.len());

#[cfg(feature = "cuda")]
struct SharedResources {
    primary: PrimaryContext,
    activations: SharedBuffers,
    _module: CudaModule,
    functions: [CUfunction; KERNEL_NAMES.len()],
    _weights32: DeviceBuffer,
    _weights16: DeviceBuffer,
    cudnn_shared: Option<CudnnHandleGuard>,
    blas_shared: Option<CublasLtHandleGuard>,
}

// SAFETY: only the cuDNN/cuBLASLt handles here are `!Sync`. They are used solely by
// the session that created these resources; clones open their own handles, so no
// two threads ever use a shared handle at once. Everything else here is `Sync`.
#[cfg(feature = "cuda")]
unsafe impl Sync for SharedResources {}

#[cfg(feature = "cuda")]
pub struct Gaterv2Session {
    shared: Arc<SharedResources>,
    weights: CUdeviceptr,
    half_weights: CUdeviceptr,
    cudnn_owned: Option<CudnnHandleGuard>,
    blas_owned: Option<CublasLtHandleGuard>,
    stream: CudaStream,
    completed: CudaEvent,
    timing: [CudaEvent; 2],
    arch: Architecture,
    network: Network,
    offsets32: Vec<u64>,
    offsets16: Vec<u64>,
    weight32_bytes: usize,
    weight16_bytes: usize,
    tune_plans: bool,
    workspace_limit: u64,
    use_graph: bool,
    fp16: bool,
    fp32: bool,
    pending: bool,
    prepared: GaterShape,
    request: GaterShape,
    convolutions: BTreeMap<PlanShape, CudnnLegacyConv>,
    fp32_convs: BTreeMap<PlanShape, CudnnBackendPlan>,
    fp32_variants: HashMap<[CUdeviceptr; 4], CudnnDescriptor>,
    gemms: BTreeMap<PlanShape, CublasLtGemmPlan>,
    arena: Arc<DeviceBuffer>,
    local_part: Arc<DeviceBuffer>,
    multiplier: Arc<DeviceBuffer>,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    scratch: DeviceBuffer,
    norm: CUdeviceptr,
    gated: CUdeviceptr,
    skips: [CUdeviceptr; MAX_LEVELS],
    downsampled: [CUdeviceptr; MAX_LEVELS],
    upsampled: [CUdeviceptr; MAX_LEVELS],
    projected: [CUdeviceptr; MAX_LEVELS + 1],
    latent_x: CUdeviceptr,
    qkv: CUdeviceptr,
    key_sum: CUdeviceptr,
    value_sum: CUdeviceptr,
    matrix: CUdeviceptr,
    key_part: CUdeviceptr,
    value_part: CUdeviceptr,
    matrix_part: CUdeviceptr,
    executable: Option<CudaGraphExec>,
    input_rgb: CUdeviceptr,
    output_rgb: CUdeviceptr,
    activation_bytes: usize,
    workspace_bytes: usize,
    peak_workspace_bytes: usize,
    io_bytes: u64,
    setup_ms: [f64; 4],
    startup_used: [u64; 4],
    timed_plans: i32,
    cache_dir: Option<PathBuf>,
    cache_environment: Digest,
    plan_key: Digest,
    cache_environment_error: String,
    plan_cache: CudaPlanCache,
    warnings: Vec<String>,
}

#[cfg(feature = "cuda")]
impl Gaterv2Session {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 {
            return Err(InferError::InvalidArgument(
                "Unsupported GateRV2 model payload version".into(),
            ));
        }
        if !matches!(
            options.precision,
            Precision::Mixed | Precision::Fp16 | Precision::Fp32
        ) {
            return Err(InferError::InvalidArgument(
                "Unsupported GateRV2 session precision".into(),
            ));
        }
        let fp16 = options.precision == Precision::Fp16;
        let fp32 = options.precision == Precision::Fp32;
        let (tune_plans, workspace_limit) = Self::parse_options(options)?;
        let arch = parse_architecture(package.section(1))?;
        let network = Network::build(arch);
        let package_offsets = parameter_offsets(package, &network)?;
        let data = package.section(3);
        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::GateRV2);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; KERNEL_NAMES.len()];
        for (i, name) in KERNEL_NAMES.iter().enumerate() {
            functions[i] = module.function(name)?;
        }
        let stream = CudaStream::new_non_blocking(primary.context)?;
        let completed = CudaEvent::new(primary.context, true)?;
        let timing = [
            CudaEvent::new(primary.context, false)?,
            CudaEvent::new(primary.context, false)?,
        ];
        let cudnn_shared = CudnnHandleGuard::create()?;
        let blas_shared = CublasLtHandleGuard::create()?;

        let UploadedWeights {
            weights32,
            weights16,
            offsets32,
            offsets16,
            weight32_bytes,
            weight16_bytes,
        } = Self::upload_weights(
            primary.context,
            primary.device,
            &network,
            data,
            &package_offsets,
            fp32,
        )?;
        let w32_ptr = weights32.as_ptr();
        let w16_ptr = weights16.as_ptr();

        let (cache_environment, cache_environment_error) = if let Some(dir) = &options.cache_dir
            && !dir.as_os_str().is_empty()
        {
            match Self::compute_cache_env(
                &package.digest,
                image,
                primary.device,
                fp16,
                fp32,
                tune_plans,
                workspace_limit,
            ) {
                Ok(d) => (d, String::new()),
                Err(e) => ([0u8; 32], e.to_string()),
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
            _weights32: weights32,
            _weights16: weights16,
            cudnn_shared: Some(cudnn_shared),
            blas_shared: Some(blas_shared),
        });

        Ok(Self {
            shared,
            weights: w32_ptr,
            half_weights: w16_ptr,
            cudnn_owned: None,
            blas_owned: None,
            stream,
            completed,
            timing,
            arch,
            network,
            offsets32,
            offsets16,
            weight32_bytes,
            weight16_bytes,
            tune_plans,
            workspace_limit,
            use_graph: options.enable_cuda_graph,
            fp16,
            fp32,
            pending: false,
            prepared: GaterShape::default(),
            request: GaterShape::default(),
            convolutions: BTreeMap::new(),
            fp32_convs: BTreeMap::new(),
            fp32_variants: HashMap::new(),
            gemms: BTreeMap::new(),
            arena: DeviceBuffer::empty(ctx).into(),
            local_part: DeviceBuffer::empty(ctx).into(),
            multiplier: DeviceBuffer::empty(ctx).into(),
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            norm: 0,
            gated: 0,
            skips: [0; MAX_LEVELS],
            downsampled: [0; MAX_LEVELS],
            upsampled: [0; MAX_LEVELS],
            projected: [0; MAX_LEVELS + 1],
            latent_x: 0,
            qkv: 0,
            key_sum: 0,
            value_sum: 0,
            matrix: 0,
            key_part: 0,
            value_part: 0,
            matrix_part: 0,
            executable: None,
            input_rgb: 0,
            output_rgb: 0,
            activation_bytes: 0,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            io_bytes: 0,
            setup_ms: [0.0; 4],
            startup_used: [0; 4],
            timed_plans: 0,
            cache_dir: options
                .cache_dir
                .clone()
                .filter(|p| !p.as_os_str().is_empty()),
            cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error,
            plan_cache: CudaPlanCache::new(ModelFamily::GateRV2.id(), PLAN_SCHEMA, fp32),
            warnings: Vec::new(),
        })
    }

    fn cudnn_raw(&self) -> pemulih_gambar_cuda::sys::cudnn::CudnnHandle {
        self.cudnn_owned
            .as_ref()
            .or(self.shared.cudnn_shared.as_ref())
            .expect("cuDNN handle initialized")
            .raw()
    }

    fn blas_raw(&self) -> pemulih_gambar_cuda::sys::cublaslt::CublasLtHandle {
        self.blas_owned
            .as_ref()
            .or(self.shared.blas_shared.as_ref())
            .expect("cuBLASLt handle initialized")
            .raw()
    }

    fn wait(&mut self) -> Result<()> {
        if self.pending {
            self.completed.synchronize()?;
            self.pending = false;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl Drop for Gaterv2Session {
    fn drop(&mut self) {
        if self.shared.primary.scope().is_ok() {
            if self.pending {
                let _ = self.completed.synchronize();
            }
            let _ = self.stream.synchronize();
            self.release_shape();
        }
    }
}

#[cfg(feature = "cuda")]
impl Gaterv2Session {
    /// Uploads `input`, runs the prepared shape on the session stream, and
    /// downloads into `output`, returning once the copy back has finished.
    fn round_trip(&mut self, input: &[u8], output: &mut [u8], concrete: GaterShape) -> Result<()> {
        let stream = self.stream.raw();
        self.stage_in.upload_async(input, stream)?;
        self.enqueue_shape(
            concrete,
            self.stage_in.as_ptr(),
            self.stage_out.as_ptr(),
            stream,
        )?;
        self.stage_out.download_async(output, stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Orders `stream` after this session's previous batch, then enqueues the next one.
    fn enqueue_after_pending(
        &mut self,
        input: u64,
        output: u64,
        stream: CUstream,
        concrete: GaterShape,
    ) -> Result<()> {
        if self.pending {
            self.completed.wait_in(stream)?;
        }
        self.enqueue_shape(concrete, input, output, stream)?;
        self.pending = true;
        self.completed.record(stream)?;
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl KernelSession for Gaterv2Session {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "gaterv2",
            scale: 1,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: self.arch.alignment,
            minimum: self.arch.alignment / 2 + 1,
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

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        let concrete = self.checked(shape)?;
        let p = self.padded(concrete);
        self.total_elements(p)?;
        let mut io = self.tensors();
        io.input.shape = shape;
        io.output.shape = shape;
        let bytes = self.io_bytes_for(concrete);
        io.input.bytes = bytes;
        io.output.bytes = bytes;
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let concrete = self.checked(shape)?;
        let p = self.padded(concrete);
        self.total_elements(p)?;
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        Ok(MemoryInfo {
            buffer_bytes: [
                (self.weight32_bytes + self.weight16_bytes) as u64,
                self.arena_bytes_for(p).max(256)
                    + self.local_part_bytes_for(p).max(256)
                    + self.multiplier_bytes_for(p).max(256),
                if self.prepared == p {
                    self.workspace_bytes as u64
                } else {
                    self.workspace_limit
                },
                self.io_bytes_for(concrete) * 2,
            ],
            device_free: vram.free_bytes as u64,
            device_total: vram.total_bytes as u64,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        let concrete = self.checked(shape)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare_exact(concrete)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let concrete = self.checked(shape)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare_exact(concrete)?;
        self.wait()?;
        self.ensure_staging()?;
        let bytes: usize = narrow(self.io_bytes_for(concrete), "GateRV2 tensor bytes")?;
        self.round_trip(&input[..bytes], &mut output[..bytes], concrete)
            .inspect_err(|_| {
                let _ = self.stream.synchronize();
            })
    }

    fn enqueue_device(
        &mut self,
        shape: Shape,
        input: u64,
        output: u64,
        stream: CUstream,
    ) -> Result<()> {
        let concrete = self.checked(shape)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare_exact(concrete)?;
        let res = self.enqueue_after_pending(input, output, stream, concrete);
        drain_on_failure(res, stream, &mut self.pending, &mut self.warnings)
    }

    fn device_io(&self, shape: Shape) -> Result<Option<(u64, u64)>> {
        let concrete = self.checked(shape)?;
        Ok((self.executable.is_some() && concrete == self.request)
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
            buffer_bytes: [(self.weight32_bytes + self.weight16_bytes) as u64, 0, 0, 0],
            startup_device_used_bytes: [0; 4],
            model_load_ms: 0.0,
            shape_setup_ms: [0.0; 4],
        };
        if self.prepared.n > 0 {
            info.prepared_input = Some(Shape::nchw(
                self.prepared.n as u32,
                3,
                self.prepared.h as u32,
                self.prepared.w as u32,
            ));
            info.buffer_bytes[1] = self.activation_bytes as u64;
            info.buffer_bytes[2] = self.workspace_bytes as u64;
            info.buffer_bytes[3] = if self.stage_in.as_ptr() != 0 {
                2 * self.io_bytes
            } else {
                0
            };
            info.startup_device_used_bytes = self.startup_used;
            info.shape_setup_ms = self.setup_ms;
        }
        info
    }

    fn cache_message(&self) -> &str {
        &self.plan_cache.diagnostic
    }

    fn kernel_message(&self) -> String {
        let base = if self.fp32 {
            "GateRV2 FP32 (strict IEEE, no TF32)"
        } else if self.fp16 {
            "GateRV2 FP16 with FP32 attention"
        } else {
            "GateRV2 mixed precision with FP32 attention"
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
            ("plan_workspace_bytes", gauge(self.workspace_bytes)),
            ("fp32_weight_bytes", gauge(self.weight32_bytes)),
            ("fp16_weight_bytes", gauge(self.weight16_bytes)),
            (
                "peak_plan_workspace_bytes",
                gauge(self.peak_workspace_bytes),
            ),
        ]
    }

    fn clone_shared(&self) -> Option<Box<dyn KernelSession>> {
        let _scope = self.shared.primary.scope().ok()?;
        let ctx = self.shared.primary.context;
        let cudnn_owned = CudnnHandleGuard::create().ok()?;
        let blas_owned = CublasLtHandleGuard::create().ok()?;
        let stream = CudaStream::new_non_blocking(ctx).ok()?;
        let completed = CudaEvent::new(ctx, true).ok()?;
        let timing = [
            CudaEvent::new(ctx, false).ok()?,
            CudaEvent::new(ctx, false).ok()?,
        ];
        Some(Box::new(Self {
            shared: Arc::clone(&self.shared),
            weights: self.weights,
            half_weights: self.half_weights,
            cudnn_owned: Some(cudnn_owned),
            blas_owned: Some(blas_owned),
            stream,
            completed,
            timing,
            arch: self.arch,
            network: self.network.clone(),
            offsets32: self.offsets32.clone(),
            offsets16: self.offsets16.clone(),
            weight32_bytes: self.weight32_bytes,
            weight16_bytes: self.weight16_bytes,
            tune_plans: self.tune_plans,
            workspace_limit: self.workspace_limit,
            use_graph: self.use_graph,
            fp16: self.fp16,
            fp32: self.fp32,
            pending: false,
            prepared: GaterShape::default(),
            request: GaterShape::default(),
            convolutions: BTreeMap::new(),
            fp32_convs: BTreeMap::new(),
            fp32_variants: HashMap::new(),
            gemms: BTreeMap::new(),
            arena: DeviceBuffer::empty(ctx).into(),
            local_part: DeviceBuffer::empty(ctx).into(),
            multiplier: DeviceBuffer::empty(ctx).into(),
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            norm: 0,
            gated: 0,
            skips: [0; MAX_LEVELS],
            downsampled: [0; MAX_LEVELS],
            upsampled: [0; MAX_LEVELS],
            projected: [0; MAX_LEVELS + 1],
            latent_x: 0,
            qkv: 0,
            key_sum: 0,
            value_sum: 0,
            matrix: 0,
            key_part: 0,
            value_part: 0,
            matrix_part: 0,
            executable: None,
            input_rgb: 0,
            output_rgb: 0,
            activation_bytes: 0,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            io_bytes: 0,
            setup_ms: [0.0; 4],
            startup_used: [0; 4],
            timed_plans: 0,
            cache_dir: self.cache_dir.clone(),
            cache_environment: self.cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error: self.cache_environment_error.clone(),
            plan_cache: CudaPlanCache::new(ModelFamily::GateRV2.id(), PLAN_SCHEMA, self.fp32),
            warnings: self.warnings.clone(),
        }))
    }
}

fn parameter_offsets(package: &ModelPackage, network: &network::Network) -> Result<Vec<usize>> {
    let table = package.section(2);
    let data = package.section(3);
    let checkpoint = package.section(4);
    if !checkpoint.is_empty() && checkpoint.len() != 32 {
        return Err(InferError::InvalidArgument(
            "Invalid GateRV2 model metadata size".into(),
        ));
    }
    if table.len() != network.counts.len() * 16 || data.is_empty() || data.len() > (512usize << 20)
    {
        return Err(InferError::InvalidArgument(
            "Invalid GateRV2 parameter table or weights".into(),
        ));
    }
    let mut reader = BinaryReader::new(table);
    let mut package_offsets: Vec<usize> = Vec::with_capacity(network.counts.len());
    let mut end = 0u64;
    for (idx, &count) in network.counts.iter().enumerate() {
        let offset = reader.read_u64()?;
        let stored = reader.read_u64()?;
        if stored != count
            || offset % 256 != 0
            || offset < end
            || offset > data.len() as u64
            || count > ((data.len() as u64) - offset) / 4
        {
            return Err(InferError::InvalidArgument(format!(
                "Invalid GateRV2 parameter {idx}"
            )));
        }
        // `offset <= data.len()` was checked above, so this cannot fail.
        package_offsets.push(narrow(offset, "GateRV2 parameter offset")?);
        end = offset + count * 4;
    }
    if end != data.len() as u64 {
        return Err(InferError::InvalidArgument(
            "Unexpected trailing GateRV2 weight data".into(),
        ));
    }

    Ok(package_offsets)
}

#[cfg(feature = "vulkan")]
pub(super) mod vulkan;
