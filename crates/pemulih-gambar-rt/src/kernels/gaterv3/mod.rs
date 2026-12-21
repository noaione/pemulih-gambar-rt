//! GateRV3 CUDA kernel session: shared device resources, the public session and its `KernelSession` implementation.

#[cfg(feature = "cuda")]
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
#[cfg(feature = "cuda")]
use pemulih_gambar_common::{
    Digest, ModelFamily, ModelInfo, ModelPackage, Precision, Shape, TilingConstraints,
};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::kernels::kernel_images;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::sys::cuda::CUstream;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::{
    CublasLtHandleGuard, CudaEvent, CudaModule, CudnnHandleGuard, DeviceBuffer, PlanCacheStatus,
    PrimaryContext, device_vram_info,
};
#[cfg(feature = "cuda")]
use sha2::{Digest as Sha2Digest, Sha256};

#[cfg(feature = "cuda")]
use self::network::{GateShape, ModelFile, OpKind};
#[cfg(feature = "cuda")]
use self::options::{DEFAULT_WORKSPACE_BYTES, GateFeatures};
#[cfg(feature = "cuda")]
use self::runner::ActiveRunner;
#[cfg(feature = "cuda")]
use crate::error::{InferError, Result, narrow};
#[cfg(feature = "cuda")]
use crate::kernel::KernelSession;
#[cfg(feature = "cuda")]
use crate::kernels::drain_on_failure;
#[cfg(feature = "cuda")]
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};

#[cfg(feature = "cuda")]
mod forward;
#[cfg(feature = "cuda")]
mod fp32;
#[cfg(feature = "hip")]
pub(super) mod hip;
mod network;
#[cfg(feature = "cuda")]
mod options;
#[cfg(feature = "cuda")]
mod plan;
#[cfg(feature = "cuda")]
mod runner;
#[cfg(feature = "vulkan")]
pub(super) mod vulkan;

#[cfg(feature = "cuda")]
const TILE: i32 = 128;
#[cfg(feature = "cuda")]
const THREADS: i32 = 256;
#[cfg(feature = "cuda")]
const GATE_POOL_CHUNK: i32 = 64;
#[cfg(feature = "cuda")]
const BAD_TIMING: f32 = 1e30;
#[cfg(feature = "cuda")]
const PLAN_SCHEMA: u32 = 1;

#[cfg(feature = "cuda")]
fn saturating_i64(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

#[cfg(feature = "cuda")]
const STAT_REPLAY_TUNED_SHAPES: usize = 0;
#[cfg(feature = "cuda")]
const STAT_FUSED_GATE_POOL_SITES: usize = 1;
#[cfg(feature = "cuda")]
const STAT_FP16_QKV_PROJECTIONS: usize = 2;
#[cfg(feature = "cuda")]
const STAT_SPLIT_GATE_REGISTERS: usize = 3;
#[cfg(feature = "cuda")]
const STAT_FUSED_GATE_REGISTERS: usize = 4;
#[cfg(feature = "cuda")]
const STAT_COUNT: usize = 5;

#[cfg(feature = "cuda")]
const GATE_STATS: [&str; 9] = [
    "replay_tuned_shapes",
    "fused_gate_pool_sites",
    "fp16_qkv_projections",
    "split_gate_registers",
    "fused_gate_registers",
    "fused_silu_count",
    "timed_plans",
    "plan_workspace_bytes",
    "peak_plan_workspace_bytes",
];

#[cfg(feature = "cuda")]
struct SharedResources {
    primary: PrimaryContext,
    module: CudaModule,
    weights: DeviceBuffer,
    cudnn_shared: CudnnHandleGuard,
    blas_shared: CublasLtHandleGuard,
    model: ModelFile,
    cache: Option<PathBuf>,
    features: GateFeatures,
    workspace_limit: usize,
    build: Digest,
}

// SAFETY: only the cuDNN/cuBLASLt handles here are `!Sync`. They are used solely by
// the session that created these resources; clones open their own handles, so no
// two threads ever use a shared handle at once. Everything else here is `Sync`.
#[cfg(feature = "cuda")]
unsafe impl Sync for SharedResources {}

#[cfg(feature = "cuda")]
pub struct Gaterv3Session {
    shared: Arc<SharedResources>,
    clone_cudnn: Option<CudnnHandleGuard>,
    clone_blas: Option<CublasLtHandleGuard>,
    completed: CudaEvent,
    pending: bool,
    active: Option<ActiveRunner>,
    warnings: Vec<String>,
}

#[cfg(feature = "cuda")]
impl Gaterv3Session {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        let mut features = GateFeatures {
            graph: options.enable_cuda_graph,
            fp16: options.precision == Precision::Fp16,
            fp32: options.precision == Precision::Fp32,
            ..GateFeatures::default()
        };
        let mut workspace_limit = DEFAULT_WORKSPACE_BYTES;
        let mut seen: Vec<&str> = Vec::new();
        let mut seen_workspace = false;

        for (name, &value) in &options.kernel_options {
            if name == "workspace_mib" {
                if seen_workspace || !(0..=2048).contains(&value) {
                    return Err(InferError::InvalidArgument(
                        "Duplicate or invalid GateRV3 option: workspace_mib".into(),
                    ));
                }
                seen_workspace = true;
                // The range check above guarantees 0..=2048, so this cannot fail.
                workspace_limit = narrow::<i64, usize>(value, "GateRV3 workspace_mib")? << 20;
                continue;
            }
            let Some(switch) = features.option_mut(name) else {
                return Err(InferError::InvalidArgument(format!(
                    "Unknown GateRV3 option: {name}"
                )));
            };
            if seen.contains(&name.as_str()) || (value != 0 && value != 1) {
                return Err(InferError::InvalidArgument(format!(
                    "Duplicate or invalid GateRV3 option: {name}"
                )));
            }
            seen.push(name);
            *switch = value != 0;
        }

        let model = ModelFile::parse(package)?;
        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::GateRV3);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let cache = options
            .cache_dir
            .clone()
            .filter(|p| !p.as_os_str().is_empty());
        let build = if cache.is_some() {
            let mut hasher = Sha256::new();
            hasher.update(package.schema.to_le_bytes());
            hasher.update(image.data);
            hasher.finalize().into()
        } else {
            [0u8; 32]
        };
        let cudnn_shared = CudnnHandleGuard::create()?;
        let blas_shared = CublasLtHandleGuard::create()?;
        let weights = DeviceBuffer::alloc(
            primary.context,
            primary.device,
            model.weight_bytes * if features.fp32 { 2 } else { 1 },
            "model weights",
        )?;
        if features.fp32 {
            weights.upload(&model.weights_fp32(package))?;
        } else {
            weights.upload(&model.weights_fp16(package))?;
        }
        let completed = CudaEvent::new(primary.context, true)?;

        let shared = Arc::new(SharedResources {
            primary,
            module,
            weights,
            cudnn_shared,
            blas_shared,
            model,
            cache,
            features,
            workspace_limit,
            build,
        });

        Ok(Self {
            shared,
            clone_cudnn: None,
            clone_blas: None,
            completed,
            pending: false,
            active: None,
            warnings: Vec::new(),
        })
    }

    fn fp16(&self) -> bool {
        self.shared.features.fp16
    }

    /// Arena layout: FP32 sessions store 4-byte values and skip the FP16-path aliasing.
    fn resolve(&self, padded: GateShape) -> Result<network::ResolvedModel> {
        if self.shared.features.fp32 {
            self.shared.model.resolve_with(padded, 4, false, false)
        } else {
            self.shared.model.resolve(padded)
        }
    }

    fn device_weight_bytes(&self) -> u64 {
        self.shared.model.weight_bytes as u64 * if self.shared.features.fp32 { 2 } else { 1 }
    }

    fn matches(&self, padded: GateShape) -> bool {
        self.active
            .as_ref()
            .is_some_and(|a| a.batch == padded.n && a.height == padded.h && a.width == padded.w)
    }

    fn wait(&mut self) -> Result<()> {
        if self.pending {
            self.completed.synchronize()?;
            self.pending = false;
        }
        Ok(())
    }

    fn checked_shape(shape: Shape) -> Result<GateShape> {
        if shape.rank != 4 || shape.dimensions[1] != 3 {
            return Err(InferError::InvalidArgument(
                "GateRV3 input requires RGB NCHW".into(),
            ));
        }
        GateShape::checked_dims(
            shape.dimensions[0],
            shape.dimensions[2],
            shape.dimensions[3],
        )
    }

    fn bytes_for(&self, shape: GateShape) -> Result<u64> {
        let padded = self.shared.model.padded(shape);
        if !self.matches(padded) {
            self.shared.model.check_shape(padded)?;
        }
        Ok(shape.rgb_bytes(self.fp16()))
    }

    fn prepare(&mut self, shape: GateShape) -> Result<()> {
        let padded = self.shared.model.padded(shape);
        if self.matches(padded) {
            return Ok(());
        }
        self.wait()?;
        let resolved = self.resolve(padded)?;
        self.active = None;
        let cudnn = self
            .clone_cudnn
            .as_ref()
            .unwrap_or(&self.shared.cudnn_shared)
            .raw();
        let blas = self
            .clone_blas
            .as_ref()
            .unwrap_or(&self.shared.blas_shared)
            .raw();
        let runner = ActiveRunner::initialize_shape(&self.shared, padded, cudnn, blas, resolved)?;
        self.active = Some(runner);
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl Drop for Gaterv3Session {
    fn drop(&mut self) {
        if self.shared.primary.scope().is_ok() {
            if self.pending {
                let _ = self.completed.synchronize();
            }
            self.active = None;
        }
    }
}

#[cfg(feature = "cuda")]
impl Gaterv3Session {
    /// Orders `stream` after this session's previous batch, then enqueues the next one.
    fn enqueue_after_pending(
        &mut self,
        shape: GateShape,
        input: u64,
        output: u64,
        stream: CUstream,
    ) -> Result<()> {
        if self.pending {
            self.completed.wait_in(stream)?;
        }
        let dev = self.shared.primary.device;
        self.active
            .as_mut()
            .expect("prepare() activates a runner")
            .run_device(dev, shape, input, output, stream)?;
        self.pending = true;
        self.completed.record(stream)?;
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl KernelSession for Gaterv3Session {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "gaterv3",
            scale: 1,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        let fixed_spatial = self
            .shared
            .model
            .ops
            .iter()
            .any(|op| op.kind == OpKind::Attention && op.weight[0] >= 0);
        TilingConstraints {
            alignment: self.shared.model.padded(GateShape { n: 1, h: 1, w: 1 }).h,
            minimum: 1,
            internal_border: 0,
            fixed_spatial_through: if fixed_spatial { TILE } else { 0 },
        }
    }

    fn tensors(&self) -> IoDesc {
        let dtype = if self.fp16() {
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
        let bytes = self.bytes_for(Self::checked_shape(shape)?)?;
        let mut io = self.tensors();
        io.input.shape = shape;
        io.output.shape = shape;
        io.input.bytes = bytes;
        io.output.bytes = bytes;
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let concrete = Self::checked_shape(shape)?;
        let padded = self.shared.model.padded(concrete);
        if !self.matches(padded) {
            self.shared.model.check_shape(padded)?;
        }
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let buffer_bytes =
            if let Some(active) = self.active.as_ref().filter(|_| self.matches(padded)) {
                active.buffer_sizes()
            } else {
                [
                    self.device_weight_bytes(),
                    self.resolve(padded)?.arena_bytes as u64,
                    self.shared.workspace_limit as u64,
                    if self.shared.features.graph {
                        padded.rgb_bytes(self.fp16()) * 2
                    } else {
                        0
                    },
                ]
            };
        Ok(MemoryInfo {
            buffer_bytes,
            device_free: vram.free_bytes as u64,
            device_total: vram.total_bytes as u64,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        let concrete = Self::checked_shape(shape)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let concrete = Self::checked_shape(shape)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)?;
        self.wait()?;
        let dev = self.shared.primary.device;
        self.active
            .as_mut()
            .expect("prepare() activates a runner")
            .run_host(dev, concrete, input, output)
    }

    fn enqueue_device(
        &mut self,
        shape: Shape,
        input: u64,
        output: u64,
        stream: CUstream,
    ) -> Result<()> {
        let concrete = Self::checked_shape(shape)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)?;
        let res = self.enqueue_after_pending(concrete, input, output, stream);
        drain_on_failure(res, stream, &mut self.pending, &mut self.warnings)
    }

    fn device_io(&mut self, shape: Shape) -> Result<Option<(u64, u64)>> {
        let concrete = Self::checked_shape(shape)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)?;
        let dev = self.shared.primary.device;
        self.active
            .as_mut()
            .expect("prepare() activates a runner")
            .device_io(dev, concrete)
    }

    fn session_info(&self) -> SessionInfo {
        let mut info = SessionInfo {
            cache_status: CacheStatus::Disabled,
            prepared_input: None,
            buffer_bytes: [self.device_weight_bytes(), 0, 0, 0],
            startup_device_used_bytes: [0; 4],
            model_load_ms: 0.0,
            shape_setup_ms: [0.0; 4],
        };
        if let Some(active) = &self.active {
            info.cache_status = match active.plan_cache.status {
                PlanCacheStatus::Disabled => CacheStatus::Disabled,
                PlanCacheStatus::Miss => CacheStatus::Miss,
                PlanCacheStatus::Hit => CacheStatus::Hit,
                PlanCacheStatus::Rebuilt => CacheStatus::Rebuilt,
                PlanCacheStatus::Unavailable => CacheStatus::Unavailable,
            };
            info.prepared_input = Some(Shape::nchw(
                active.batch as u32,
                3,
                active.height as u32,
                active.width as u32,
            ));
            info.buffer_bytes = active.buffer_sizes();
            info.startup_device_used_bytes = active.startup_used;
            info.shape_setup_ms = active.setup_ms;
        }
        info
    }

    fn cache_message(&self) -> &str {
        self.active
            .as_ref()
            .map_or("", |a| a.plan_cache.diagnostic.as_str())
    }

    fn kernel_message(&self) -> String {
        let base = self
            .active
            .as_ref()
            .map_or("", |a| a.fusion_diagnostic.as_str());
        if self.warnings.is_empty() {
            base.to_string()
        } else if base.is_empty() {
            self.warnings.join("; ")
        } else {
            format!("{base}; {}", self.warnings.join("; "))
        }
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        GATE_STATS
            .iter()
            .enumerate()
            .map(|(idx, &name)| {
                let value = match &self.active {
                    None => 0,
                    Some(a) if idx < STAT_COUNT => i64::from(a.optimization_stats[idx]),
                    Some(a) if idx == STAT_COUNT => i64::from(a.fused_silu_count),
                    Some(a) if idx == STAT_COUNT + 1 => i64::from(a.timed_plans),
                    Some(a) if idx == STAT_COUNT + 2 => saturating_i64(a.workspace_bytes),
                    Some(a) => saturating_i64(a.peak_workspace_bytes),
                };
                (name, value)
            })
            .collect()
    }

    fn clone_shared(&self) -> Option<Box<dyn KernelSession>> {
        let _scope = self.shared.primary.scope().ok()?;
        let clone_cudnn = CudnnHandleGuard::create().ok()?;
        let clone_blas = CublasLtHandleGuard::create().ok()?;
        let completed = CudaEvent::new(self.shared.primary.context, true).ok()?;
        Some(Box::new(Self {
            shared: Arc::clone(&self.shared),
            clone_cudnn: Some(clone_cudnn),
            clone_blas: Some(clone_blas),
            completed,
            pending: false,
            active: None,
            warnings: self.warnings.clone(),
        }))
    }
}
