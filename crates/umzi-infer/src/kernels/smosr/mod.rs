//! SMoSR kernel session: shared resources, session lifecycle and the `KernelSession` implementation.

mod forward;
mod memory;
mod network;
mod plan;
mod weights;

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use umzi_common::binary::BinaryReader;
use umzi_common::model::{Dtype, IoDesc, TensorDesc};
use umzi_common::{
    Digest, ModelFamily, ModelInfo, ModelPackage, Precision, Shape, TilingConstraints,
};
use umzi_cuda::kernels::kernel_images;
use umzi_cuda::sys::cuda::{CUdeviceptr, CUfunction, CUstream};
use umzi_cuda::{
    CudaEvent, CudaGraphExec, CudaModule, CudaStream, CudnnBackendPlan, CudnnDescriptor,
    CudnnHandleGuard, DeviceBuffer, PrimaryContext, device_vram_info, float_to_half,
    hash_plan_environment, launch_kernel,
};

use self::forward::{KERNEL_NAMES, KernelFn};
use self::memory::{ARENA_CHANNELS, SmosrShape, checked_shape};
use self::network::Network;
use crate::error::{InferError, Result, narrow};
use crate::kernel::KernelSession;
use crate::kernels::drain_on_failure;
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};

const SCALE: i32 = 2;
const CONTEXT_PIXELS: i32 = 2;
const FEATURES: i32 = 48;
const HALF_VALUES: usize = 1 << 16;
const TABLE_BYTES: usize = 2 * HALF_VALUES * std::mem::size_of::<u16>();
const FUSED_PLAN_SCHEMA: u32 = 1;
const FUSED_PLAN_FILE_LIMIT: usize = 256 * 1024;
const CONFIGURATION: [u32; 8] = [
    3,
    3,
    SCALE as u32,
    CONTEXT_PIXELS as u32,
    FEATURES as u32,
    2,
    3,
    1,
];

struct SharedResources {
    primary: PrimaryContext,
    _module: CudaModule,
    _cudnn: CudnnHandleGuard,
    weights: DeviceBuffer,
    functions: [CUfunction; 13],
}

// SAFETY: only the cuDNN/cuBLASLt handles here are `!Sync`. They are used solely by
// the session that created these resources; clones open their own handles, so no
// two threads ever use a shared handle at once. Everything else here is `Sync`.
unsafe impl Sync for SharedResources {}

pub struct SmosrSession {
    shared: Arc<SharedResources>,
    cudnn: Option<CudnnHandleGuard>,
    stream: CudaStream,
    complete: CudaEvent,
    timing: Option<[CudaEvent; 2]>,
    net: Network,
    fp16: bool,
    fp32: bool,
    graph: bool,
    pending: bool,
    executable: Option<CudaGraphExec>,
    arena: DeviceBuffer,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    workspace: DeviceBuffer,
    buffers: [CUdeviceptr; 8],
    shape: SmosrShape,
    activation_bytes: usize,
    workspace_bytes: usize,
    tune_convolutions: bool,
    fp16_accumulation: bool,
    fuse_silu: bool,
    cache_dir: Option<PathBuf>,
    cache_environment: Digest,
    cache_status: CacheStatus,
    cache_diagnostic: String,
    warnings: Vec<String>,
    timed_candidates: i64,
    setup_ms: [f64; 4],
    device_used: [u64; 4],
    plans: BTreeMap<[i32; 4], CudnnBackendPlan>,
    variants: HashMap<[CUdeviceptr; 3], CudnnDescriptor>,
}

impl SmosrSession {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 && package.schema != 2 {
            return Err(InferError::InvalidArgument(
                "Unsupported SMoSR model payload version".into(),
            ));
        }
        let fp16 = options.precision == Precision::Fp16;
        let fp32 = options.precision == Precision::Fp32;
        if fp32 && package.schema == 1 {
            return Err(InferError::InvalidArgument(
                "SMoSR FP32 requires a schema 2 package. Export the checkpoint again.".into(),
            ));
        }
        let source = Network::new(if package.schema == 1 { 2 } else { 4 });
        let net = Network::new(if fp32 { 4 } else { 2 });

        let mut arch = BinaryReader::new(package.section(1));
        for expected in CONFIGURATION {
            if arch.read_u32()? != expected {
                return Err(InferError::InvalidArgument(
                    "Unsupported SMoSR architecture".into(),
                ));
            }
        }
        let data = package.section(3);
        if !arch.is_empty()
            || !package.section(2).is_empty()
            || package.section(4).len() != 32
            || data.len() != source.bytes
        {
            return Err(InferError::InvalidArgument(
                "Invalid SMoSR metadata or weights".into(),
            ));
        }

        let mut tune_convolutions = false;
        let mut fp16_accumulation = false;
        let mut fuse_silu = false;
        let mut tune_set = false;
        let mut acc_set = false;
        let mut fuse_set = false;
        for (name, &value) in &options.kernel_options {
            if value != 0 && value != 1 {
                return Err(InferError::InvalidArgument(
                    "SMoSR kernel options require a value of 0 or 1".into(),
                ));
            }
            match name.as_str() {
                "tune_convolutions" if !tune_set => {
                    tune_convolutions = value != 0;
                    tune_set = true;
                }
                "fp16_accumulation" if !acc_set => {
                    fp16_accumulation = value != 0;
                    acc_set = true;
                }
                "fuse_silu" if !fuse_set => {
                    fuse_silu = value != 0;
                    fuse_set = true;
                }
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Invalid or duplicate SMoSR kernel option: {name}"
                    )));
                }
            }
        }

        let mut warnings = Vec::new();
        if fp32 && tune_convolutions {
            warnings
                .push("Disabled SMoSR tune_convolutions: requires mixed or FP16 precision".into());
            tune_convolutions = false;
        }
        if (fp16 || fp32) && fp16_accumulation {
            warnings.push("Disabled SMoSR fp16_accumulation: requires mixed precision".into());
            fp16_accumulation = false;
        }
        if fuse_silu && fp32 {
            warnings.push("Disabled SMoSR fuse_silu: requires mixed or FP16 precision".into());
            fuse_silu = false;
        }

        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::SMoSR);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; 13];
        for (idx, name) in KERNEL_NAMES.iter().enumerate() {
            functions[idx] = module.function(name)?;
        }

        let mut cache_dir = None;
        let mut cache_environment = [0u8; 32];
        let mut cache_status = CacheStatus::Disabled;
        let mut cache_diagnostic = String::new();
        if (fuse_silu || tune_convolutions)
            && let Some(dir) = &options.cache_dir
        {
            match std::path::absolute(dir).and_then(|abs| {
                std::fs::create_dir_all(&abs)?;
                Ok(abs)
            }) {
                Ok(abs) => match hash_plan_environment(
                    ModelFamily::SMoSR.id(),
                    FUSED_PLAN_SCHEMA,
                    &package.digest,
                    image,
                    primary.device,
                ) {
                    Ok(env_hash) => {
                        cache_dir = Some(abs);
                        cache_environment = env_hash;
                        cache_status = CacheStatus::Miss;
                    }
                    Err(e) => {
                        cache_status = CacheStatus::Unavailable;
                        cache_diagnostic = e.to_string();
                    }
                },
                Err(e) => {
                    cache_status = CacheStatus::Unavailable;
                    cache_diagnostic = e.to_string();
                }
            }
        }

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let timing = if tune_convolutions || fuse_silu {
            Some([
                CudaEvent::new(primary.context, false)?,
                CudaEvent::new(primary.context, false)?,
            ])
        } else {
            None
        };
        let cudnn_guard = CudnnHandleGuard::create()?;

        let persistent_bytes = net.bytes
            + if fp16 { TABLE_BYTES } else { 0 }
            + if fuse_silu && fp16 {
                net.blocks.len() * 2 * (FEATURES as usize) * 2
            } else {
                0
            };
        let weights =
            DeviceBuffer::alloc_unchecked(primary.context, persistent_bytes, "SMoSR weights")?;
        if package.schema == 2 {
            let packed = net.device_weights(&source, data, fp32)?;
            weights.upload(&packed)?;
        } else {
            weights.upload(data)?;
        }

        if fuse_silu && fp16 {
            let mut biases = Vec::with_capacity(source.blocks.len() * 2 * (FEATURES as usize) * 2);
            for block in &source.blocks {
                for conv in &block[..2] {
                    for i in 0..(FEATURES as usize) {
                        let off = conv.bias + i * 4;
                        let val = f32::from_le_bytes(std::array::from_fn(|i| data[off + i]));
                        biases.extend_from_slice(&float_to_half(val).to_le_bytes());
                    }
                }
            }
            let offset = net.bytes + TABLE_BYTES;
            weights.upload_at(offset, &biases)?;
        }

        if fp16 {
            let mut table_ptr = weights.as_ptr() + net.bytes as u64;
            let threads = 256u32;
            let blocks = narrow::<usize, u32>(HALF_VALUES, "SMoSR table size")?.div_ceil(threads);
            let mut params = [(&mut table_ptr as *mut CUdeviceptr).cast()];
            launch_kernel(
                functions[KernelFn::InitActivations as usize],
                stream.raw(),
                (blocks, 1, 1),
                (threads, 1, 1),
                0,
                &mut params,
            )?;
            stream.synchronize()?;
        }

        let context = primary.context;
        let shared = Arc::new(SharedResources {
            primary,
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
            timing,
            net,
            fp16,
            fp32,
            graph: options.enable_cuda_graph,
            pending: false,
            executable: None,
            arena: DeviceBuffer::empty(context),
            stage_in: DeviceBuffer::empty(context),
            stage_out: DeviceBuffer::empty(context),
            workspace: DeviceBuffer::empty(context),
            buffers: [0; 8],
            shape: SmosrShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            tune_convolutions,
            fp16_accumulation,
            fuse_silu,
            cache_dir,
            cache_environment,
            cache_status,
            cache_diagnostic,
            warnings,
            timed_candidates: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        })
    }

    fn cudnn_raw(&self) -> umzi_cuda::sys::cudnn::CudnnHandle {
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

    fn fusing(&self) -> bool {
        self.fuse_silu && (self.plans.is_empty() || self.plans.keys().any(|k| k[3] != 0))
    }
}

impl Drop for SmosrSession {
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

impl SmosrSession {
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

impl KernelSession for SmosrSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "smosr",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 1,
            minimum: 3,
            internal_border: 4,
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
        io.output.shape = SmosrShape {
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
        let lane_bytes = (padded.pixels() as u64) * if self.fp32 { 4 } else { 2 };
        let workspace = if self.shape == input {
            self.workspace_bytes as u64
        } else {
            ((vram.free_bytes / 2).min(256usize << 20)) as u64
        };
        let io_bytes = if self.graph {
            (self.rgb_bytes(input) * (1 + (SCALE as usize) * (SCALE as usize))) as u64
        } else {
            0
        };
        Ok(MemoryInfo {
            buffer_bytes: [
                self.persistent_bytes() as u64,
                lane_bytes * (ARENA_CHANNELS as u64),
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

    fn session_info(&self) -> SessionInfo {
        SessionInfo {
            cache_status: self.cache_status,
            prepared_input: (self.shape.n != 0).then(|| self.shape.padded().nchw()),
            buffer_bytes: [
                self.persistent_bytes() as u64,
                if self.shape.n != 0 {
                    self.activation_bytes as u64
                } else {
                    0
                },
                if self.shape.n != 0 {
                    self.workspace_bytes as u64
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
        &self.cache_diagnostic
    }

    fn kernel_message(&self) -> String {
        let base = if self.fusing() && self.fp16_accumulation {
            "SMoSR NHWC mixed precision with FP16 body accumulation and convolution and SiLU fusion"
        } else if self.fusing() && !self.fp16 {
            "SMoSR NHWC mixed precision with convolution and SiLU fusion"
        } else if self.fp16_accumulation {
            "SMoSR NHWC mixed precision with FP16 accumulation in body convolutions"
        } else if self.fusing() {
            "SMoSR NHWC FP16 with convolution and SiLU fusion"
        } else if self.fp32 {
            "SMoSR NCHW FP32"
        } else if self.fp16 {
            "SMoSR NHWC FP16"
        } else {
            "SMoSR NHWC mixed precision"
        };
        if self.warnings.is_empty() {
            base.to_string()
        } else {
            format!("{base}; {}", self.warnings.join("; "))
        }
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        let mut out = vec![("timed_candidates", self.timed_candidates)];
        if self.fuse_silu {
            let count =
                i64::try_from(self.plans.keys().filter(|k| k[3] != 0).count()).unwrap_or(i64::MAX);
            out.push(("fused_silu_shapes", count));
        }
        out
    }

    fn clone_shared(&self) -> Option<Box<dyn KernelSession>> {
        let _scope = self.shared.primary.scope().ok()?;
        let ctx = self.shared.primary.context;
        let cudnn = CudnnHandleGuard::create().ok()?;
        let stream = CudaStream::new_non_blocking(ctx).ok()?;
        let complete = CudaEvent::new(ctx, true).ok()?;
        let timing = if self.tune_convolutions || self.fuse_silu {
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
            timing,
            net: self.net.clone(),
            fp16: self.fp16,
            fp32: self.fp32,
            graph: self.graph,
            pending: false,
            executable: None,
            arena: DeviceBuffer::empty(ctx),
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            workspace: DeviceBuffer::empty(ctx),
            buffers: [0; 8],
            shape: SmosrShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            tune_convolutions: self.tune_convolutions,
            fp16_accumulation: self.fp16_accumulation,
            fuse_silu: self.fuse_silu,
            cache_dir: self.cache_dir.clone(),
            cache_environment: self.cache_environment,
            cache_status: self.cache_status,
            cache_diagnostic: self.cache_diagnostic.clone(),
            warnings: self.warnings.clone(),
            timed_candidates: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        }))
    }
}

#[cfg(feature = "vulkan")]
pub(super) mod vulkan;
