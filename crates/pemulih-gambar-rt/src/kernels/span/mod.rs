//! SPAN kernel session: shared resources, session lifecycle and the `KernelSession` implementation.

#[cfg(feature = "cuda")]
mod forward;
#[cfg(feature = "hip")]
pub(super) mod hip;
mod memory;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(super) mod metal;
mod network;
#[cfg(feature = "cuda")]
mod plan;
#[cfg(feature = "vulkan")]
pub(super) mod vulkan;

#[cfg(feature = "cuda")]
use std::collections::{BTreeMap, HashMap};
#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use pemulih_gambar_common::binary::BinaryReader;
#[cfg(feature = "cuda")]
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::schema::SPAN_CONFIG;
#[cfg(feature = "cuda")]
use pemulih_gambar_common::{
    ModelFamily, ModelInfo, ModelPackage, Precision, Shape, TilingConstraints,
};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::kernels::kernel_images;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUfunction, CUstream};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::{
    CudaEvent, CudaGraphExec, CudaModule, CudaStream, CudnnBackendPlan, CudnnDescriptor,
    CudnnHandleGuard, DeviceBuffer, PrimaryContext, SharedBuffers, device_vram_info,
};

#[cfg(feature = "cuda")]
use self::forward::{KERNEL_NAMES, KERNELS};
#[cfg(feature = "cuda")]
use self::memory::{SpanShape, checked_shape};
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

const SCALE: i32 = SPAN_CONFIG[2] as i32;
const FEATURES: i32 = SPAN_CONFIG[3] as i32;
const BLOCKS: usize = SPAN_CONFIG[4] as usize;

#[cfg(feature = "cuda")]
struct SharedResources {
    primary: PrimaryContext,
    activations: SharedBuffers,
    _module: CudaModule,
    /// Only the FP32 path runs cuDNN convolutions.
    cudnn: Option<CudnnHandleGuard>,
    weights: DeviceBuffer,
    functions: [CUfunction; KERNELS],
}

// SAFETY: only the cuDNN/cuBLASLt handles here are `!Sync`. They are used solely by
// the session that created these resources; clones open their own handles, so no
// two threads ever use a shared handle at once. Everything else here is `Sync`.
#[cfg(feature = "cuda")]
unsafe impl Sync for SharedResources {}

#[cfg(feature = "cuda")]
pub struct SpanSession {
    shared: Arc<SharedResources>,
    cudnn: Option<CudnnHandleGuard>,
    stream: CudaStream,
    complete: CudaEvent,
    net: Network,
    fp16: bool,
    fp32: bool,
    graph: bool,
    pending: bool,
    executable: Option<CudaGraphExec>,
    arena: Arc<DeviceBuffer>,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    workspace: DeviceBuffer,
    shape: SpanShape,
    activation_bytes: usize,
    workspace_bytes: usize,
    warnings: Vec<String>,
    setup_ms: [f64; 4],
    device_used: [u64; 4],
    plans: BTreeMap<[i32; 2], CudnnBackendPlan>,
    variants: HashMap<[CUdeviceptr; 3], CudnnDescriptor>,
}

#[cfg(feature = "cuda")]
impl SpanSession {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 {
            return Err(InferError::InvalidArgument(
                "Unsupported SPAN model payload version".into(),
            ));
        }
        let fp16 = options.precision == Precision::Fp16;
        let fp32 = options.precision == Precision::Fp32;

        let mut arch = BinaryReader::new(package.section(1));
        for expected in SPAN_CONFIG {
            if arch.read_u32()? != expected {
                return Err(InferError::InvalidArgument(
                    "Unsupported SPAN architecture".into(),
                ));
            }
        }
        let data = package.section(3);
        let source = Network::source();
        if !arch.is_empty()
            || !package.section(2).is_empty()
            || package.section(4).len() != 32
            || data.len() != source.bytes
        {
            return Err(InferError::InvalidArgument(
                "Invalid SPAN metadata or weights".into(),
            ));
        }
        if let Some(name) = options.kernel_options.keys().next() {
            return Err(InferError::InvalidArgument(format!(
                "Invalid SPAN kernel option: {name}"
            )));
        }
        let (net, packed) = if fp32 {
            (source.clone(), source.full_weights(data))
        } else {
            let net = Network::half();
            let packed = net.half_weights(&source, data)?;
            (net, packed)
        };

        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::SPAN);
        let (module, _) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; KERNELS];
        for (idx, name) in KERNEL_NAMES.iter().enumerate() {
            functions[idx] = module.function(name)?;
        }

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let cudnn = fp32.then(CudnnHandleGuard::create).transpose()?;
        let weights = DeviceBuffer::alloc_unchecked(primary.context, net.bytes, "SPAN weights")?;
        weights.upload(&packed)?;

        let context = primary.context;
        let shared = Arc::new(SharedResources {
            primary,
            activations: SharedBuffers::default(),
            _module: module,
            cudnn,
            weights,
            functions,
        });

        Ok(Self {
            shared,
            cudnn: None,
            stream,
            complete,
            net,
            fp16,
            fp32,
            graph: options.enable_cuda_graph,
            pending: false,
            executable: None,
            arena: DeviceBuffer::empty(context).into(),
            stage_in: DeviceBuffer::empty(context),
            stage_out: DeviceBuffer::empty(context),
            workspace: DeviceBuffer::empty(context),
            shape: SpanShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            warnings: Vec::new(),
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        })
    }

    fn cudnn_raw(&self) -> Result<pemulih_gambar_cuda::sys::cudnn::CudnnHandle> {
        self.cudnn
            .as_ref()
            .or(self.shared.cudnn.as_ref())
            .map(CudnnHandleGuard::raw)
            .ok_or_else(|| InferError::InvalidArgument("SPAN session has no cuDNN handle".into()))
    }

    fn wait(&mut self) -> Result<()> {
        if !self.pending {
            return Ok(());
        }
        self.complete.synchronize()?;
        self.pending = false;
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl Drop for SpanSession {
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
impl SpanSession {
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
impl KernelSession for SpanSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "span",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 1,
            minimum: 1,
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
        io.output.shape = SpanShape {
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
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let workspace = if self.shape == input {
            self.workspace_bytes as u64
        } else if !self.fp32 {
            0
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
                self.net.bytes as u64,
                self.arena_bytes(input) as u64,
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
        self.prepare(shape)
    }

    fn run_host(&mut self, request: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let _scope = self.shared.primary.scope()?;
        let shape = checked_shape(request)?;
        self.prepare(shape)?;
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
        self.prepare(shape)?;
        let res = self.enqueue_after_pending(input, output, stream);
        drain_on_failure(res, stream, &mut self.pending, &mut self.warnings)
    }

    fn device_io(&self, request: Shape) -> Result<Option<(u64, u64)>> {
        let shape = checked_shape(request)?;
        Ok((self.executable.is_some() && self.shape == shape)
            .then(|| (self.stage_in.as_ptr(), self.stage_out.as_ptr())))
    }

    fn session_info(&self) -> SessionInfo {
        SessionInfo {
            cache_status: CacheStatus::Disabled,
            prepared_input: (self.shape.n != 0).then(|| self.shape.nchw()),
            buffer_bytes: [
                self.net.bytes as u64,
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
        ""
    }

    fn kernel_message(&self) -> String {
        let base = if self.fp32 {
            "SPAN NCHW FP32"
        } else if self.fp16 {
            "SPAN NHWC FP16"
        } else {
            "SPAN NHWC mixed precision"
        };
        if self.warnings.is_empty() {
            base.to_string()
        } else {
            format!("{base}; {}", self.warnings.join("; "))
        }
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        Vec::new()
    }

    fn clone_shared(&self) -> Option<Box<dyn KernelSession>> {
        let _scope = self.shared.primary.scope().ok()?;
        let ctx = self.shared.primary.context;
        let cudnn = self.fp32.then(CudnnHandleGuard::create).transpose().ok()?;
        let stream = CudaStream::new_non_blocking(ctx).ok()?;
        let complete = CudaEvent::new(ctx, true).ok()?;
        Some(Box::new(Self {
            shared: Arc::clone(&self.shared),
            cudnn,
            stream,
            complete,
            net: self.net.clone(),
            fp16: self.fp16,
            fp32: self.fp32,
            graph: self.graph,
            pending: false,
            executable: None,
            arena: DeviceBuffer::empty(ctx).into(),
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            workspace: DeviceBuffer::empty(ctx),
            shape: SpanShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            warnings: self.warnings.clone(),
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        }))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn half_weights_follow_the_kernel_layout() {
        let (source, net) = (Network::source(), Network::half());
        let mut data = vec![0u8; source.bytes];
        for filter in source.filters {
            for i in 0..filter.elements() {
                let value = half::f16::from_bits((i % 0x7c00) as u16).to_f32();
                data[filter.weight + i * 4..][..4].copy_from_slice(&value.to_le_bytes());
            }
        }
        let packed = net.half_weights(&source, &data).unwrap();
        let at = |filter: usize, index: usize| {
            let at = net.filters[filter].weight + index * 2;
            u16::from_le_bytes([packed[at], packed[at + 1]])
        };
        // Output 5, tap 4, input 9 of a 48-to-48 convolution.
        assert_eq!(
            at(1, ((4 * 3) * 48 + 5) * 16 + 1),
            ((5 * 9 + 4) * 48 + 9) as u16
        );
        // Output 1, input 4 of `conv_cat`, which reads `conv_1` and becomes tap 9 of the merged layer.
        assert_eq!(at(19, ((9 * 3) * 48 + 1) * 16 + 4), (192 + 4) as u16);
        // Output 0, tap 0, input 0 folds `conv_cat` into `conv_2`.
        let value = |i: usize| half::f16::from_bits(i as u16).to_f64();
        let folded: f64 = (0..48).map(|c| value(48 + c) * value(c * 9 * 48)).sum();
        assert_eq!(at(19, 0), half::f16::from_f64(folded).to_bits());
        // `conv_1` pads its three inputs to 16 lanes with zeros: output 0, tap 0, inputs 2 and 3.
        assert_eq!((at(0, 2), at(0, 3)), (2, 0));
    }

    #[test]
    #[ignore = "needs a CUDA device and output/native/span_s_2x.ummodel"]
    fn tensor_core_paths_match_fp32() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let package = ModelPackage::open(root.join("output/native/span_s_2x.ummodel"))?;
        let open = |precision| {
            SpanSession::open(
                &package,
                &SessionOptions {
                    precision,
                    ..Default::default()
                },
            )
        };
        let mut full = open(Precision::Fp32)?;
        let mut sessions = [
            (open(Precision::Mixed)?, false, 60.0),
            (open(Precision::Fp16)?, true, 55.0),
        ];
        for (n, h, w) in [(1, 256, 256), (2, 97, 131), (1, 1, 1), (3, 20, 47)] {
            let values: Vec<f32> = (0..n * 3 * h * w)
                .map(|i| {
                    let (x, y) = (i % w, i / w % h);
                    ((x as f32 * 0.11).sin() * (y as f32 * 0.07).cos() + (i / (w * h)) as f32 * 0.1)
                        * 0.3
                        + 0.4
                })
                .collect();
            let shape = Shape::nchw(n as u32, 3, h as u32, w as u32);
            let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let mut reference = vec![0u8; values.len() * 16];
            full.run_host(shape, &f32s(&values), &mut reference)?;
            for (session, is_half, floor) in &mut sessions {
                let input = if *is_half {
                    let halves = values.iter().map(|&x| half::f16::from_f32(x));
                    halves.flat_map(half::f16::to_le_bytes).collect()
                } else {
                    f32s(&values)
                };
                let mut output = vec![0u8; input.len() * 4];
                session.run_host(shape, &input, &mut output)?;
                let width = if *is_half { 2 } else { 4 };
                let error: f64 = output
                    .chunks_exact(width)
                    .zip(reference.as_chunks::<4>().0)
                    .map(|(a, b)| {
                        let a = if *is_half {
                            half::f16::from_le_bytes([a[0], a[1]]).to_f32()
                        } else {
                            f32::from_le_bytes([a[0], a[1], a[2], a[3]])
                        };
                        f64::from(a - f32::from_le_bytes(*b)).powi(2)
                    })
                    .sum();
                let psnr = -10.0 * (error / (values.len() * 4) as f64).log10();
                println!("{n}x{h}x{w} {}: {psnr:.2} dB", session.kernel_message());
                assert!(psnr > *floor, "{psnr} dB");
            }
        }
        Ok(())
    }
}
