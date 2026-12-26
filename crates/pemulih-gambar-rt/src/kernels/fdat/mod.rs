//! FDAT kernel session. Every size comes from the package; head dim 30 and window 8 are fixed.

#[cfg(feature = "cuda")]
mod forward;
#[cfg(feature = "hip")]
pub(super) mod hip;
#[cfg(any(feature = "cuda", feature = "hip"))]
mod layout;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(super) mod metal;
#[cfg(feature = "cuda")]
mod plan;
#[cfg(feature = "vulkan")]
pub(super) mod vulkan;

#[cfg(feature = "cuda")]
use std::collections::{BTreeMap, HashMap};
#[cfg(feature = "cuda")]
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::sync::Arc;
#[cfg(feature = "cuda")]
use std::time::Instant;

use pemulih_gambar_common::Shape;
#[cfg(feature = "cuda")]
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::schema::FdatLayoutSpec;
#[cfg(feature = "cuda")]
use pemulih_gambar_common::{
    Digest, ModelFamily, ModelInfo, ModelPackage, Precision, TilingConstraints,
};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::kernels::kernel_images;
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUfunction, CUstream};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::{
    CublasLtGemmPlan, CublasLtHandleGuard, CudaEvent, CudaGraphExec, CudaModule, CudaPlanCache,
    CudaStream, CudnnBackendPlan, CudnnDescriptor, CudnnHandleGuard, DeviceBuffer, PlanCacheStatus,
    PlanKeyBuilder, PlanShape, PrimaryContext, SharedBuffers, cudnn_set_stream, device_used_bytes,
    device_vram_info, set_func_max_shared_carveout,
};

#[cfg(feature = "cuda")]
use self::forward::{K, KERNEL_NAMES, KERNELS, Strips};
#[cfg(feature = "cuda")]
use self::layout::Network;
use crate::error::{InferError, Result};
#[cfg(feature = "cuda")]
use crate::kernel::KernelSession;
#[cfg(feature = "cuda")]
use crate::kernels::{drain_on_failure, mib_option};
#[cfg(feature = "cuda")]
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};

#[cfg(feature = "cuda")]
const DEFAULT_WORKSPACE_MIB: u64 = 512;
#[cfg(feature = "cuda")]
const MAX_WORKSPACE_MIB: u64 = 4096;
#[cfg(feature = "cuda")]
const PLAN_SCHEMA: u32 = 2;

/// Head counts instantiated in `kernels.cu`: FDAT-M and FDAT-XL.
const SUPPORTED_HEADS: [u32; 2] = [4, 6];
#[cfg(feature = "hip")]
/// Partial sums per channel Gram, `CA_SPLITS` in the HIP kernels.
const GRAM_SPLITS: usize = 128;
/// Partial sums per channel Gram on CUDA. In the half modes they are also the Gram blocks per batch
/// item, about 128 in all; FP32 runs a separate Gram kernel that is slower with fewer.
// shortcut: tuned on 16 SMs, a big GPU at batch 16 may want more than 128 blocks; scale by SM count then.
#[cfg(feature = "cuda")]
const fn gram_splits(n: usize, fp32: bool) -> usize {
    let splits = if fp32 { 128 } else { 128 / n };
    if splits < 8 { 8 } else { splits }
}
#[cfg(any(feature = "cuda", feature = "hip"))]
/// Channels per phase of the last transposed convolution, and of the RGB features after it.
const UP1_LANES: usize = 4;
#[cfg(any(feature = "cuda", feature = "hip"))]
const RGB_LANES: usize = 8;

#[cfg(feature = "cuda")]
struct SharedResources {
    primary: PrimaryContext,
    activations: SharedBuffers,
    _module: CudaModule,
    functions: [CUfunction; KERNELS],
    _weights: DeviceBuffer,
    cudnn_shared: Option<CudnnHandleGuard>,
}

// SAFETY: only the cuDNN handle is `!Sync`, and only the session that created these resources
// uses it. Everything else here is `Sync`.
#[cfg(feature = "cuda")]
unsafe impl Sync for SharedResources {}

/// Input size; `fh` and `fw` are the size of the features after the pixel unshuffle.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct FdatShape {
    pub n: i32,
    pub h: i32,
    pub w: i32,
    pub fh: i32,
    pub fw: i32,
}

impl FdatShape {
    pub fn from_shape(shape: Shape, spec: &FdatLayoutSpec) -> Result<Self> {
        let d = shape.dimensions;
        let least = minimum_size(spec);
        if shape.rank != 4 || d[1] != 3 || d[0] == 0 || d[2] < least || d[3] < least {
            return Err(InferError::InvalidArgument(format!(
                "FDAT expects an NCHW input with 3 channels and at least {least}x{least} pixels"
            )));
        }
        let (fh, fw) = (d[2].div_ceil(spec.unshuffle), d[3].div_ceil(spec.unshuffle));
        // The widest buffers hold 4 * slots channels per token; kernels index them with i32.
        let widest = [d[0], fh, fw, 4 * 32 * spec.heads]
            .iter()
            .try_fold(1u32, |size, &dim| size.checked_mul(dim));
        if widest.is_none_or(|size| size > i32::MAX as u32) {
            return Err(InferError::InvalidArgument(
                "FDAT input is too large".into(),
            ));
        }
        let [n, h, w, fh, fw] = [d[0], d[2], d[3], fh, fw].map(|v| v as i32);
        Ok(Self { n, h, w, fh, fw })
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    /// Tokens per batch item.
    pub const fn area(self) -> usize {
        (self.fh as usize) * (self.fw as usize)
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub const fn tokens(self) -> usize {
        (self.n as usize) * self.area()
    }
    #[cfg(any(feature = "cuda", feature = "hip", feature = "metal"))]
    pub const fn pixels(self) -> usize {
        (self.n as usize) * (self.h as usize) * (self.w as usize)
    }
}

/// Smallest side whose reflection up to a multiple of `unshuffle` stays inside the image.
const fn minimum_size(spec: &FdatLayoutSpec) -> u32 {
    spec.unshuffle / 2 + 1
}

#[cfg(feature = "cuda")]
/// Arena offsets. Names that share an offset are never live together.
#[derive(Clone, Copy, Default)]
pub(super) struct Buffers {
    pub stage_in: usize,
    pub stage_out: usize,
    pub in_packed: usize,
    pub sums: usize,
    pub cmap: usize,
    pub gram: usize,
    pub attn: usize,
    pub x: usize,
    pub res: usize,
    /// Four planes in FP32, one in the half modes.
    pub qkv: usize,
    /// N and the hidden channels of the half modes. They swap if there are strips, see `Strips`.
    pub sides: [usize; 2],
    pub up0: usize,
    /// Before the pixel shuffle, FP32 only.
    pub up0_raw: usize,
    pub up1_raw: usize,
    pub up1: usize,
    pub last: usize,
    pub bytes: usize,
}

#[cfg(feature = "cuda")]
impl Buffers {
    fn new(shape: FdatShape, net: &Network, precision: Precision) -> Self {
        let elem = if precision == Precision::Fp32 { 4 } else { 2 };
        // Residual stream and I/O element; `fp16` keeps both in half precision.
        let wide = if precision == Precision::Fp16 { 2 } else { 4 };
        let (n, tokens) = (shape.n as usize, shape.tokens());
        let heads = net.spec.heads as usize;
        let scale = net.spec.scale as usize;
        let plane = tokens * net.slots * elem;
        let place = |end: &mut usize, count: usize| {
            let start = *end;
            *end = (start + count).next_multiple_of(256);
            start
        };
        let mut end = 0usize;
        // Read again after the trunk to recompute the shallow features.
        let in_packed = place(&mut end, tokens * net.in_lanes * elem);
        let sums = place(&mut end, n * net.slots * 4);
        let cmap = place(&mut end, n * net.slots * 4);
        let gram = place(
            &mut end,
            n * heads * gram_splits(n, precision == Precision::Fp32) * 960 * 4,
        );
        let attn = place(&mut end, n * heads * 900 * 4);
        let x = place(&mut end, tokens * net.slots * wide);
        let res = place(&mut end, tokens * net.slots * wide);
        let fp32 = precision == Precision::Fp32;
        let strips = Strips::new(shape);
        let row = n * shape.fw as usize * net.slots * elem;
        // With strips the two planes swap, and whole windows can have more rows than the image.
        let ring = 2 * 8 * strips.ffn as usize * row;
        let [norm, hidden] = if ring == 0 {
            [plane, 2 * plane]
        } else {
            [plane.max(ring); 2]
        };
        let qkv = place(&mut end, if fp32 { 4 * plane } else { plane });
        let sides = if fp32 {
            [qkv; 2]
        } else {
            [place(&mut end, norm), place(&mut end, hidden)]
        };

        // The upsampler reuses the trunk from `x` on.
        let rgb = tokens * 16 * RGB_LANES * elem;
        let output = shape.pixels() * scale * scale * 3 * wide;
        let mut tail = x;
        let (up0, up0_raw, up1_raw, up1, last, stage_out);
        if fp32 {
            // The first shuffle writes `up0` over `x`, which `up0_raw` leaves alive.
            up0 = place(&mut tail, 4 * plane);
            up0_raw = tail;
            end = end.max(up0_raw + 4 * plane);
            up1_raw = place(&mut tail, tokens * 16 * UP1_LANES * elem);
            up1 = place(&mut tail, rgb);
            last = place(&mut tail, rgb);
            stage_out = place(&mut tail, output);
        } else {
            // `up0` is a ring. It is dead once `up1` is written, which is dead once `last` is.
            place(&mut tail, plane);
            up0 = place(
                &mut tail,
                match strips.upsample_ring() as usize {
                    0 => 4 * plane,
                    rows => rows * 2 * row,
                },
            );
            (up0_raw, up1_raw) = (up0, up0);
            up1 = place(&mut tail, rgb);
            let mut reuse = x;
            last = place(&mut reuse, rgb);
            stage_out = place(&mut reuse, output);
            end = end.max(reuse);
        }
        Self {
            stage_in: qkv,
            stage_out,
            in_packed,
            sums,
            cmap,
            gram,
            attn,
            x,
            res,
            qkv,
            sides,
            up0,
            up0_raw,
            up1_raw,
            up1,
            last,
            bytes: end.max(tail),
        }
    }
}

#[cfg(feature = "cuda")]
pub struct FdatSession {
    shared: Arc<SharedResources>,
    net: Network,
    weights: CUdeviceptr,
    cudnn_owned: Option<CudnnHandleGuard>,
    blas: CublasLtHandleGuard,
    stream: CudaStream,
    complete: CudaEvent,
    timing: [CudaEvent; 2],
    fp16: bool,
    fp32: bool,
    graph: bool,
    pending: bool,
    workspace_limit: u64,
    executable: Option<CudaGraphExec>,
    scratch: DeviceBuffer,
    arena: Arc<DeviceBuffer>,
    buffers: Buffers,
    shape: FdatShape,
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
    gemms: BTreeMap<PlanShape, CublasLtGemmPlan>,
    /// Stage name and completion event of each step, when profiling.
    #[cfg(test)]
    trace: std::cell::RefCell<Option<Vec<(String, CudaEvent)>>>,
}

#[cfg(feature = "cuda")]
impl FdatSession {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != ModelFamily::FDAT.expected_schema() {
            return Err(InferError::InvalidArgument(
                "Unsupported FDAT model payload version".into(),
            ));
        }
        let spec = FdatLayoutSpec::parse(package.section(1)).ok_or_else(|| {
            InferError::InvalidArgument("Unsupported FDAT model architecture".into())
        })?;
        if !package.section(2).is_empty() || package.section(4).len() != 32 {
            return Err(InferError::InvalidArgument(
                "Invalid FDAT model metadata".into(),
            ));
        }
        if !SUPPORTED_HEADS.contains(&spec.heads) {
            return Err(InferError::InvalidArgument(format!(
                "FDAT models with {} channels are not supported yet (expected 120 or 180)",
                spec.embed_dim
            )));
        }
        let fp32 = options.precision == Precision::Fp32;
        let fp16 = options.precision == Precision::Fp16;
        let (net, host) = Network::pack(spec, package.section(3), !fp32)?;
        let mut workspace_limit = DEFAULT_WORKSPACE_MIB << 20;
        for (name, &value) in &options.kernel_options {
            match name.as_str() {
                "workspace_mib" => {
                    workspace_limit = mib_option("FDAT option", name, value, MAX_WORKSPACE_MIB)?;
                }
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Unknown FDAT option: {name} (expected workspace_mib)"
                    )));
                }
            }
        }
        let primary = PrimaryContext::retain(options.device_id)?;
        let ctx = primary.context;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::FDAT);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let suffix = match options.precision {
            Precision::Fp32 => "f32",
            Precision::Mixed => "mixed",
            Precision::Fp16 => "fp16",
        };
        let mut functions = [CUfunction::NULL; KERNELS];
        for (function, (name, modes)) in functions.iter_mut().zip(KERNEL_NAMES) {
            if modes[usize::from(!fp32)] {
                *function = module.function(&format!("{name}_h{}_{suffix}", spec.heads))?;
            }
        }
        if !fp32 {
            // Their blocks per SM only fit with the largest shared memory.
            for &function in &functions[K::LnAttn as usize..=K::UpsampleGelu as usize] {
                set_func_max_shared_carveout(function)?;
            }
        }

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let timing = [
            CudaEvent::new(primary.context, false)?,
            CudaEvent::new(primary.context, false)?,
        ];
        let cudnn_shared = CudnnHandleGuard::create()?;
        let blas = CublasLtHandleGuard::create()?;

        let weights =
            DeviceBuffer::alloc(primary.context, primary.device, host.len(), "FDAT weights")?;
        weights.upload(&host)?;
        let weights_ptr = weights.as_ptr();

        let (cache_environment, cache_environment_error) = if let Some(dir) = &options.cache_dir
            && !dir.as_os_str().is_empty()
        {
            let mode: u32 = if fp32 {
                2
            } else if fp16 {
                1
            } else {
                0
            };
            match PlanKeyBuilder::new(
                ModelFamily::FDAT.id(),
                PLAN_SCHEMA,
                &package.digest,
                image,
                primary.device,
            ) {
                Ok(key) => (key.u32(mode).u64(workspace_limit).finish(), String::new()),
                Err(e) => ([0u8; 32], e.to_string()),
            }
        } else {
            ([0u8; 32], String::new())
        };

        Ok(Self {
            shared: Arc::new(SharedResources {
                primary,
                activations: SharedBuffers::default(),
                _module: module,
                functions,
                _weights: weights,
                cudnn_shared: Some(cudnn_shared),
            }),
            net,
            weights: weights_ptr,
            cudnn_owned: None,
            blas,
            stream,
            complete,
            timing,
            fp16,
            fp32,
            graph: options.enable_cuda_graph,
            pending: false,
            workspace_limit,
            executable: None,
            scratch: DeviceBuffer::empty(ctx),
            arena: DeviceBuffer::empty(ctx).into(),
            buffers: Buffers::default(),
            shape: FdatShape::default(),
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
            plan_cache: CudaPlanCache::new(ModelFamily::FDAT.id(), PLAN_SCHEMA, true),
            warnings: Vec::new(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
            gemms: BTreeMap::new(),
            #[cfg(test)]
            trace: std::cell::RefCell::new(None),
        })
    }

    #[cfg(test)]
    pub(super) fn mark(&self, stream: CUstream, label: String) -> Result<()> {
        if let Some(trace) = self.trace.borrow_mut().as_mut() {
            let event = CudaEvent::new(self.shared.primary.context, false)?;
            event.record(stream)?;
            trace.push((label, event));
        }
        Ok(())
    }

    fn kernel(&self, k: K) -> CUfunction {
        self.shared.functions[k as usize]
    }

    pub(super) fn cudnn_raw(&self) -> pemulih_gambar_cuda::sys::cudnn::CudnnHandle {
        self.cudnn_owned
            .as_ref()
            .or(self.shared.cudnn_shared.as_ref())
            .expect("cuDNN handle initialized")
            .raw()
    }

    pub(super) fn bind_stream(&self, stream: CUstream) -> Result<()> {
        cudnn_set_stream(self.cudnn_raw(), stream)?;
        Ok(())
    }

    pub(super) fn weight(&self, offset: usize) -> CUdeviceptr {
        self.weights + offset as u64
    }

    pub(super) fn arena_ptr(&self, offset: usize) -> CUdeviceptr {
        self.arena.as_ptr() + offset as u64
    }

    fn release_shape(&mut self) {
        self.executable = None;
        self.variants.clear();
        self.plans.clear();
        self.gemms.clear();
        self.plan_cache = CudaPlanCache::new(ModelFamily::FDAT.id(), PLAN_SCHEMA, true);
        let ctx = self.shared.primary.context;
        self.scratch = DeviceBuffer::empty(ctx);
        self.arena = DeviceBuffer::empty(ctx).into();
        self.buffers = Buffers::default();
        self.activation_bytes = 0;
        self.workspace_bytes = 0;
    }

    /// Output pixels per input pixel along one axis.
    const fn upscale(&self) -> usize {
        self.net.spec.scale as usize
    }

    /// Bytes per element of the caller's input and output tensors.
    const fn io_elem(&self) -> usize {
        if self.fp16 { 2 } else { 4 }
    }

    const fn precision(&self) -> Precision {
        if self.fp32 {
            Precision::Fp32
        } else if self.fp16 {
            Precision::Fp16
        } else {
            Precision::Mixed
        }
    }

    fn stage_in(&self) -> CUdeviceptr {
        self.arena_ptr(self.buffers.stage_in)
    }

    fn stage_out(&self) -> CUdeviceptr {
        self.arena_ptr(self.buffers.stage_out)
    }

    fn prepare(&mut self, shape: FdatShape) -> Result<()> {
        if self.shape == shape {
            return Ok(());
        }
        let t0 = Instant::now();
        self.release_shape();
        self.shape = shape;
        self.buffers = Buffers::new(shape, &self.net, self.precision());
        self.activation_bytes = self.buffers.bytes;
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;
        let stream = self.stream.raw();
        self.arena =
            self.shared
                .activations
                .alloc(ctx, dev, 0, self.buffers.bytes, "FDAT arena")?;
        self.device_used[0] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        self.load_plan_cache();
        // Tuning runs convolutions into the arena, so it must be ordered with `stream`.
        self.bind_stream(stream)?;
        let FdatShape { n, fh, fw, .. } = shape;
        let net = &self.net;
        let b = self.buffers;
        let (slots, rgb) = (net.slots as i32, RGB_LANES as i32);
        let first = [n, fh, fw, net.in_lanes as i32, slots];
        let up1 = [n, 2 * fh, 2 * fw, slots, 4 * UP1_LANES as i32];
        let conv_out = if self.fp32 {
            b.qkv + 4 * shape.tokens() * net.slots
        } else {
            b.sides[0]
        };
        let mut convs = vec![
            (first, b.in_packed, b.x, net.first_w),
            ([n, fh, fw, slots, slots], b.qkv, conv_out, net.after_w),
            ([n, 4 * fh, 4 * fw, rgb, rgb], b.up1, b.last, net.last_w),
        ];
        if self.fp32 {
            convs.push(([n, fh, fw, slots, 4 * slots], b.x, b.up0_raw, net.up0_w));
            convs.push((up1, b.up0, b.up1_raw, net.up1_w));
        }
        for (key, input, output, weight) in convs {
            self.make_conv_plan(
                key,
                self.arena_ptr(input),
                self.arena_ptr(output),
                self.weight(weight),
            )?;
        }
        if self.fp32 {
            self.make_gemm_plan(shape.tokens() as i32)?;
        }
        self.stream.synchronize()?;
        self.device_used[1] = device_used_bytes()?;
        let ws = self.workspace_bytes;
        self.scratch = DeviceBuffer::empty(ctx);
        if ws > 0 && !self.scratch.ensure_scratch(stream, ws)? {
            return Err(InferError::Cuda(
                pemulih_gambar_cuda::CudaError::OutOfMemory {
                    operation: "FDAT workspace",
                },
            ));
        }
        let plan_key = self.plan_key;
        self.plan_cache.save(&plan_key);
        self.setup_ms[1] = t1.elapsed().as_secs_f64() * 1000.0;

        if self.graph {
            let t2 = Instant::now();
            let (st_in, st_out) = (self.stage_in(), self.stage_out());
            let in_bytes = shape.pixels() * 3 * self.io_elem();
            pemulih_gambar_cuda::memset_d8_async(st_in, 0, in_bytes, stream)?;
            self.forward(st_in, st_out, stream)?;
            self.stream.synchronize()?;
            self.setup_ms[2] = t2.elapsed().as_secs_f64() * 1000.0;

            let t3 = Instant::now();
            let exec = CudaGraphExec::capture(ctx, stream, || {
                self.forward(st_in, st_out, stream)
                    .map_err(|e| pemulih_gambar_cuda::CudaError::Unsupported(e.to_string()))
            })?;
            self.executable = Some(exec);
            self.setup_ms[3] = t3.elapsed().as_secs_f64() * 1000.0;
        }
        self.device_used[3] = device_used_bytes()?;
        Ok(())
    }

    pub(super) fn execute(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        if self.pending {
            self.complete.wait_in(stream)?;
        }
        if let Some(exec) = &self.executable {
            let in_bytes = self.shape.pixels() * 3 * self.io_elem();
            let out_bytes = in_bytes * self.upscale().pow(2);
            let (stage_in, stage_out) = (self.stage_in(), self.stage_out());
            if input != stage_in {
                pemulih_gambar_cuda::memcpy_d_to_d_async(stage_in, input, in_bytes, stream)?;
            }
            exec.launch(stream)?;
            if output != stage_out {
                pemulih_gambar_cuda::memcpy_d_to_d_async(output, stage_out, out_bytes, stream)?;
            }
        } else {
            self.bind_stream(stream)?;
            self.forward(input, output, stream)?;
        }
        self.pending = true;
        self.complete.record(stream)?;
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
impl Drop for FdatSession {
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
impl KernelSession for FdatSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "fdat",
            scale: self.net.spec.scale,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 1,
            minimum: minimum_size(&self.net.spec) as i32,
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
        let s = FdatShape::from_shape(request, &self.net.spec)?;
        let elem = if self.fp16 { 2 } else { 4 };
        let [n, _, h, w] = request.dimensions;
        let mut io = self.tensors();
        io.input.shape = request;
        io.input.bytes = (s.pixels() * 3 * elem) as u64;
        io.output.shape = Shape::nchw(n, 3, h * self.net.spec.scale, w * self.net.spec.scale);
        io.output.bytes = (s.pixels() * self.upscale().pow(2) * 3 * elem) as u64;
        Ok(io)
    }

    fn estimate_memory(&self, request: Shape) -> Result<MemoryInfo> {
        let shape = FdatShape::from_shape(request, &self.net.spec)?;
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let buffers = Buffers::new(shape, &self.net, self.precision());
        Ok(MemoryInfo {
            buffer_bytes: [
                self.net.bytes as u64,
                buffers.bytes as u64,
                if self.shape == shape {
                    self.workspace_bytes as u64
                } else {
                    self.workspace_limit
                },
                0, // Staging lives in the activation arena.
            ],
            device_free: vram.free_bytes as u64,
            device_total: vram.total_bytes as u64,
        })
    }

    fn prepare_shape(&mut self, request: Shape) -> Result<()> {
        let shape = FdatShape::from_shape(request, &self.net.spec)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(shape)
    }

    fn run_host(&mut self, request: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let shape = FdatShape::from_shape(request, &self.net.spec)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(shape)?;
        self.wait()?;
        let in_bytes = shape.pixels() * 3 * self.io_elem();
        let out_bytes = in_bytes * self.upscale().pow(2);
        let stream = self.stream.raw();
        let (stage_in, stage_out) = (self.stage_in(), self.stage_out());
        pemulih_gambar_cuda::memcpy_h_to_d_async(stage_in, &input[..in_bytes], stream)?;
        self.execute(stage_in, stage_out, stream).inspect_err(|_| {
            let _ = self.stream.synchronize();
        })?;
        pemulih_gambar_cuda::memcpy_d_to_h_async(&mut output[..out_bytes], stage_out, stream)?;
        self.stream.synchronize()?;
        self.pending = false;
        Ok(())
    }

    fn enqueue_device(
        &mut self,
        request: Shape,
        input: u64,
        output: u64,
        stream: CUstream,
    ) -> Result<()> {
        let shape = FdatShape::from_shape(request, &self.net.spec)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(shape)?;
        self.bind_stream(stream)?;
        let res = self.execute(input, output, stream);
        drain_on_failure(res, stream, &mut self.pending, &mut self.warnings)
    }

    fn device_io(&self, request: Shape) -> Result<Option<(u64, u64)>> {
        let shape = FdatShape::from_shape(request, &self.net.spec)?;
        Ok((self.executable.is_some() && self.shape == shape)
            .then(|| (self.stage_in(), self.stage_out())))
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
            buffer_bytes: [self.net.bytes as u64, 0, 0, 0],
            startup_device_used_bytes: [0; 4],
            model_load_ms: 0.0,
            shape_setup_ms: [0.0; 4],
        };
        if self.shape.n > 0 {
            info.prepared_input = Some(Shape::nchw(
                self.shape.n as u32,
                3,
                self.shape.h as u32,
                self.shape.w as u32,
            ));
            info.buffer_bytes[1] = self.activation_bytes as u64;
            info.buffer_bytes[2] = self.workspace_bytes as u64;
            info.startup_device_used_bytes = self.device_used;
            info.shape_setup_ms = self.setup_ms;
        }
        info
    }

    fn cache_message(&self) -> &str {
        &self.plan_cache.diagnostic
    }

    fn kernel_message(&self) -> String {
        format!(
            "dense=cuDNN backend, linear={}{}, plans={}, timed={}, peak_ws={}MB",
            if self.fp32 { "cuBLASLt" } else { "fused TC" },
            if self.fp32 { "" } else { "+LN/residual" },
            self.plans.len() + self.gemms.len(),
            self.timed_plans,
            self.peak_workspace_bytes >> 20
        )
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        vec![
            ("timed_plans", i64::from(self.timed_plans)),
            ("workspace_bytes", self.workspace_bytes as i64),
            ("peak_workspace_bytes", self.peak_workspace_bytes as i64),
        ]
    }

    fn clone_shared(&self) -> Option<Box<dyn KernelSession>> {
        // Edge tiles share the weights and module; plans, arenas, streams and handles are their own.
        let _scope = self.shared.primary.scope().ok()?;
        let ctx = self.shared.primary.context;
        Some(Box::new(Self {
            shared: Arc::clone(&self.shared),
            net: self.net.clone(),
            weights: self.weights,
            cudnn_owned: Some(CudnnHandleGuard::create().ok()?),
            blas: CublasLtHandleGuard::create().ok()?,
            stream: CudaStream::new_non_blocking(ctx).ok()?,
            complete: CudaEvent::new(ctx, true).ok()?,
            timing: [
                CudaEvent::new(ctx, false).ok()?,
                CudaEvent::new(ctx, false).ok()?,
            ],
            fp16: self.fp16,
            fp32: self.fp32,
            graph: self.graph,
            pending: false,
            workspace_limit: self.workspace_limit,
            executable: None,
            scratch: DeviceBuffer::empty(ctx),
            arena: DeviceBuffer::empty(ctx).into(),
            buffers: Buffers::default(),
            shape: FdatShape::default(),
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
            plan_cache: CudaPlanCache::new(ModelFamily::FDAT.id(), PLAN_SCHEMA, true),
            warnings: self.warnings.clone(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
            gemms: BTreeMap::new(),
            #[cfg(test)]
            trace: std::cell::RefCell::new(None),
        }))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use pemulih_gambar_common::float_to_half;
    use std::path::Path;

    const SIDE: u32 = 256;

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn open(precision: Precision) -> Result<FdatSession> {
        let model = std::env::var("FDAT_TEST_MODEL").unwrap_or_else(|_| "fdat_m_2x".into());
        let package = ModelPackage::open(root().join(format!("output/native/{model}.ummodel")))?;
        FdatSession::open(
            &package,
            &SessionOptions {
                precision,
                cache_dir: Some(root().join("output/fdat-cache")),
                enable_cuda_graph: true,
                ..Default::default()
            },
        )
    }

    fn run(precision: Precision, [n, h, w]: [u32; 3]) -> Result<Vec<f32>> {
        // Smooth gradients with hard edges, values in 0..1.
        let input = (0..n * 3 * h * w).map(|i| {
            let (x, y, c) = (i % w, i / w % h, i / (w * h));
            let wave = ((x * (c + 1)) as f32 * 0.05).sin() * (y as f32 * 0.07).cos();
            0.4 + 0.3 * wave + 0.2 * ((x / 24 + y / 40 + c) % 2) as f32
        });
        let half = precision == Precision::Fp16;
        let bytes: Vec<u8> = if half {
            input.flat_map(|v| float_to_half(v).to_le_bytes()).collect()
        } else {
            input.flat_map(f32::to_le_bytes).collect()
        };
        let mut session = open(precision)?;
        let mut out = vec![0u8; bytes.len() * session.upscale().pow(2)];
        session.run_host(Shape::nchw(n, 3, h, w), &bytes, &mut out)?;
        Ok(if half {
            let values = out.as_chunks::<2>().0.iter();
            values
                .map(|b| half::f16::from_le_bytes(*b).to_f32())
                .collect()
        } else {
            let values = out.as_chunks::<4>().0.iter();
            values.map(|b| f32::from_le_bytes(*b)).collect()
        })
    }

    /// Odd sizes, sizes that are not multiples of the window, and batch 2. The Torch comparison of
    /// `fp32` is in `docs/dev/handoff-fdat.md`.
    #[test]
    #[ignore = "needs a CUDA GPU and the exported FDAT package"]
    fn fdat_precision_parity() -> Result<()> {
        for shape in [
            [1, 64, 64],
            [2, 5, 9],
            [1, 45, 83],
            [2, 32, 40],
            [1, 261, 259],
            [1, 250, 256],
            [5, 116, 128],
            [1, SIDE, SIDE],
        ] {
            let reference = run(Precision::Fp32, shape)?;
            for (precision, floor) in [(Precision::Mixed, 60.0), (Precision::Fp16, 50.0)] {
                let got = run(precision, shape)?;
                let pairs = got.iter().zip(&reference);
                let sum: f64 = pairs.map(|(a, b)| f64::from(a - b).powi(2)).sum();
                let psnr = -10.0 * (sum / got.len() as f64).log10();
                println!("PARITY {shape:?} {precision:?}: {psnr:.2} dB");
                assert!(psnr > floor, "{shape:?} {precision:?}: {psnr:.2} dB");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "needs a CUDA GPU and the exported FDAT package"]
    fn profile_fdat_stages() -> Result<()> {
        for precision in [Precision::Fp16, Precision::Mixed] {
            let mut session = open(precision)?;
            let shared = Arc::clone(&session.shared);
            let _scope = shared.primary.scope()?;
            let request = Shape::nchw(1, 3, SIDE, SIDE);
            session.prepare(FdatShape::from_shape(request, &session.net.spec)?)?;
            let stream = session.stream.raw();
            session.bind_stream(stream)?;
            let (input, output) = (session.stage_in(), session.stage_out());

            let mut graph_ms = Vec::new();
            for _ in 0..30 {
                session.timing[0].record(stream)?;
                if let Some(exec) = &session.executable {
                    exec.launch(stream)?;
                }
                session.timing[1].record(stream)?;
                session.timing[1].synchronize()?;
                graph_ms.push(session.timing[1].elapsed_ms_since(&session.timing[0])?);
            }
            graph_ms.sort_by(f32::total_cmp);

            const RUNS: usize = 8;
            let mut stages: BTreeMap<String, (usize, f64)> = BTreeMap::new();
            for _ in 0..RUNS {
                *session.trace.borrow_mut() = Some(Vec::new());
                session.mark(stream, "start".into())?;
                session.forward(input, output, stream)?;
                session.stream.synchronize()?;
                let trace = session.trace.borrow_mut().take().unwrap_or_default();
                for pair in trace.windows(2) {
                    let entry = stages.entry(pair[1].0.clone()).or_default();
                    entry.0 += 1;
                    entry.1 += f64::from(pair[1].1.elapsed_ms_since(&pair[0].1)?);
                }
            }
            let mut rows: Vec<_> = stages.into_iter().collect();
            rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
            println!(
                "{precision:?}: graph median {:.2} ms, min {:.2} ms, arena {} MiB",
                graph_ms[15],
                graph_ms[0],
                session.activation_bytes >> 20
            );
            for (name, (count, ms)) in rows {
                println!(
                    "  {name:<28} x{:<3} {:8.3} ms total {:7.3} ms each",
                    count / RUNS,
                    ms / RUNS as f64,
                    ms / count as f64
                );
            }
        }
        Ok(())
    }
}
