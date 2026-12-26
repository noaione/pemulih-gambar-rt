//! DAT2 kernel session.

#[cfg(feature = "cuda")]
mod forward;
#[cfg(feature = "hip")]
pub(super) mod hip;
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
    device_vram_info, float_to_half, set_func_max_dynamic_shared_size,
    set_func_max_shared_carveout,
};

use crate::error::{InferError, Result};
#[cfg(feature = "cuda")]
use crate::kernel::KernelSession;
#[cfg(feature = "cuda")]
use crate::kernels::{drain_on_failure, mib_option};
#[cfg(feature = "cuda")]
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
#[cfg(feature = "cuda")]
use layout::{NetworkLayout, PAD};

#[cfg(feature = "cuda")]
const DEFAULT_WORKSPACE_MIB: u64 = 512;
#[cfg(feature = "cuda")]
const MAX_WORKSPACE_MIB: u64 = 4096;
#[cfg(feature = "cuda")]
const PLAN_SCHEMA: u32 = 3;

#[cfg(feature = "cuda")]
const GATE_FLOAT_SMEM: usize = 100 * 192 * 4;
#[cfg(feature = "cuda")]
const SPATIAL_HALF_SMEM: usize = 2 * 256 * 32 * 2 + 945 * 4 + 256;
#[cfg(feature = "cuda")]
const SPATIAL_F32_SMEM: usize = 2 * 256 * 32 * 4 + 945 * 4 + 256;

#[cfg(any(feature = "cuda", feature = "hip"))]
/// Token ranges per channel Gram, `CA_SPLITS` in `kernels.cu`.
const GRAM_SPLITS: u32 = 32;

#[cfg(any(feature = "cuda", feature = "hip"))]
/// The last two upsampler stages run in this many horizontal strips, which keeps
/// their 64-channel full-resolution buffers below the trunk's peak.
const UP_STRIPS: usize = 4;
#[cfg(any(feature = "cuda", feature = "hip"))]
/// Extra rows per strip side for the 3x3 convolutions before and after the last shuffle.
const STRIP_HALO: usize = 2;

#[cfg(feature = "cuda")]
const KERNELS: usize = 53;
#[cfg(feature = "cuda")]
const KERNEL_NAMES: [&str; KERNELS] = [
    "pack_input_f32",
    "pack_input_f16",
    "pack_input_fp32",
    "unpack_half_to_float",
    "unpack_half_to_half",
    "unpack_float_to_float",
    "ln_init_half",
    "ln_init_float",
    "ln_affine_to_half",
    "ln_affine_f32",
    "ln_bare_f32",
    "convert_x_float",
    "group_residual_half",
    "group_residual_float",
    "body_output_half",
    "body_output_float",
    "bias_leaky_half",
    "bias_leaky_float",
    "shuffle_half",
    "shuffle_float",
    "depthwise_attn_half_sums",
    "depthwise_attn_half_nosums",
    "depthwise_attn_float_sums",
    "depthwise_attn_float_nosums",
    "gate_half",
    "gate_float",
    "channel_map",
    "interaction_float_spatial",
    "interaction_float_channel",
    "channel_gram_half",
    "channel_gram_float",
    "channel_softmax",
    "channel_apply_half",
    "channel_apply_float",
    "ln_qkv_mixed",
    "ln_qkv_fp16",
    "fc2_mixed",
    "fc2_fp16",
    "fc2_ln_qkv_mixed",
    "fc2_ln_qkv_fp16",
    "proj_fc1_mixed_spatial",
    "proj_fc1_mixed_channel",
    "proj_fc1_fp16_spatial",
    "proj_fc1_fp16_channel",
    "spatial_attn_half",
    "spatial_attn_half_shifted",
    "spatial_attn_fp16",
    "spatial_attn_fp16_shifted",
    "spatial_attn_f32",
    "spatial_attn_f32_shifted",
    "ln_init_fp16",
    "ln_affine_fp16",
    "group_residual_fp16",
];

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum K {
    PackInputF32 = 0,
    PackInputF16 = 1,
    PackInputFp32 = 2,
    UnpackHalfToFloat = 3,
    UnpackHalfToHalf = 4,
    UnpackFloatToFloat = 5,
    LnInitHalf = 6,
    LnInitFloat = 7,
    LnAffineToHalf = 8,
    LnAffineF32 = 9,
    LnBareF32 = 10,
    ConvertXFloat = 11,
    GroupResidualHalf = 12,
    GroupResidualFloat = 13,
    BodyOutputHalf = 14,
    BodyOutputFloat = 15,
    BiasLeakyHalf = 16,
    BiasLeakyFloat = 17,
    ShuffleHalf = 18,
    ShuffleFloat = 19,
    DepthwiseHalfSums = 20,
    DepthwiseHalfNoSums = 21,
    DepthwiseFloatSums = 22,
    DepthwiseFloatNoSums = 23,
    GateHalf = 24,
    GateFloat = 25,
    ChannelMap = 26,
    InteractionFloatSpatial = 27,
    InteractionFloatChannel = 28,
    ChannelGramHalf = 29,
    ChannelGramFloat = 30,
    ChannelSoftmax = 31,
    ChannelApplyHalf = 32,
    ChannelApplyFloat = 33,
    LnQkvMixed = 34,
    LnQkvFp16 = 35,
    Fc2Mixed = 36,
    Fc2Fp16 = 37,
    Fc2LnQkvMixed = 38,
    Fc2LnQkvFp16 = 39,
    ProjFc1MixedSpatial = 40,
    ProjFc1MixedChannel = 41,
    ProjFc1Fp16Spatial = 42,
    ProjFc1Fp16Channel = 43,
    SpatialHalf = 44,
    SpatialHalfShifted = 45,
    SpatialFp16 = 46,
    SpatialFp16Shifted = 47,
    SpatialF32 = 48,
    SpatialF32Shifted = 49,
    LnInitFp16 = 50,
    LnAffineFp16 = 51,
    GroupResidualFp16 = 52,
}

#[cfg(feature = "cuda")]
struct SharedResources {
    primary: PrimaryContext,
    activations: SharedBuffers,
    _module: CudaModule,
    functions: [CUfunction; KERNELS],
    _weights: DeviceBuffer,
    cudnn_shared: Option<CudnnHandleGuard>,
}

#[cfg(feature = "cuda")]
unsafe impl Sync for SharedResources {}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Dat2Shape {
    pub n: i32,
    pub h: i32,
    pub w: i32,
}

impl Dat2Shape {
    pub fn from_shape(shape: Shape) -> Result<Self> {
        let d = shape.dimensions;
        if shape.rank != 4 || d[1] != 3 || d[0] == 0 || d[2] == 0 || d[3] == 0 {
            return Err(InferError::InvalidArgument(
                "DAT2 expects an NCHW input with 3 channels and positive dimensions".into(),
            ));
        }
        let n = i32::try_from(d[0])
            .map_err(|_| InferError::InvalidArgument("DAT2 batch is too large".into()))?;
        let h = i32::try_from(d[2])
            .map_err(|_| InferError::InvalidArgument("DAT2 height is too large".into()))?;
        let w = i32::try_from(d[3])
            .map_err(|_| InferError::InvalidArgument("DAT2 width is too large".into()))?;
        Ok(Self { n, h, w })
    }
    #[cfg(any(feature = "cuda", feature = "hip", feature = "metal"))]
    pub const fn tokens(self) -> usize {
        (self.n as usize) * self.area()
    }
    #[cfg(any(feature = "cuda", feature = "hip", feature = "metal"))]
    pub const fn area(self) -> usize {
        (self.h as usize) * (self.w as usize)
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    /// Rows of an upsampler strip at twice the input height, without and with its halo.
    pub fn strip_rows(self) -> (usize, usize) {
        let rows = 2 * self.h as usize;
        let core = rows.div_ceil(UP_STRIPS);
        (core, (core + 2 * STRIP_HALO).min(rows))
    }
}

#[cfg(feature = "cuda")]
/// Arena offsets. Names that share an offset are never live together.
#[derive(Clone, Copy, Default)]
pub(super) struct Buffers {
    pub stage_in: usize,
    pub stage_out: usize,
    pub in_packed: usize,
    pub fea: usize,
    pub x: usize,
    pub res: usize,
    pub qkv: usize,
    pub att: usize,
    pub cv: usize,
    pub hidden: usize,
    pub gated: usize,
    pub conv_in: usize,
    pub conv_out: usize,
    pub up0_out: usize,
    pub up_in: usize,
    pub up_big: usize,
    pub up_out: usize,
    pub up_last: usize,
    pub sums: usize,
    pub cmap: usize,
    pub gram: usize,
    pub attn_mat: usize,
    pub bytes: usize,
}

#[cfg(feature = "cuda")]
impl Buffers {
    pub fn new(shape: Dat2Shape, precision: Precision) -> Self {
        let fp32 = precision == Precision::Fp32;
        let elem = if fp32 { 4 } else { 2 };
        // Residual stream and I/O element; `fp16` keeps both in half precision.
        let wide = if precision == Precision::Fp16 { 2 } else { 4 };
        let tokens = shape.tokens();
        let n = shape.n as usize;
        let mut bytes = 0usize;
        let mut take = |count: usize| {
            let start = bytes;
            bytes = (start + count).next_multiple_of(256);
            start
        };
        let plane = tokens * 192 * elem;
        // Read again after the trunk to recompute the shallow features.
        let in_packed = take(tokens * 8 * elem);
        let sums = take(n * 192 * 4);
        let cmap = take(n * 192 * 4);
        let gram = take(n * 6 * GRAM_SPLITS as usize * 960 * 4);
        let attn_mat = take(n * 5400 * 4);
        let x = take(tokens * 192 * wide);
        let res = take(tokens * 192 * wide);
        let qkv = take(3 * plane);
        // The half modes overwrite the Q, K and V planes in place.
        let (att, cv) = if fp32 {
            (take(plane), take(plane))
        } else {
            (qkv, qkv + plane)
        };
        let (gated, conv_in, conv_out) = if fp32 {
            (att, cv, att)
        } else {
            (qkv + 2 * plane, att, cv)
        };
        let trunk = take(0);

        // The upsampler reuses the trunk from `x` on: `conv_out` -> `up0_out` ->
        // `up_in`, then one strip at a time through the buffers below.
        let mut end = x;
        let mut take_strip = |count: usize| {
            let start = end;
            end = (start + count).next_multiple_of(256);
            start
        };
        let strip_tokens = shape.strip_rows().1 * 2 * shape.w as usize;
        let up_big = take_strip(strip_tokens * 256 * elem);
        let up_out = take_strip(strip_tokens * 256 * elem);
        let up_last = take_strip(strip_tokens * 4 * 8 * elem);
        let stage_out = take_strip(tokens * 48 * wide);
        let up_in = end.max(qkv);
        let up_end = up_in + tokens * 256 * elem;
        take(up_end.saturating_sub(trunk));
        Self {
            stage_in: x,
            stage_out,
            in_packed,
            // Consumed before the buffer it borrows is written, both times.
            fea: if fp32 { res } else { x },
            x,
            res,
            qkv,
            att,
            cv,
            hidden: qkv,
            gated,
            conv_in,
            conv_out,
            up0_out: x,
            up_in,
            up_big,
            up_out,
            up_last,
            sums,
            cmap,
            gram,
            attn_mat,
            bytes,
        }
    }
}

#[cfg(feature = "cuda")]
pub struct Dat2Session {
    shared: Arc<SharedResources>,
    layout: NetworkLayout,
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
    shape: Dat2Shape,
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
impl Dat2Session {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != ModelFamily::DAT2.expected_schema() {
            return Err(InferError::InvalidArgument(
                "Unsupported DAT2 model payload version".into(),
            ));
        }
        if !package.section(2).is_empty() || package.section(4).len() != 32 {
            return Err(InferError::InvalidArgument(
                "Invalid DAT2 model metadata".into(),
            ));
        }
        let packed = NetworkLayout::build(false)?;
        let data = package.section(3);
        if data.len() != packed.bytes {
            return Err(InferError::InvalidArgument(
                "Invalid DAT2 weight layout".into(),
            ));
        }
        let fp32 = options.precision == Precision::Fp32;
        let fp16 = options.precision == Precision::Fp16;
        let layout = NetworkLayout::build(!fp32)?;
        let mut workspace_limit = DEFAULT_WORKSPACE_MIB << 20;
        for (name, &value) in &options.kernel_options {
            match name.as_str() {
                "workspace_mib" => {
                    workspace_limit = mib_option("DAT2 option", name, value, MAX_WORKSPACE_MIB)?;
                }
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Unknown DAT2 option: {name} (expected workspace_mib)"
                    )));
                }
            }
        }
        let primary = PrimaryContext::retain(options.device_id)?;
        let ctx = primary.context;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::DAT2);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; KERNELS];
        for (i, name) in KERNEL_NAMES.iter().enumerate() {
            functions[i] = module.function(name)?;
        }
        for idx in [
            K::GateFloat as usize,
            K::SpatialHalf as usize,
            K::SpatialHalfShifted as usize,
            K::SpatialFp16 as usize,
            K::SpatialFp16Shifted as usize,
            K::SpatialF32 as usize,
            K::SpatialF32Shifted as usize,
        ] {
            let bytes = match idx {
                x if x == K::GateFloat as usize => GATE_FLOAT_SMEM,
                x if x == K::SpatialF32 as usize || x == K::SpatialF32Shifted as usize => {
                    SPATIAL_F32_SMEM
                }
                _ => SPATIAL_HALF_SMEM,
            };
            set_func_max_dynamic_shared_size(functions[idx], bytes)?;
            set_func_max_shared_carveout(functions[idx])?;
        }

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let timing = [
            CudaEvent::new(primary.context, false)?,
            CudaEvent::new(primary.context, false)?,
        ];
        let cudnn_shared = CudnnHandleGuard::create()?;
        let blas = CublasLtHandleGuard::create()?;

        let mut host = vec![0u8; layout.bytes];
        for (src, dst) in packed.tensors.iter().zip(&layout.tensors) {
            let from = &data[src.offset..src.offset + src.floats * 4];
            if dst.half {
                let to = &mut host[dst.offset..dst.offset + dst.floats * 2];
                for (h, f) in to
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(from.as_chunks::<4>().0)
                {
                    *h = float_to_half(f32::from_le_bytes(*f)).to_le_bytes();
                }
            } else {
                host[dst.offset..dst.offset + from.len()].copy_from_slice(from);
            }
        }
        let weights =
            DeviceBuffer::alloc(primary.context, primary.device, host.len(), "DAT2 weights")?;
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
                ModelFamily::DAT2.id(),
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
            layout,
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
            shape: Dat2Shape::default(),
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
            plan_cache: CudaPlanCache::new(ModelFamily::DAT2.id(), PLAN_SCHEMA, true),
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

    pub(super) fn kernel(&self, k: K) -> CUfunction {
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
        self.plan_cache = CudaPlanCache::new(ModelFamily::DAT2.id(), PLAN_SCHEMA, true);
        let ctx = self.shared.primary.context;
        self.scratch = DeviceBuffer::empty(ctx);
        self.arena = DeviceBuffer::empty(ctx).into();
        self.buffers = Buffers::default();
        self.activation_bytes = 0;
        self.workspace_bytes = 0;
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

    fn prepare(&mut self, shape: Dat2Shape) -> Result<()> {
        if self.shape == shape {
            return Ok(());
        }
        let t0 = Instant::now();
        self.release_shape();
        self.shape = shape;
        self.buffers = Buffers::new(shape, self.precision());
        self.activation_bytes = self.buffers.bytes;
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;
        let stream = self.stream.raw();
        self.arena =
            self.shared
                .activations
                .alloc(ctx, dev, 0, self.buffers.bytes, "DAT2 arena")?;
        self.device_used[0] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        self.load_plan_cache();
        // Tuning runs convolutions into the arena, so it must be ordered with `stream`.
        self.bind_stream(stream)?;
        let (n, h, w) = (shape.n, shape.h, shape.w);
        let strip_h = shape.strip_rows().1 as i32;
        let pad = PAD as i32;
        let b = self.buffers;
        let l = &self.layout;
        let convs = [
            ([n, h, w, 8, pad], b.in_packed, b.fea, l.conv_first_w),
            (
                [n, h, w, pad, pad],
                b.conv_in,
                b.conv_out,
                l.groups[0].conv_w,
            ),
            ([n, h, w, pad, 64], b.conv_in, b.conv_out, l.before_up_w),
            ([n, h, w, 64, 256], b.conv_out, b.up0_out, l.up0_w),
            ([1, strip_h, 2 * w, 64, 256], b.up_in, b.up_big, l.up1_w),
            (
                [1, 2 * strip_h, 4 * w, 64, 8],
                b.up_out,
                b.up_last,
                l.last_w,
            ),
        ];
        for (key, input, output, weight) in convs {
            self.make_conv_plan(
                key,
                self.arena_ptr(input),
                self.arena_ptr(output),
                self.weight(weight),
            )?;
        }
        if self.fp32 {
            let tokens = shape.tokens();
            let n_i32 = i32::try_from(tokens)
                .map_err(|_| InferError::InvalidArgument("DAT2 token count is too large".into()))?;
            self.make_gemm_plan(576, n_i32)?;
            self.make_gemm_plan(384, n_i32)?;
            self.make_gemm_plan(192, n_i32)?;
        }
        self.stream.synchronize()?;
        self.device_used[1] = device_used_bytes()?;
        let ws = self.workspace_bytes;
        self.scratch = DeviceBuffer::empty(ctx);
        if ws > 0 && !self.scratch.ensure_scratch(stream, ws)? {
            return Err(InferError::Cuda(
                pemulih_gambar_cuda::CudaError::OutOfMemory {
                    operation: "DAT2 workspace",
                },
            ));
        }
        let plan_key = self.plan_key;
        self.plan_cache.save(&plan_key);
        self.setup_ms[1] = t1.elapsed().as_secs_f64() * 1000.0;

        if self.graph {
            let t2 = Instant::now();
            let (st_in, st_out) = (self.stage_in(), self.stage_out());
            let in_bytes = shape.tokens() * 3 * self.io_elem();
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
            let in_bytes = self.shape.tokens() * 3 * self.io_elem();
            let out_bytes = in_bytes * 16;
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
impl Drop for Dat2Session {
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
impl KernelSession for Dat2Session {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "dat2",
            scale: 4,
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
        let s = Dat2Shape::from_shape(request)?;
        let elem = if self.fp16 { 2 } else { 4 };
        let mut io = self.tensors();
        io.input.shape = request;
        io.input.bytes = (s.tokens() * 3 * elem) as u64;
        io.output.shape = Shape::nchw(s.n as u32, 3, (s.h * 4) as u32, (s.w * 4) as u32);
        io.output.bytes = (s.tokens() * 16 * 3 * elem) as u64;
        Ok(io)
    }

    fn estimate_memory(&self, request: Shape) -> Result<MemoryInfo> {
        let shape = Dat2Shape::from_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let buffers = Buffers::new(shape, self.precision());
        Ok(MemoryInfo {
            buffer_bytes: [
                self.layout.bytes as u64,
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
        let shape = Dat2Shape::from_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(shape)
    }

    fn run_host(&mut self, request: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let shape = Dat2Shape::from_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(shape)?;
        self.wait()?;
        let in_bytes = shape.tokens() * 3 * self.io_elem();
        let out_bytes = in_bytes * 16;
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
        let shape = Dat2Shape::from_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(shape)?;
        self.bind_stream(stream)?;
        let res = self.execute(input, output, stream);
        drain_on_failure(res, stream, &mut self.pending, &mut self.warnings)
    }

    fn device_io(&self, request: Shape) -> Result<Option<(u64, u64)>> {
        let shape = Dat2Shape::from_shape(request)?;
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
            buffer_bytes: [self.layout.bytes as u64, 0, 0, 0],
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
            layout: self.layout.clone(),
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
            shape: Dat2Shape::default(),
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
            plan_cache: CudaPlanCache::new(ModelFamily::DAT2.id(), PLAN_SCHEMA, true),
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
    use std::path::Path;

    const SIDE: usize = 256;

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn open(precision: Precision, enable_cuda_graph: bool) -> Result<Dat2Session> {
        let package = ModelPackage::open(root().join("output/native/illustjanai_dat2_4x.ummodel"))?;
        Dat2Session::open(
            &package,
            &SessionOptions {
                precision,
                cache_dir: Some(root().join("output/dat2-cache")),
                enable_cuda_graph,
                ..Default::default()
            },
        )
    }

    /// Smooth gradients with hard edges, batch `n`, values in 0..1.
    fn pattern(n: usize, h: usize, w: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n * 3 * h * w);
        for b in 0..n {
            for c in 0..3 {
                for y in 0..h {
                    for x in 0..w {
                        let wave =
                            ((x * (c + 1) + b * 17) as f32 * 0.05).sin() * (y as f32 * 0.07).cos();
                        let edge = if (x / 24 + y / 40 + b) % 2 == 0 {
                            0.2
                        } else {
                            0.0
                        };
                        out.push(0.4 + 0.3 * wave + edge);
                    }
                }
            }
        }
        out
    }

    fn run(precision: Precision, shape: (usize, usize, usize)) -> Result<Vec<f32>> {
        let (n, h, w) = shape;
        let input = pattern(n, h, w);
        let mut session = open(precision, true)?;
        let request = Shape::nchw(n as u32, 3, h as u32, w as u32);
        let half = precision == Precision::Fp16;
        let bytes: Vec<u8> = if half {
            input
                .iter()
                .flat_map(|&v| float_to_half(v).to_le_bytes())
                .collect()
        } else {
            input.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let mut out = vec![0u8; bytes.len() * 16];
        session.run_host(request, &bytes, &mut out)?;
        Ok(if half {
            out.as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect()
        } else {
            out.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        })
    }

    /// Non-multiple-of-window sizes and batch 2 exercise padding and halos.
    #[test]
    #[ignore = "needs a CUDA GPU and the exported DAT2 package"]
    fn dat2_precision_parity() -> Result<()> {
        for shape in [
            (1, 64, 64),
            (2, 5, 9),
            (1, 45, 83),
            (2, 32, 40),
            (1, SIDE, SIDE),
        ] {
            let reference = run(Precision::Fp32, shape)?;
            for (precision, floor) in [(Precision::Mixed, 60.0), (Precision::Fp16, 48.0)] {
                let got = run(precision, shape)?;
                let mse = got
                    .iter()
                    .zip(&reference)
                    .map(|(a, b)| f64::from(a - b).powi(2))
                    .sum::<f64>()
                    / got.len() as f64;
                let psnr = -10.0 * mse.log10();
                println!("PARITY {shape:?} {precision:?}: {psnr:.2} dB");
                assert!(psnr > floor, "{shape:?} {precision:?}: {psnr:.2} dB");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "needs a CUDA GPU and the exported DAT2 package"]
    fn profile_dat2_stages() -> Result<()> {
        for precision in [Precision::Fp16, Precision::Mixed] {
            let mut session = open(precision, true)?;
            let shape = Dat2Shape {
                n: 1,
                h: SIDE as i32,
                w: SIDE as i32,
            };
            let primary_scope = Arc::clone(&session.shared);
            let _scope = primary_scope.primary.scope()?;
            session.prepare(shape)?;
            let stream = session.stream.raw();
            session.bind_stream(stream)?;
            let (input, output) = (session.stage_in(), session.stage_out());

            let mut graph_ms = Vec::new();
            for _ in 0..12 {
                session.timing[0].record(stream)?;
                if let Some(exec) = &session.executable {
                    exec.launch(stream)?;
                }
                session.timing[1].record(stream)?;
                session.timing[1].synchronize()?;
                graph_ms.push(session.timing[1].elapsed_ms_since(&session.timing[0])?);
            }
            graph_ms.sort_by(f32::total_cmp);

            const RUNS: usize = 4;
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
                graph_ms[6],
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
