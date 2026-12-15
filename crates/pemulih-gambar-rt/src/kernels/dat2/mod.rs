//! DAT2 kernel session.

mod forward;
mod layout;
mod plan;

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    Digest, ModelFamily, ModelInfo, ModelPackage, Precision, Shape, TilingConstraints,
};
use pemulih_gambar_cuda::kernels::kernel_images;
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUfunction, CUstream};
use pemulih_gambar_cuda::{
    CublasLtGemmPlan, CublasLtHandleGuard, CudaEvent, CudaGraphExec, CudaModule, CudaPlanCache,
    CudaStream, CudnnBackendPlan, CudnnDescriptor, CudnnHandleGuard, DeviceBuffer, PlanCacheStatus,
    PlanKeyBuilder, PlanShape, PrimaryContext, cudnn_set_stream, device_used_bytes,
    device_vram_info, float_to_half, set_func_max_dynamic_shared_size,
    set_func_max_shared_carveout,
};

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::{drain_on_failure, mib_option};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use layout::{NetworkLayout, PAD};

const DEFAULT_WORKSPACE_MIB: u64 = 512;
const MAX_WORKSPACE_MIB: u64 = 4096;
const PLAN_SCHEMA: u32 = 2;

const GATE_FLOAT_SMEM: usize = 100 * 192 * 4;
const SPATIAL_HALF_SMEM: usize = 2 * 256 * 32 * 2 + 945 * 4 + 256;
const SPATIAL_F32_SMEM: usize = 2 * 256 * 32 * 4 + 945 * 4 + 256;

/// Token ranges per channel Gram, `CA_SPLITS` in `kernels.cu`.
const GRAM_SPLITS: u32 = 32;

const KERNELS: usize = 50;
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
];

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
}

struct SharedResources {
    primary: PrimaryContext,
    _module: CudaModule,
    functions: [CUfunction; KERNELS],
    _weights32: DeviceBuffer,
    _half_weights: Option<DeviceBuffer>,
    cudnn_shared: Option<CudnnHandleGuard>,
}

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
    pub const fn area(self) -> usize {
        (self.h as usize) * (self.w as usize)
    }
    pub const fn tokens(self) -> usize {
        (self.n as usize) * self.area()
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Buffers {
    pub in_packed: usize,
    pub fea: usize,
    pub x: usize,
    pub res: usize,
    pub qkv: usize,
    pub att: usize,
    pub cv: usize,
    pub hidden: usize,
    pub a: usize,
    pub up_big: usize,
    pub up_out: usize,
    pub sums: usize,
    pub cmap: usize,
    pub gram: usize,
    pub attn_mat: usize,
    pub bytes: usize,
}

impl Buffers {
    pub fn new(shape: Dat2Shape, elem: usize, fp32: bool) -> Self {
        let tokens = shape.tokens();
        let n = shape.n as usize;
        let mut bytes = 0usize;
        let mut take = |count: usize| {
            let start = bytes;
            bytes = (start + count).next_multiple_of(256);
            start
        };
        // Bytes missing at `end` for a region of `count` bytes from `start`.
        let pad_to = |end: usize, start: usize, count: usize| (start + count).saturating_sub(end);
        let in_packed = take(tokens * 8 * elem);
        // `up_big` is written by the last upsampler convolution, when only its
        // input in `qkv` is live, so it shares the residual-stream buffers.
        let x = take(tokens * 192 * 4);
        let res = take(tokens * 192 * 4);
        let fea = take(tokens * 192 * elem);
        let cv = take(tokens * 192 * elem);
        let up_big = x;
        let end = take(0);
        take(pad_to(end, up_big, tokens * 1024 * elem));
        let att = take(tokens * 192 * elem);
        // `up_out` is shuffled from `up_big` once `qkv` and `hidden` are dead.
        let qkv = take(tokens * 576 * elem);
        let hidden = take(tokens * 384 * elem);
        let a = if fp32 { take(tokens * 192 * 4) } else { 0 };
        let up_out = qkv;
        let end = take(0);
        take(pad_to(end, up_out, tokens * 1024 * elem));
        let sums = take(n * 192 * 4);
        let cmap = take(n * 192 * 4);
        let gram = take(n * 6 * GRAM_SPLITS as usize * 960 * 4);
        let attn_mat = take(n * 5400 * 4);
        Self {
            in_packed,
            fea,
            x,
            res,
            qkv,
            att,
            cv,
            hidden,
            a,
            up_big,
            up_out,
            sums,
            cmap,
            gram,
            attn_mat,
            bytes,
        }
    }
}

pub struct Dat2Session {
    shared: Arc<SharedResources>,
    layout: NetworkLayout,
    weights32: CUdeviceptr,
    half: CUdeviceptr,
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
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    scratch: DeviceBuffer,
    arena: DeviceBuffer,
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
        let layout = NetworkLayout::build()?;
        let data = package.section(3);
        if data.len() != layout.bytes {
            return Err(InferError::InvalidArgument(
                "Invalid DAT2 weight layout".into(),
            ));
        }
        let fp32 = options.precision == Precision::Fp32;
        let fp16 = options.precision == Precision::Fp16;
        let elem = if fp32 { 4 } else { 2 };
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
        let _ = elem;

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let timing = [
            CudaEvent::new(primary.context, false)?,
            CudaEvent::new(primary.context, false)?,
        ];
        let cudnn_shared = CudnnHandleGuard::create()?;
        let blas = CublasLtHandleGuard::create()?;

        let weights32 = DeviceBuffer::alloc(
            primary.context,
            primary.device,
            data.len(),
            "DAT2 FP32 weights",
        )?;
        weights32.upload(data)?;
        let half_weights = if fp32 {
            None
        } else {
            let mut packed = vec![0u8; data.len() / 2];
            for &(off, floats) in &layout.half_tensors() {
                let src = &data[off..off + floats * 4];
                let dst = &mut packed[off / 2..off / 2 + floats * 2];
                for i in 0..floats {
                    let value = f32::from_le_bytes([
                        src[i * 4],
                        src[i * 4 + 1],
                        src[i * 4 + 2],
                        src[i * 4 + 3],
                    ]);
                    let bits = float_to_half(value).to_le_bytes();
                    dst[i * 2..i * 2 + 2].copy_from_slice(&bits);
                }
            }
            let buf = DeviceBuffer::alloc(
                primary.context,
                primary.device,
                packed.len(),
                "DAT2 FP16 weights",
            )?;
            buf.upload(&packed)?;
            Some(buf)
        };
        let weights_ptr = weights32.as_ptr();
        let half_ptr = half_weights.as_ref().map_or(0, DeviceBuffer::as_ptr);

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
                _module: module,
                functions,
                _weights32: weights32,
                _half_weights: half_weights,
                cudnn_shared: Some(cudnn_shared),
            }),
            layout,
            weights32: weights_ptr,
            half: half_ptr,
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
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            arena: DeviceBuffer::empty(ctx),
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

    pub(super) fn weight32(&self, offset: usize) -> CUdeviceptr {
        self.weights32 + offset as u64
    }

    pub(super) fn weight_half(&self, offset: usize) -> CUdeviceptr {
        self.half + (offset / 2) as u64
    }

    pub(super) fn conv_weight(&self, offset: usize) -> CUdeviceptr {
        if self.fp32 {
            self.weight32(offset)
        } else {
            self.weight_half(offset)
        }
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
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.scratch = DeviceBuffer::empty(ctx);
        self.arena = DeviceBuffer::empty(ctx);
        self.buffers = Buffers::default();
        self.activation_bytes = 0;
        self.workspace_bytes = 0;
    }

    fn ensure_staging(&mut self) -> Result<()> {
        let elem = if self.fp16 { 2 } else { 4 };
        let in_bytes = self.shape.tokens() * 3 * elem;
        let out_bytes = in_bytes * 16;
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;
        if self.stage_in.is_empty() {
            self.stage_in = DeviceBuffer::alloc(ctx, dev, in_bytes, "DAT2 input")?;
        }
        if self.stage_out.is_empty() {
            self.stage_out = DeviceBuffer::alloc(ctx, dev, out_bytes, "DAT2 output")?;
        }
        Ok(())
    }

    fn prepare(&mut self, shape: Dat2Shape) -> Result<()> {
        if self.shape == shape {
            return Ok(());
        }
        let t0 = Instant::now();
        self.release_shape();
        self.shape = shape;
        let elem = if self.fp32 { 4 } else { 2 };
        self.buffers = Buffers::new(shape, elem, self.fp32);
        self.activation_bytes = self.buffers.bytes;
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;
        let stream = self.stream.raw();
        self.arena = DeviceBuffer::alloc(ctx, dev, self.buffers.bytes, "DAT2 arena")?;
        self.device_used[0] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        self.load_plan_cache();
        // Tuning runs convolutions into the arena, so it must be ordered with `stream`.
        self.bind_stream(stream)?;
        let (h, w) = (shape.h, shape.w);
        let c_first = self.buffers.in_packed;
        let fea = self.buffers.fea;
        let cv = self.buffers.cv;
        let att = self.buffers.att;
        let hidden = self.buffers.hidden;
        let qkv = self.buffers.qkv;
        let up_big = self.buffers.up_big;
        let up_out = self.buffers.up_out;

        let wf = self.conv_weight(self.layout.conv_first_w);
        self.make_conv_plan(
            (h, w, 8, PAD),
            self.arena_ptr(c_first),
            self.arena_ptr(fea),
            wf,
        )?;
        let wg = self.conv_weight(self.layout.groups[0].conv_w);
        self.make_conv_plan(
            (h, w, PAD, PAD),
            self.arena_ptr(cv),
            self.arena_ptr(att),
            wg,
        )?;
        let wbu = self.conv_weight(self.layout.before_up_w);
        self.make_conv_plan(
            (h, w, PAD, 64),
            self.arena_ptr(cv),
            self.arena_ptr(att),
            wbu,
        )?;
        let wu0 = self.conv_weight(self.layout.up0_w);
        self.make_conv_plan(
            (h, w, 64, 256),
            self.arena_ptr(att),
            self.arena_ptr(hidden),
            wu0,
        )?;
        let wu1 = self.conv_weight(self.layout.up1_w);
        self.make_conv_plan(
            (2 * h, 2 * w, 64, 256),
            self.arena_ptr(qkv),
            self.arena_ptr(up_big),
            wu1,
        )?;
        let wl = self.conv_weight(self.layout.last_w);
        self.make_conv_plan(
            (4 * h, 4 * w, 64, 8),
            self.arena_ptr(up_out),
            self.arena_ptr(att),
            wl,
        )?;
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
            self.ensure_staging()?;
            let st_in = self.stage_in.as_ptr();
            let st_out = self.stage_out.as_ptr();
            let in_bytes = shape.tokens() * 3 * if self.fp16 { 2 } else { 4 };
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
            let elem = if self.fp16 { 2 } else { 4 };
            let in_bytes = self.shape.tokens() * 3 * elem;
            let out_bytes = in_bytes * 16;
            if input != self.stage_in.as_ptr() {
                pemulih_gambar_cuda::memcpy_d_to_d_async(
                    self.stage_in.as_ptr(),
                    input,
                    in_bytes,
                    stream,
                )?;
            }
            exec.launch(stream)?;
            if output != self.stage_out.as_ptr() {
                pemulih_gambar_cuda::memcpy_d_to_d_async(
                    output,
                    self.stage_out.as_ptr(),
                    out_bytes,
                    stream,
                )?;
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
        let elem = if self.fp32 { 4 } else { 2 };
        let buffers = Buffers::new(shape, elem, self.fp32);
        Ok(MemoryInfo {
            buffer_bytes: [
                self.layout.bytes as u64,
                buffers.bytes as u64,
                if self.shape == shape {
                    self.workspace_bytes as u64
                } else {
                    self.workspace_limit
                },
                if self.graph {
                    (shape.tokens() * 3 * elem + shape.tokens() * 48 * elem) as u64
                } else {
                    0
                },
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
        self.ensure_staging()?;
        let elem = if self.fp16 { 2 } else { 4 };
        let in_bytes = shape.tokens() * 3 * elem;
        let out_bytes = in_bytes * 16;
        let stream = self.stream.raw();
        self.stage_in.upload_async(&input[..in_bytes], stream)?;
        self.execute(self.stage_in.as_ptr(), self.stage_out.as_ptr(), stream)
            .inspect_err(|_| {
                let _ = self.stream.synchronize();
            })?;
        self.stage_out
            .download_async(&mut output[..out_bytes], stream)?;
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
            info.buffer_bytes[3] = if self.stage_in.as_ptr() != 0 {
                (self.shape.tokens() * 3 * if self.fp16 { 2 } else { 4 } * 17) as u64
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
}

#[cfg(test)]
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
        for shape in [(1, 64, 64), (1, 45, 83), (2, 32, 40), (1, SIDE, SIDE)] {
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
            let (input, output) = (session.stage_in.as_ptr(), session.stage_out.as_ptr());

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
