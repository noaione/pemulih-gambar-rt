//! ESRGAN (RRDBNet) kernel session: shared CUDA resources, session lifecycle, and `KernelSession`.

#[cfg(feature = "cuda")]
mod forward;
#[cfg(feature = "cuda")]
mod forward_fp32;
#[cfg(feature = "hip")]
pub(super) mod hip;
#[cfg(feature = "cuda")]
mod memory;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(super) mod metal;
mod network;
#[cfg(feature = "cuda")]
mod plan;
#[cfg(feature = "vulkan")]
pub(super) mod vulkan;
mod weights;

#[cfg(feature = "cuda")]
use crate::error::{InferError, Result};
#[cfg(feature = "cuda")]
use crate::kernel::KernelSession;
#[cfg(feature = "cuda")]
use crate::kernels::{drain_on_failure, mib_option};
#[cfg(feature = "cuda")]
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
#[cfg(feature = "cuda")]
use memory::RdbPath;
#[cfg(feature = "cuda")]
use network::{Architecture, EsrganShape, Network, parse_architecture};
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
use pemulih_gambar_cuda::{
    CudaEvent, CudaGraphExec, CudaModule, CudaPlanCache, CudaStream, CudnnBackendPlan,
    CudnnDescriptor, CudnnHandleGuard, DeviceBuffer, PlanCacheStatus, PlanKeyBuilder, PlanShape,
    PrimaryContext, SharedBuffers, cudnn_set_stream, device_vram_info,
};
#[cfg(feature = "cuda")]
use std::collections::{BTreeMap, HashMap};
#[cfg(feature = "cuda")]
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::sync::Arc;
#[cfg(feature = "cuda")]
use weights::pack_half_weights;

#[cfg(feature = "cuda")]
const RGB_OUT_LANES_I32: i32 = 8;
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
const THREADS: i32 = 256;
#[cfg(feature = "cuda")]
const DEFAULT_WORKSPACE_MIB: u64 = 512;
#[cfg(feature = "cuda")]
const MAX_WORKSPACE_MIB: u64 = 4096;
#[cfg(feature = "cuda")]
const PLAN_SCHEMA: u32 = 7;

const fn lanes(count: usize) -> usize {
    (count + 7) & !7
}

#[cfg(feature = "cuda")]
const fn lanes_i32(count: i32) -> i32 {
    (count + 7) & !7
}

#[cfg(feature = "cuda")]
fn saturating_i64(bytes: usize) -> i64 {
    i64::try_from(bytes).unwrap_or(i64::MAX)
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum KernelFn {
    FillNoiseF16 = 0,
    FillNoiseF32 = 1,
    PackUnshuffleNhwcF16 = 2,
    PackUnshuffleNhwcF32 = 3,
    PackUnshuffleNchwF32 = 4,
    AddBiasNhwc = 5,
    AddBiasNchwF32 = 6,
    BiasLeakyReluNhwc = 7,
    BiasLeakyReluNchwF32 = 8,
    CopyStridedNhwc = 9,
    RdbResidualNhwc = 10,
    RrdbResidualNhwc = 11,
    RdbResidualNchwF32 = 12,
    RrdbResidualNchwF32 = 13,
    BodyShortcutNhwc = 14,
    BodyShortcutNchwF32 = 15,
    Nearest2xNhwc = 16,
    Nearest2xNchwF32 = 17,
    UnpackRgbNhwcF16 = 18,
    UnpackRgbNhwcF32 = 19,
    CropNchwF32 = 20,
    WinogradF2x2Leaky32 = 21,
    WinogradF2x2RdbRes64 = 22,
    WinogradF2x2RrdbRes64 = 23,
    WinogradF2x2Body64 = 24,
    WinogradF2x2Leaky64 = 25,
    WinogradF2x2Upconv64 = 26,
    UpconvNearest2xLeakyF16 = 27,
    HrConv1UnpackF16 = 28,
    HrConv1UnpackF32 = 29,
    Direct3x3StridedXyF32 = 30,
    Direct3x3StridedXyF16 = 31,
    Conv64ResF32 = 32,
    Conv64ResF16 = 33,
}

#[cfg(feature = "cuda")]
const KERNEL_NAMES: [&str; 34] = [
    "fill_noise_f16",
    "fill_noise_f32",
    "pack_unshuffle_nhwc_f16",
    "pack_unshuffle_nhwc_f32",
    "pack_unshuffle_nchw_f32",
    "add_bias_nhwc",
    "add_bias_nchw_f32",
    "bias_leakyrelu_nhwc",
    "bias_leakyrelu_nchw_f32",
    "copy_strided_nhwc",
    "rdb_residual_nhwc",
    "rrdb_residual_nhwc",
    "rdb_residual_nchw_f32",
    "rrdb_residual_nchw_f32",
    "body_shortcut_nhwc",
    "body_shortcut_nchw_f32",
    "nearest2x_nhwc",
    "nearest2x_nchw_f32",
    "unpack_rgb_nhwc_f16",
    "unpack_rgb_nhwc_f32",
    "crop_nchw_f32",
    "winograd_f2x2_leaky_32",
    "winograd_f2x2_rdb_res_64",
    "winograd_f2x2_rrdb_res_64",
    "winograd_f2x2_body_64",
    "winograd_f2x2_leaky_64",
    "winograd_f2x2_upconv_64",
    "upconv_nearest2x_leaky_f16",
    "hr_conv1_unpack_f16",
    "hr_conv1_unpack_f32",
    "direct_3x3_strided_xy_leaky_f32",
    "direct_3x3_strided_xy_leaky_f16",
    "conv64_res_f32",
    "conv64_res_f16",
];

#[cfg(feature = "cuda")]
struct SharedResources {
    primary: PrimaryContext,
    activations: SharedBuffers,
    _module: CudaModule,
    functions: [CUfunction; 34],
    _weights: DeviceBuffer,
    cudnn_shared: Option<CudnnHandleGuard>,
}

#[cfg(feature = "cuda")]
unsafe impl Sync for SharedResources {}

#[cfg(feature = "cuda")]
pub struct EsrganSession {
    shared: Arc<SharedResources>,
    weights: CUdeviceptr,
    cudnn_owned: Option<CudnnHandleGuard>,
    stream: CudaStream,
    complete: CudaEvent,
    timing: [CudaEvent; 2],
    arch: Architecture,
    device_model: Network,
    fp16: bool,
    fp32: bool,
    graph: bool,
    pending: bool,
    rdb_mode: i64,
    winograd_opt: i64,
    tail_opt: i64,
    direct_rdb_opt: i64,
    direct_c5_opt: i64,
    rdb_path: RdbPath,
    tail_fused: Vec<bool>,
    workspace_limit: u64,
    executable: Option<CudaGraphExec>,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    scratch: DeviceBuffer,
    arena: Arc<DeviceBuffer>,
    rgb_buf: CUdeviceptr,
    fea_buf: CUdeviceptr,
    rrdb_buf: CUdeviceptr,
    cat_buf: CUdeviceptr,
    /// First of the four growth groups: inside `cat_buf`, or shared planes with direct conv5.
    growth_buf: CUdeviceptr,
    conv5_buf: CUdeviceptr,
    tmp_gc_buf: CUdeviceptr,
    packed_in_buf: CUdeviceptr,
    tail_a: CUdeviceptr,
    tail_b: CUdeviceptr,
    /// Body rows per tail pass; the whole body unless the fused tail runs in strips.
    tail_window: i32,
    shape: EsrganShape,
    activation_bytes: usize,
    workspace_bytes: usize,
    peak_workspace_bytes: usize,
    timed_plans: i32,
    fp16_fallback_plans: i32,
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
impl EsrganSession {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 {
            return Err(InferError::InvalidArgument(
                "Unsupported ESRGAN model payload version".into(),
            ));
        }
        let arch = parse_architecture(package.section(1))?;
        if package.section(4).len() != 32 {
            return Err(InferError::InvalidArgument(
                "Invalid ESRGAN metadata".into(),
            ));
        }
        let model = Network::build(arch, false, false, false, false, false);
        let data = package.section(3);
        if !package.section(2).is_empty() || data.len() != model.bytes {
            return Err(InferError::InvalidArgument(
                "Invalid ESRGAN weight layout".into(),
            ));
        }
        let fp32 = options.precision == Precision::Fp32;
        let fp16 = options.precision == Precision::Fp16;

        let mut workspace_limit = DEFAULT_WORKSPACE_MIB << 20;
        let mut rdb_mode = 0i64;
        let mut winograd_opt = 0i64;
        let mut tail_opt = 1i64;
        // Trunk accumulation: 2 is FP16, 1 is FP32. `mixed` means FP32, as in the other families.
        let trunk_accumulation = if fp16 { 2i64 } else { 1 };
        let mut direct_rdb_opt = trunk_accumulation;
        let mut direct_c5_opt = trunk_accumulation;
        for (name, &value) in &options.kernel_options {
            match name.as_str() {
                "workspace_mib" => {
                    workspace_limit = mib_option("ESRGAN option", name, value, MAX_WORKSPACE_MIB)?;
                }
                "rdb_mode" => {
                    if !(0..=2).contains(&value) {
                        return Err(InferError::InvalidArgument(
                            "ESRGAN option rdb_mode must be 0, 1, or 2".into(),
                        ));
                    }
                    rdb_mode = value;
                }
                "winograd" => {
                    if !(0..=1).contains(&value) {
                        return Err(InferError::InvalidArgument(
                            "ESRGAN option winograd must be 0 or 1".into(),
                        ));
                    }
                    winograd_opt = value;
                }
                "fast_tail" => {
                    if !(0..=1).contains(&value) {
                        return Err(InferError::InvalidArgument(
                            "ESRGAN option fast_tail must be 0 or 1".into(),
                        ));
                    }
                    tail_opt = value;
                }
                "direct_rdb" => {
                    if !(0..=2).contains(&value) {
                        return Err(InferError::InvalidArgument(
                            "ESRGAN option direct_rdb must be 0, 1, or 2".into(),
                        ));
                    }
                    direct_rdb_opt = value;
                }
                "direct_c5" => {
                    if !(0..=2).contains(&value) {
                        return Err(InferError::InvalidArgument(
                            "ESRGAN option direct_c5 must be 0, 1, or 2".into(),
                        ));
                    }
                    direct_c5_opt = value;
                }
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Unknown ESRGAN option: {name} (expected workspace_mib, rdb_mode, winograd, fast_tail, direct_rdb, or direct_c5)"
                    )));
                }
            }
        }

        let with_winograd = fp16
            && winograd_opt != 0
            && rdb_mode == 0
            && arch.num_filters == 64
            && arch.growth_channels == 32;
        let with_direct_rdb = !fp32
            && !with_winograd
            && direct_rdb_opt != 0
            && rdb_mode == 0
            && arch.num_filters == 64
            && arch.growth_channels == 32;
        let with_direct_c5 = with_direct_rdb && direct_c5_opt != 0;
        let with_fast_tail = !fp32 && !with_winograd && tail_opt != 0 && arch.num_filters == 64;
        let device_model = Network::build(
            arch,
            !fp32,
            with_winograd,
            with_direct_rdb,
            with_direct_c5,
            with_fast_tail,
        );
        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::ESRGAN);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; 34];
        for (i, name) in KERNEL_NAMES.iter().enumerate() {
            functions[i] = module.function(name)?;
        }

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let timing = [
            CudaEvent::new(primary.context, false)?,
            CudaEvent::new(primary.context, false)?,
        ];
        let cudnn_shared = CudnnHandleGuard::create()?;

        let dev_weights = if fp32 {
            let buf = DeviceBuffer::alloc(
                primary.context,
                primary.device,
                data.len(),
                "ESRGAN FP32 weights",
            )?;
            buf.upload(data)?;
            buf
        } else {
            let packed = pack_half_weights(&model, &device_model, data)?;
            let buf = DeviceBuffer::alloc(
                primary.context,
                primary.device,
                packed.len(),
                "ESRGAN FP16 weights",
            )?;
            buf.upload(&packed)?;
            buf
        };
        let weights_ptr = dev_weights.as_ptr();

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
                ModelFamily::ESRGAN.id(),
                PLAN_SCHEMA,
                &package.digest,
                image,
                primary.device,
            ) {
                Ok(key) => (
                    key.u32(mode)
                        .u32(u32::try_from(rdb_mode).unwrap_or(0))
                        .u32(u32::try_from(winograd_opt).unwrap_or(1))
                        .u32(u32::try_from(tail_opt).unwrap_or(1))
                        .u32(u32::try_from(direct_rdb_opt).unwrap_or(0))
                        .u32(u32::try_from(direct_c5_opt).unwrap_or(0))
                        .u64(workspace_limit)
                        .finish(),
                    String::new(),
                ),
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
            _weights: dev_weights,
            cudnn_shared: Some(cudnn_shared),
        });

        Ok(Self {
            shared,
            weights: weights_ptr,
            cudnn_owned: None,
            stream,
            complete,
            timing,
            arch,
            device_model,
            fp16,
            fp32,
            graph: options.enable_cuda_graph,
            pending: false,
            rdb_mode,
            winograd_opt,
            tail_opt,
            direct_rdb_opt,
            direct_c5_opt,
            rdb_path: RdbPath::StridedXyFused,
            tail_fused: Vec::new(),
            workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            arena: DeviceBuffer::empty(ctx).into(),
            rgb_buf: 0,
            fea_buf: 0,
            rrdb_buf: 0,
            cat_buf: 0,
            growth_buf: 0,
            conv5_buf: 0,
            tmp_gc_buf: 0,
            packed_in_buf: 0,
            tail_a: 0,
            tail_b: 0,
            tail_window: 0,
            shape: EsrganShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            timed_plans: 0,
            fp16_fallback_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: options
                .cache_dir
                .clone()
                .filter(|p| !p.as_os_str().is_empty()),
            cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error,
            plan_cache: CudaPlanCache::new(ModelFamily::ESRGAN.id(), PLAN_SCHEMA, true),
            warnings: Vec::new(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        })
    }

    pub(super) const fn use_winograd(&self) -> bool {
        self.fp16
            && self.winograd_opt != 0
            && self.rdb_mode == 0
            && self.arch.num_filters == 64
            && self.arch.growth_channels == 32
    }

    pub(super) const fn use_fast_tail(&self) -> bool {
        !self.fp32 && !self.use_winograd() && self.tail_opt != 0 && self.arch.num_filters == 64
    }

    pub(super) const fn use_direct_rdb(&self) -> bool {
        !self.fp32
            && !self.use_winograd()
            && self.direct_rdb_opt != 0
            && self.rdb_mode == 0
            && self.arch.num_filters == 64
            && self.arch.growth_channels == 32
    }

    pub(super) const fn use_direct_c5(&self) -> bool {
        self.use_direct_rdb() && self.direct_c5_opt != 0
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

    fn round_trip(&mut self, input: &[u8], output: &mut [u8]) -> Result<()> {
        let stream = self.stream.raw();
        self.stage_in.upload_async(input, stream)?;
        self.execute(self.stage_in.as_ptr(), self.stage_out.as_ptr(), stream)?;
        self.stage_out.download_async(output, stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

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
impl Drop for EsrganSession {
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
impl KernelSession for EsrganSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "esrgan",
            scale: self.arch.scale_u32(),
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
        let concrete = self.arch.checked_shape(request)?;
        let s = self.arch.scale_u32();
        let mut io = self.tensors();
        io.input.shape = request;
        io.input.bytes = concrete.rgb_in_bytes(self.fp16) as u64;
        let [n, _, h, w] = request.dimensions;
        io.output.shape = Shape::nchw(n, 3, s * h, s * w);
        io.output.bytes = concrete.rgb_out_bytes(self.arch.scale, self.fp16) as u64;
        Ok(io)
    }

    fn estimate_memory(&self, request: Shape) -> Result<MemoryInfo> {
        let concrete = self.arch.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let act_bytes = self.arena_layout(concrete).bytes as u64;
        Ok(MemoryInfo {
            buffer_bytes: [
                self.device_model.bytes as u64,
                act_bytes,
                if self.shape == concrete {
                    self.workspace_bytes as u64
                } else {
                    self.workspace_limit
                },
                if self.graph {
                    (concrete.rgb_in_bytes(self.fp16)
                        + concrete.rgb_out_bytes(self.arch.scale, self.fp16))
                        as u64
                } else {
                    0
                },
            ],
            device_free: vram.free_bytes as u64,
            device_total: vram.total_bytes as u64,
        })
    }

    fn prepare_shape(&mut self, request: Shape) -> Result<()> {
        let concrete = self.arch.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)
    }

    fn run_host(&mut self, request: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let concrete = self.arch.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)?;
        self.wait()?;
        self.ensure_staging()?;
        let in_bytes = concrete.rgb_in_bytes(self.fp16);
        let out_bytes = concrete.rgb_out_bytes(self.arch.scale, self.fp16);
        self.round_trip(&input[..in_bytes], &mut output[..out_bytes])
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
        let concrete = self.arch.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)?;
        let res = self.enqueue_after_pending(input, output, stream);
        drain_on_failure(res, stream, &mut self.pending, &mut self.warnings)
    }

    fn device_io(&self, request: Shape) -> Result<Option<(u64, u64)>> {
        let shape = self.arch.checked_shape(request)?;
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
            info.prepared_input = Some(self.shape.nchw());
            info.buffer_bytes[1] = self.activation_bytes as u64;
            info.buffer_bytes[2] = self.workspace_bytes as u64;
            info.buffer_bytes[3] = if self.stage_in.as_ptr() != 0 {
                (self.shape.rgb_in_bytes(self.fp16)
                    + self.shape.rgb_out_bytes(self.arch.scale, self.fp16)) as u64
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
        let path_desc = if self.use_winograd() {
            "winograd F2x2+TC"
        } else {
            match self.rdb_path {
                RdbPath::StridedXyFused => "strided-xy fused",
                RdbPath::StridedXFused => "strided-x fused",
                RdbPath::StridedXUnfused => "strided-x unfused",
                RdbPath::PackedFused => "packed fused",
                RdbPath::PackedUnfused => "packed unfused",
            }
        };
        let base = if self.fp32 {
            "ESRGAN NCHW FP32"
        } else if self.fp16 {
            "ESRGAN NHWC FP16"
        } else {
            "ESRGAN NHWC mixed precision"
        };
        let msg = format!("{base} ({path_desc})");
        if self.warnings.is_empty() {
            msg
        } else {
            format!("{msg}; {}", self.warnings.join("; "))
        }
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        vec![
            ("timed_plans", i64::from(self.timed_plans)),
            ("plan_workspace_bytes", saturating_i64(self.workspace_bytes)),
            (
                "peak_plan_workspace_bytes",
                saturating_i64(self.peak_workspace_bytes),
            ),
            ("fp16_fallback_plans", i64::from(self.fp16_fallback_plans)),
            ("rdb_path", self.rdb_path as i64),
            ("winograd", i64::from(self.use_winograd())),
            ("fast_tail", i64::from(self.use_fast_tail())),
            (
                "direct_rdb",
                if self.use_direct_rdb() {
                    self.direct_rdb_opt
                } else {
                    0
                },
            ),
            (
                "direct_c5",
                if self.use_direct_c5() {
                    self.direct_c5_opt
                } else {
                    0
                },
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
            weights: self.weights,
            cudnn_owned: Some(cudnn_owned),
            stream,
            complete,
            timing,
            arch: self.arch,
            device_model: self.device_model.clone(),
            fp16: self.fp16,
            fp32: self.fp32,
            graph: self.graph,
            pending: false,
            rdb_mode: self.rdb_mode,
            winograd_opt: self.winograd_opt,
            tail_opt: self.tail_opt,
            direct_rdb_opt: self.direct_rdb_opt,
            direct_c5_opt: self.direct_c5_opt,
            rdb_path: self.rdb_path,
            tail_fused: Vec::new(),
            workspace_limit: self.workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            arena: DeviceBuffer::empty(ctx).into(),
            rgb_buf: 0,
            fea_buf: 0,
            rrdb_buf: 0,
            cat_buf: 0,
            growth_buf: 0,
            conv5_buf: 0,
            tmp_gc_buf: 0,
            packed_in_buf: 0,
            tail_a: 0,
            tail_b: 0,
            tail_window: 0,
            shape: EsrganShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            timed_plans: 0,
            fp16_fallback_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: self.cache_dir.clone(),
            cache_environment: self.cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error: self.cache_environment_error.clone(),
            plan_cache: CudaPlanCache::new(ModelFamily::ESRGAN.id(), PLAN_SCHEMA, true),
            warnings: self.warnings.clone(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        }))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::network::{TailStrip, tail_strips};
    use super::*;
    use std::path::Path;

    #[test]
    fn tail_strips_cover_every_row_with_halo() {
        assert_eq!(
            tail_strips(40, 40),
            [TailStrip {
                start: 0,
                from: 0,
                to: 40
            }]
        );
        for rows in 1..300 {
            for window in (5..=rows).chain([rows]) {
                let mut next = 0;
                for strip in tail_strips(rows, window) {
                    let end = strip.start + window;
                    assert_eq!(strip.from, next);
                    assert!(strip.to > strip.from && strip.start >= 0 && end <= rows);
                    assert!(strip.start == 0 || strip.from - strip.start >= 2);
                    assert!(end == rows || end - strip.to >= 2);
                    next = strip.to;
                }
                assert_eq!(next, rows);
            }
        }
    }

    fn time_op<F: FnMut(&mut EsrganSession) -> Result<()>>(
        sess: &mut EsrganSession,
        iters: usize,
        mut f: F,
    ) -> Result<f64> {
        let _scope = sess.shared.primary.scope()?;
        let stream = sess.stream.raw();
        sess.bind_stream(stream)?;
        f(sess)?;
        sess.timing[0].record(stream)?;
        for _ in 0..iters {
            f(sess)?;
        }
        sess.timing[1].record(stream)?;
        sess.timing[1].synchronize()?;
        Ok(f64::from(sess.timing[1].elapsed_ms_since(&sess.timing[0])?) / (iters as f64))
    }

    #[test]
    #[ignore]
    fn profile_esrgan_stages() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        // 1. Parity check: direct_rdb=1 (f32 acc), direct_rdb=2 (f16 acc) vs cuDNN vs FP32
        for (model_path, h, w, scale) in [
            (
                "output/native/mjn_2x_1300.ummodel",
                256usize,
                256usize,
                2usize,
            ),
            (
                "output/native/mjn_4x_1300.ummodel",
                240usize,
                224usize,
                4usize,
            ),
        ] {
            let pkg = ModelPackage::open(root.join(model_path))?;
            let mut inp_f32 = vec![0.0f32; 3 * h * w];
            let mut inp_f16 = vec![half::f16::ZERO; 3 * h * w];
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3 {
                        let idx = (c * h + y) * w + x;
                        let val = (((y * 2 + x + c * 40) % 256) as f32) / 255.0;
                        inp_f32[idx] = val;
                        inp_f16[idx] = half::f16::from_f32(val);
                    }
                }
            }
            let run_once = |prec: Precision, direct_rdb: i64, direct_c5: i64| -> Result<Vec<f32>> {
                let mut ko = BTreeMap::new();
                ko.insert("direct_rdb".to_string(), direct_rdb);
                ko.insert("direct_c5".to_string(), direct_c5);
                let opts = SessionOptions {
                    precision: prec,
                    cache_dir: Some(root.join("output/esrgan-cache/fp16")),
                    enable_cuda_graph: true,
                    kernel_options: ko,
                    ..Default::default()
                };
                let sess = EsrganSession::open(&pkg, &opts)?;
                println!(
                    "  run_once rdb={direct_rdb} c5={direct_c5} -> diag={:?}",
                    sess.diagnostics()
                );
                let mut sess_box: Box<dyn KernelSession> = Box::new(sess);
                let shape_in = Shape::nchw(1, 3, h as u32, w as u32);
                sess_box.prepare_shape(shape_in)?;
                let out_elems = 3 * (h * scale) * (w * scale);
                let is_f16 = prec == Precision::Fp16;
                let mut out_bytes = vec![0u8; out_elems * if is_f16 { 2 } else { 4 }];
                let in_bytes = if is_f16 {
                    unsafe {
                        std::slice::from_raw_parts(inp_f16.as_ptr().cast::<u8>(), inp_f16.len() * 2)
                    }
                } else {
                    unsafe {
                        std::slice::from_raw_parts(inp_f32.as_ptr().cast::<u8>(), inp_f32.len() * 4)
                    }
                };
                sess_box.run_host(shape_in, in_bytes, &mut out_bytes)?;
                if is_f16 {
                    let out_h: &[half::f16] = unsafe {
                        std::slice::from_raw_parts(
                            out_bytes.as_ptr().cast::<half::f16>(),
                            out_elems,
                        )
                    };
                    Ok(out_h.iter().map(|v| v.to_f32()).collect())
                } else {
                    let out_f: &[f32] = unsafe {
                        std::slice::from_raw_parts(out_bytes.as_ptr().cast::<f32>(), out_elems)
                    };
                    Ok(out_f.to_vec())
                }
            };
            let fp32_out = run_once(Precision::Fp32, 0, 0)?;
            let rdb2_c0 = run_once(Precision::Fp16, 2, 0)?;
            let rdb2_c1 = run_once(Precision::Fp16, 2, 1)?;
            let rdb2_c2 = run_once(Precision::Fp16, 2, 2)?;
            let psnr_vs = |a: &[f32], b: &[f32]| -> f64 {
                let mse = a
                    .iter()
                    .zip(b.iter())
                    .map(|(x, y)| {
                        let d = f64::from(x - y);
                        d * d
                    })
                    .sum::<f64>()
                    / (a.len() as f64);
                if mse.is_finite() && mse > 0.0 {
                    -10.0 * mse.log10()
                } else if mse == 0.0 {
                    f64::INFINITY
                } else {
                    0.0
                }
            };
            println!(
                "PARITY {model_path}: rdb2_c0={:.2}dB | rdb2_c5_f32={:.2}dB (vs_c0={:.2}dB) | rdb2_c5_f16={:.2}dB (vs_c0={:.2}dB) | maxdiff_c0_c2={:.6}",
                psnr_vs(&fp32_out, &rdb2_c0),
                psnr_vs(&fp32_out, &rdb2_c1),
                psnr_vs(&rdb2_c0, &rdb2_c1),
                psnr_vs(&fp32_out, &rdb2_c2),
                psnr_vs(&rdb2_c0, &rdb2_c2),
                rdb2_c0
                    .iter()
                    .zip(rdb2_c2.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max),
            );
        }

        // 2. Stage timing comparison: 8x16 direct_rdb=2 with direct_c5 = 0, 1, 2
        for (model_path, h, w) in [
            ("output/native/mjn_2x_1300.ummodel", 256, 256),
            ("output/native/mjn_4x_1300.ummodel", 240, 224),
        ] {
            let pkg = ModelPackage::open(root.join(model_path))?;
            for direct_c5 in [0i64, 1i64, 2i64] {
                let mut ko = BTreeMap::new();
                ko.insert("direct_rdb".to_string(), 2);
                ko.insert("direct_c5".to_string(), direct_c5);
                let opts = SessionOptions {
                    precision: Precision::Fp16,
                    cache_dir: Some(root.join("output/esrgan-cache/fp16")),
                    enable_cuda_graph: true,
                    kernel_options: ko,
                    ..Default::default()
                };
                let mut sess = EsrganSession::open(&pkg, &opts)?;
                let sf = sess.arch.shuffle_factor;
                let shape = EsrganShape {
                    n: 1,
                    h,
                    w,
                    hb: (h + sf - 1) / sf,
                    wb: (w + sf - 1) / sf,
                };
                {
                    let _scope = sess.shared.primary.scope()?;
                    sess.prepare(shape)?;
                }
                let iters = 60;
                let rdb = sess.device_model.blocks[0].rdbs[0];
                let mut c_ms = [0.0f64; 4];
                for (i, &c) in rdb.convs.iter().enumerate().take(4) {
                    c_ms[i] = time_op(&mut sess, iters, |s| {
                        s.launch_direct_rdb_conv(s.stream.raw(), s.cat_buf, c, i)
                    })?;
                }
                let c5 = rdb.convs[4];
                let c5_ms = if direct_c5 == 0 {
                    time_op(&mut sess, iters, |s| {
                        s.conv(
                            s.conv5_buf,
                            s.cat_buf,
                            shape.hb,
                            shape.wb,
                            c5,
                            plan::PlanKind::Unfused,
                            0,
                        )
                    })?
                } else {
                    time_op(&mut sess, iters, |s| {
                        s.launch_conv64_res(
                            s.stream.raw(),
                            s.cat_buf,
                            s.cat_buf,
                            s.fea_buf,
                            0,
                            c5,
                            true,
                            0.2,
                        )
                    })?
                };
                let graph_ms = time_op(&mut sess, 50, |s| {
                    if let Some(exec) = &s.executable {
                        exec.launch(s.stream.raw())?;
                    }
                    Ok(())
                })?;
                let c_sum = 69.0 * c_ms.iter().sum::<f64>();
                println!(
                    "BENCH {model_path} 8x16+c5={direct_c5}: graph={graph_ms:.2}ms | 69x(c1..4)={c_sum:.2}ms {c_ms:.3?} | c5_only={c5_ms:.3}ms (69x={:.2}ms)",
                    69.0 * c5_ms
                );
            }
        }
        Ok(())
    }
}
