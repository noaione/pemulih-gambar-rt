//! GFISRv2 kernel session.

#[cfg(feature = "cuda")]
mod forward;
#[cfg(feature = "cuda")]
mod forward_fp32;
#[cfg(feature = "cuda")]
mod forward_nhwc;
mod memory;
mod network;
#[cfg(feature = "cuda")]
mod plan;
mod weights;

#[cfg(feature = "cuda")]
use crate::error::{InferError, Result, narrow};
#[cfg(feature = "cuda")]
use crate::kernel::KernelSession;
#[cfg(feature = "cuda")]
use crate::kernels::{ConvDims, drain_on_failure, flag_option, mib_option};
#[cfg(feature = "cuda")]
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
#[cfg(feature = "cuda")]
use memory::{Gfisrv2Shape, checked_shape};
#[cfg(feature = "cuda")]
use network::Network;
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
    CudaEvent, CudaGraphExec, CudaModule, CudaPlanCache, CudaStream, CudnnBackendPlan,
    CudnnDescriptor, CudnnHandleGuard, CudnnLegacyConv, CufftPlan, DeviceBuffer, PlanCacheStatus,
    PlanKeyBuilder, PlanShape, PrimaryContext, SharedBuffers, cudnn_set_stream, cufft_version,
    device_vram_info, estimate_many_2d, set_func_max_dynamic_shared_size,
    set_func_max_shared_carveout,
};
#[cfg(feature = "cuda")]
use std::collections::{BTreeMap, HashMap};
#[cfg(feature = "cuda")]
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::sync::Arc;
#[cfg(feature = "cuda")]
use weights::build_device_weights;

const CHANNELS: usize = 48;
const BLOCKS: usize = 24;
const SCALE: i32 = 4;
const HIDDEN: usize = 128;
const FOURIER: usize = 30;
const BAND: usize = 6;
// `int` twins of the sizes above, for kernel arguments and cuDNN/cuFFT shapes.
const CHANNELS_I32: i32 = 48;
const BLOCKS_I32: i32 = 24;
const HIDDEN_I32: i32 = 128;
const FOURIER_I32: i32 = 30;
#[cfg(feature = "cuda")]
const BAND_I32: i32 = 6;
#[cfg(feature = "cuda")]
const _: () = assert!(
    CHANNELS_I32 as usize == CHANNELS
        && BLOCKS_I32 as usize == BLOCKS
        && HIDDEN_I32 as usize == HIDDEN
        && FOURIER_I32 as usize == FOURIER
        && BAND_I32 as usize == BAND
);
const THREADS: i32 = 256;
#[cfg(any(feature = "cuda", feature = "hip"))]
const RGB_LANES: usize = 8;
#[cfg(any(feature = "cuda", feature = "hip"))]
const FREQ_LANES: usize = 64;
#[cfg(feature = "cuda")]
const EXPAND_SHARED_BYTES: usize = (2 * 324 * 16 + 2 * 3 * 64 * 16) * 2;
#[cfg(feature = "cuda")]
const PROJECT_SHARED_BYTES: usize = (2 * 324 * 16 + 2 * 3 * 48 * 16) * 2;
#[cfg(feature = "cuda")]
const DEFAULT_WORKSPACE_MIB: u64 = 512;
#[cfg(feature = "cuda")]
const MAX_WORKSPACE_MIB: u64 = 4096;
#[cfg(feature = "cuda")]
const PLAN_SCHEMA: u32 = 6;
#[cfg(feature = "cuda")]
const SAVED_PLAN_MARKER: u32 = 0x4742;
const CONFIGURATION: [u32; 7] = [
    3,
    3,
    SCALE as u32,
    CHANNELS_I32 as u32,
    BLOCKS_I32 as u32,
    HIDDEN_I32 as u32,
    FOURIER_I32 as u32,
];

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum KernelFn {
    Rms = 0,
    Depthwise = 1,
    CopyChannels = 2,
    Pack = 3,
    Unpack = 4,
    ScaleFft = 5,
    Bias = 6,
    Gate = 7,
    Residual = 8,
    Silu = 9,
    Add = 10,
    Shuffle = 11,
    PackRgbF16 = 12,
    PackRgbF32 = 13,
    InputBiasRmsF16 = 14,
    InputBiasRmsMixed = 15,
    ResidualRmsF16 = 16,
    ResidualF16 = 17,
    ResidualRmsMixed = 18,
    ResidualToHalfMixed = 19,
    GatePlainNhwc = 20,
    ExtractFourierNhwc = 21,
    BranchDwGateNhwc = 22,
    PackRmsFftF16 = 23,
    PackRmsFftF32 = 24,
    SpectralDwResF16 = 25,
    SpectralDwResF32 = 26,
    ScalePostRmsGateNhwc = 27,
    BiasSilu96 = 28,
    TailAddF16 = 29,
    TailAddMixed = 30,
    BiasShuffleRgbF16 = 31,
    BiasShuffleRgbF32 = 32,
    FillNoiseF16 = 33,
    ExpandGateF16 = 35,
    ExpandGateF32 = 36,
    BranchDwGateCompact = 37,
    ScalePostRmsGateCompact = 38,
    ProjectResNormF16 = 39,
    ProjectResF16 = 40,
    ProjectResNormF16Acc32 = 41,
    ProjectResF16Acc32 = 42,
    ProjectResNormF32 = 43,
    ProjectResToHalfF32 = 44,
    SpectralProjGeluUnpackF16 = 45,
    SpectralProjGeluUnpackF32 = 46,
}

#[cfg(feature = "cuda")]
const KERNEL_NAMES: [&str; 47] = [
    "rms_norm",
    "depthwise",
    "copy_channels",
    "pack_fft",
    "unpack_fft",
    "scale_fft",
    "add_bias",
    "gate",
    "residual",
    "apply_silu",
    "add_features",
    "shuffle_rgb",
    "pack_rgb_nhwc_f16",
    "pack_rgb_nhwc_f32",
    "input_bias_rms_nhwc_f16",
    "input_bias_rms_nhwc_mixed",
    "residual_rms_nhwc_f16",
    "residual_nhwc_f16",
    "residual_rms_nhwc_mixed",
    "residual_to_half_nhwc_mixed",
    "gate_plain_nhwc",
    "extract_fourier_nhwc",
    "branch_dw_gate_nhwc",
    "pack_rms_fft_nhwc_f16",
    "pack_rms_fft_nhwc_f32",
    "spectral_dw_res_nhwc_f16",
    "spectral_dw_res_nhwc_f32",
    "scale_post_rms_gate_nhwc",
    "bias_silu_nhwc_96",
    "tail_add_nhwc_f16",
    "tail_add_nhwc_mixed",
    "bias_shuffle_rgb_nhwc_f16",
    "bias_shuffle_rgb_nhwc_f32",
    "fill_noise_f16",
    "fill_noise_f32",
    "expand_gate_f16",
    "expand_gate_f32",
    "branch_dw_gate_compact",
    "scale_post_rms_gate_compact",
    "project_res_norm_f16",
    "project_res_f16",
    "project_res_norm_f16_acc32",
    "project_res_f16_acc32",
    "project_res_norm_f32",
    "project_res_to_half_f32",
    "spectral_proj_gelu_unpack_f16",
    "spectral_proj_gelu_unpack_f32",
];

#[cfg(feature = "cuda")]
struct SharedWeightBuffer {
    _buf: DeviceBuffer,
}

#[cfg(feature = "cuda")]
struct SharedResources {
    primary: PrimaryContext,
    activations: SharedBuffers,
    _module: CudaModule,
    functions: [CUfunction; 47],
    _weights: DeviceBuffer,
    cudnn_shared: Option<CudnnHandleGuard>,
}

// SAFETY: only the cuDNN/cuBLASLt handles here are `!Sync`. They are used solely by
// the session that created these resources; clones open their own handles, so no
// two threads ever use a shared handle at once. Everything else here is `Sync`.
#[cfg(feature = "cuda")]
unsafe impl Sync for SharedResources {}

#[cfg(feature = "cuda")]
struct FftPair {
    r2c_plan: CufftPlan,
    c2r_plan: CufftPlan,
    /// One work area for both plans: they run one after the other on the session's stream.
    _workspace: Arc<DeviceBuffer>,
    workspace_bytes: usize,
}

#[cfg(feature = "cuda")]
pub struct Gfisrv2Session {
    shared: Arc<SharedResources>,
    unfused_weights: Option<Arc<SharedWeightBuffer>>,
    weights: CUdeviceptr,
    weight_bytes: usize,
    cudnn_owned: Option<CudnnHandleGuard>,
    stream: CudaStream,
    complete: CudaEvent,
    timing: [CudaEvent; 2],
    fft_version: i32,
    fft: Option<FftPair>,
    model: Network,
    dev_model: Network,
    model_path: Option<PathBuf>,
    model_digest: Digest,
    precision: Precision,
    unexact_erf: bool,
    fused_conv: bool,
    fp32_accum: bool,
    fp32_project_accum: bool,
    graph: bool,
    pending: bool,
    workspace_limit: usize,
    executable: Option<CudaGraphExec>,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    cudnn_scratch: DeviceBuffer,
    initial: Arc<DeviceBuffer>,
    state: Arc<DeviceBuffer>,
    norm: Arc<DeviceBuffer>,
    projected: Arc<DeviceBuffer>,
    gated: Arc<DeviceBuffer>,
    fft_buf: Arc<DeviceBuffer>,
    spectrum: Arc<DeviceBuffer>,
    freq_a_buf: Arc<DeviceBuffer>,
    freq_b_buf: Arc<DeviceBuffer>,
    freq_a_ptr: CUdeviceptr,
    freq_b_ptr: CUdeviceptr,
    shape: Gfisrv2Shape,
    bins: i32,
    fft_scale: f32,
    activation_bytes: usize,
    cudnn_workspace: usize,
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
    legacy_plans: BTreeMap<[i32; 5], CudnnLegacyConv>,
    backend_plans: BTreeMap<PlanShape, CudnnBackendPlan>,
    variants: HashMap<[CUdeviceptr; 4], CudnnDescriptor>,
}

#[cfg(feature = "cuda")]
impl Gfisrv2Session {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 {
            return Err(InferError::InvalidArgument(
                "Unsupported GFISRv2 model payload version".into(),
            ));
        }
        let mut reader = BinaryReader::new(package.section(1));
        for &expected in &CONFIGURATION {
            if reader.read_u32()? != expected {
                return Err(InferError::InvalidArgument(
                    "Unsupported GFISRv2 model architecture".into(),
                ));
            }
        }
        if reader.remaining_len() != 0 || package.section(4).len() != 32 {
            return Err(InferError::InvalidArgument(
                "Invalid GFISRv2 metadata".into(),
            ));
        }
        let model = Network::host();
        let data = package.section(3);
        if !package.section(2).is_empty() || data.len() != model.bytes {
            return Err(InferError::InvalidArgument(
                "Invalid GFISRv2 weight layout".into(),
            ));
        }

        let mut unexact_erf = false;
        let mut workspace_limit = DEFAULT_WORKSPACE_MIB << 20;
        let mut fused_conv = true;
        let mut fp32_accum = false;
        let mut fp32_project_accum = false;
        for (name, &value) in &options.kernel_options {
            match name.as_str() {
                "unexact_erf" => unexact_erf = flag_option("GFISRv2", name, value)?,
                "workspace_mib" => {
                    workspace_limit = mib_option("GFISRv2", name, value, MAX_WORKSPACE_MIB)?;
                }
                "fused_conv" => fused_conv = flag_option("GFISRv2", name, value)?,
                "fp32_accum" => fp32_accum = flag_option("GFISRv2", name, value)?,
                "fp32_project_accum" => {
                    fp32_project_accum = flag_option("GFISRv2", name, value)?;
                }
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Unknown GFISRv2 option: {name}"
                    )));
                }
            }
        }

        // Plan buffers are sized in `usize`; the plan-cache key below hashes the same value as `u64`.
        let workspace_limit: usize = narrow(workspace_limit, "GFISRv2 workspace limit")?;
        let precision = options.precision;
        let half_io = precision == Precision::Fp16;
        let reduced = precision != Precision::Fp32;
        let dev_model = Network::device(half_io);
        let fft_version = cufft_version()?;

        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::GFISRv2);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; 47];
        for (i, base_name) in KERNEL_NAMES.iter().enumerate() {
            let name = if unexact_erf && i == KernelFn::Unpack as usize {
                "unpack_fft_unexact"
            } else if unexact_erf && i == KernelFn::SpectralProjGeluUnpackF16 as usize {
                "spectral_proj_gelu_unpack_f16_unexact"
            } else if unexact_erf && i == KernelFn::SpectralProjGeluUnpackF32 as usize {
                "spectral_proj_gelu_unpack_f32_unexact"
            } else {
                base_name
            };
            functions[i] = module.function(name)?;
        }

        for (kernel, shared_bytes) in [
            (KernelFn::ExpandGateF16, EXPAND_SHARED_BYTES),
            (KernelFn::ExpandGateF32, EXPAND_SHARED_BYTES),
            (KernelFn::ProjectResNormF16, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectResF16, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectResNormF16Acc32, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectResF16Acc32, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectResNormF32, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectResToHalfF32, PROJECT_SHARED_BYTES),
        ] {
            set_func_max_dynamic_shared_size(functions[kernel as usize], shared_bytes)?;
            set_func_max_shared_carveout(functions[kernel as usize])?;
        }
        set_func_max_shared_carveout(functions[KernelFn::SpectralDwResF16 as usize])?;

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let timing = [
            CudaEvent::new(primary.context, false)?,
            CudaEvent::new(primary.context, false)?,
        ];
        let cudnn_shared = CudnnHandleGuard::create()?;

        let (dev_weights, weight_bytes) = if !reduced {
            let buf = DeviceBuffer::alloc(
                primary.context,
                primary.device,
                data.len(),
                "GFISRv2 FP32 weights",
            )?;
            buf.upload(data)?;
            let len = data.len();
            (buf, len)
        } else {
            let packed = build_device_weights(&model, &dev_model, data, half_io, fused_conv);
            let len = packed.len();
            let buf = DeviceBuffer::alloc(
                primary.context,
                primary.device,
                len,
                "GFISRv2 device weights",
            )?;
            buf.upload(&packed)?;
            (buf, len)
        };
        let weights_ptr = dev_weights.as_ptr();

        let (cache_environment, cache_environment_error) = if reduced
            && let Some(dir) = &options.cache_dir
            && !dir.as_os_str().is_empty()
        {
            let precision_id: u32 = match precision {
                Precision::Mixed => 0,
                Precision::Fp16 => 1,
                Precision::Fp32 => 2,
            };
            match PlanKeyBuilder::new(
                ModelFamily::GFISRv2.id(),
                PLAN_SCHEMA,
                &package.digest,
                image,
                primary.device,
            ) {
                Ok(key) => (
                    key.u32(precision_id)
                        .u64(workspace_limit as u64)
                        .flag(unexact_erf)
                        .flag(fused_conv)
                        .flag(fp32_accum)
                        .flag(fp32_project_accum)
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
            unfused_weights: None,
            weights: weights_ptr,
            weight_bytes,
            cudnn_owned: None,
            stream,
            complete,
            timing,
            fft_version,
            fft: None,
            model,
            dev_model,
            model_path: package.path.clone(),
            model_digest: package.digest,
            precision,
            unexact_erf,
            fused_conv,
            fp32_accum,
            fp32_project_accum,
            graph: options.enable_cuda_graph,
            pending: false,
            workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            cudnn_scratch: DeviceBuffer::empty(ctx),
            initial: DeviceBuffer::empty(ctx).into(),
            state: DeviceBuffer::empty(ctx).into(),
            norm: DeviceBuffer::empty(ctx).into(),
            projected: DeviceBuffer::empty(ctx).into(),
            gated: DeviceBuffer::empty(ctx).into(),
            fft_buf: DeviceBuffer::empty(ctx).into(),
            spectrum: DeviceBuffer::empty(ctx).into(),
            freq_a_buf: DeviceBuffer::empty(ctx).into(),
            freq_b_buf: DeviceBuffer::empty(ctx).into(),
            freq_a_ptr: 0,
            freq_b_ptr: 0,
            shape: Gfisrv2Shape::default(),
            bins: 0,
            fft_scale: 0.0,
            activation_bytes: 0,
            cudnn_workspace: 0,
            peak_workspace_bytes: 0,
            timed_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: if reduced {
                options
                    .cache_dir
                    .clone()
                    .filter(|p| !p.as_os_str().is_empty())
            } else {
                None
            },
            cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error,
            plan_cache: CudaPlanCache::new(ModelFamily::GFISRv2.id(), PLAN_SCHEMA, true),
            warnings: Vec::new(),
            legacy_plans: BTreeMap::new(),
            backend_plans: BTreeMap::new(),
            variants: HashMap::new(),
        })
    }

    const fn half_io(&self) -> bool {
        matches!(self.precision, Precision::Fp16)
    }

    const fn mixed(&self) -> bool {
        matches!(self.precision, Precision::Mixed)
    }

    const fn reduced(&self) -> bool {
        !matches!(self.precision, Precision::Fp32)
    }

    const fn element_bytes(half: bool) -> usize {
        if half { 2 } else { 4 }
    }

    const fn dev_ptr(&self, offset: usize) -> CUdeviceptr {
        self.weights + (offset as u64)
    }

    fn cudnn_raw(&self) -> pemulih_gambar_cuda::sys::cudnn::CudnnHandle {
        self.cudnn_owned
            .as_ref()
            .or(self.shared.cudnn_shared.as_ref())
            .expect("cuDNN handle initialized")
            .raw()
    }

    fn bind_stream(&self, target: CUstream) -> Result<()> {
        cudnn_set_stream(self.cudnn_raw(), target)?;
        if let Some(fft) = &self.fft {
            fft.r2c_plan.set_stream(target)?;
            fft.c2r_plan.set_stream(target)?;
        }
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
impl Drop for Gfisrv2Session {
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
impl Gfisrv2Session {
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
/// Diagnostics are plain `i64` values; a byte count never reaches `i64::MAX`.
fn diagnostic_bytes(bytes: usize) -> i64 {
    i64::try_from(bytes).unwrap_or(i64::MAX)
}

#[cfg(feature = "cuda")]
/// Channel counts of a convolution as the `int` values cuDNN takes.
fn conv_channels(dims: ConvDims) -> Result<(i32, i32)> {
    Ok((
        narrow(dims.cin, "GFISRv2 input channel count")?,
        narrow(dims.cout, "GFISRv2 output channel count")?,
    ))
}

#[cfg(feature = "cuda")]
impl KernelSession for Gfisrv2Session {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "gfisrv2",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints::default()
    }

    fn tensors(&self) -> IoDesc {
        let dtype = if self.half_io() {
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
        io.input.bytes = concrete.rgb_bytes(Self::element_bytes(self.half_io()));
        io.output.shape = Gfisrv2Shape {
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
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let layout = self.activation_layout(concrete);
        let workspace_bytes = if self.shape == concrete {
            let fft_bytes = self.fft.as_ref().map_or(0, |f| f.workspace_bytes);
            (self.cudnn_workspace + fft_bytes) as u64
        } else {
            let dims = [concrete.h, concrete.w];
            let batch = concrete.n * FOURIER_I32;
            let r2c_bytes = estimate_many_2d(dims, CUFFT_R2C, batch)?;
            let c2r_bytes = estimate_many_2d(dims, CUFFT_C2R, batch)?;
            (if self.reduced() {
                self.workspace_limit as u64
            } else {
                0
            }) + (r2c_bytes.max(c2r_bytes) as u64)
        };
        Ok(MemoryInfo {
            buffer_bytes: [
                self.weight_bytes as u64,
                layout.total() as u64,
                workspace_bytes,
                if self.graph {
                    concrete.rgb_bytes(Self::element_bytes(self.half_io()))
                        * (1 + (SCALE as u64) * (SCALE as u64))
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
        let bytes = concrete.rgb_len(Self::element_bytes(self.half_io()))?;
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
        let status = if !self.reduced() {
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
        let mut info = SessionInfo {
            cache_status: status,
            prepared_input: None,
            buffer_bytes: [self.weight_bytes as u64, 0, 0, 0],
            startup_device_used_bytes: [0; 4],
            model_load_ms: 0.0,
            shape_setup_ms: [0.0; 4],
        };
        if self.shape.n > 0 {
            let fft_bytes = self.fft.as_ref().map_or(0, |f| f.workspace_bytes);
            info.prepared_input = Some(self.shape.nchw());
            info.buffer_bytes[1] = self.activation_bytes as u64;
            info.buffer_bytes[2] = (self.cudnn_workspace + fft_bytes) as u64;
            info.buffer_bytes[3] = if self.stage_in.as_ptr() != 0 {
                self.shape.rgb_bytes(Self::element_bytes(self.half_io()))
                    * (1 + (SCALE as u64) * (SCALE as u64))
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
        let base = if self.mixed() {
            if self.fused_conv {
                "GFISRv2 fused NHWC mixed precision with FP32 Fourier and residuals"
            } else {
                "GFISRv2 NHWC mixed precision with FP32 Fourier and residuals"
            }
        } else if self.half_io() {
            if self.fused_conv {
                "GFISRv2 fused NHWC FP16 with FP32 cuFFT"
            } else {
                "GFISRv2 NHWC FP16 with FP32 cuFFT"
            }
        } else {
            "GFISRv2 FP32 with cuFFT"
        };
        if self.warnings.is_empty() {
            base.to_string()
        } else {
            format!("{base}; {}", self.warnings.join("; "))
        }
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        let fft_bytes = self.fft.as_ref().map_or(0, |f| f.workspace_bytes);
        vec![
            ("cufft_version", i64::from(self.fft_version)),
            ("cufft_workspace_bytes", diagnostic_bytes(fft_bytes)),
            ("unexact_erf", i64::from(self.unexact_erf)),
            ("timed_plans", i64::from(self.timed_plans)),
            (
                "plan_workspace_bytes",
                diagnostic_bytes(self.cudnn_workspace),
            ),
            ("fused_conv", i64::from(self.fused_conv)),
            (
                "peak_plan_workspace_bytes",
                diagnostic_bytes(self.peak_workspace_bytes),
            ),
            ("fp32_accum", i64::from(self.fp32_accum)),
            ("fp32_project_accum", i64::from(self.fp32_project_accum)),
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
            weight_bytes: self.weight_bytes,
            cudnn_owned: Some(cudnn_owned),
            stream,
            complete,
            timing,
            fft_version: self.fft_version,
            fft: None,
            model: self.model.clone(),
            dev_model: self.dev_model.clone(),
            model_path: self.model_path.clone(),
            model_digest: self.model_digest,
            precision: self.precision,
            unexact_erf: self.unexact_erf,
            fused_conv: self.fused_conv,
            fp32_accum: self.fp32_accum,
            fp32_project_accum: self.fp32_project_accum,
            graph: self.graph,
            pending: false,
            workspace_limit: self.workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            cudnn_scratch: DeviceBuffer::empty(ctx),
            initial: DeviceBuffer::empty(ctx).into(),
            state: DeviceBuffer::empty(ctx).into(),
            norm: DeviceBuffer::empty(ctx).into(),
            projected: DeviceBuffer::empty(ctx).into(),
            gated: DeviceBuffer::empty(ctx).into(),
            fft_buf: DeviceBuffer::empty(ctx).into(),
            spectrum: DeviceBuffer::empty(ctx).into(),
            freq_a_buf: DeviceBuffer::empty(ctx).into(),
            freq_b_buf: DeviceBuffer::empty(ctx).into(),
            freq_a_ptr: 0,
            freq_b_ptr: 0,
            shape: Gfisrv2Shape::default(),
            bins: 0,
            fft_scale: 0.0,
            activation_bytes: 0,
            cudnn_workspace: 0,
            peak_workspace_bytes: 0,
            timed_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: self.cache_dir.clone(),
            cache_environment: self.cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error: self.cache_environment_error.clone(),
            plan_cache: CudaPlanCache::new(ModelFamily::GFISRv2.id(), PLAN_SCHEMA, true),
            warnings: self.warnings.clone(),
            legacy_plans: BTreeMap::new(),
            backend_plans: BTreeMap::new(),
            variants: HashMap::new(),
        }))
    }
}

#[cfg(feature = "hip")]
pub(super) mod hip;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(super) mod metal;
#[cfg(feature = "vulkan")]
pub(super) mod vulkan;
