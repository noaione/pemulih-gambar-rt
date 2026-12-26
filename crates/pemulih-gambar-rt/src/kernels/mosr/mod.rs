//! MoSR kernel session: shared CUDA resources, session lifecycle, and the `KernelSession` implementation.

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
mod weights;

#[cfg(feature = "cuda")]
use crate::error::{InferError, Result};
#[cfg(feature = "cuda")]
use crate::kernel::KernelSession;
#[cfg(feature = "cuda")]
use crate::kernels::{drain_on_failure, flag_option, mib_option};
#[cfg(feature = "cuda")]
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
#[cfg(feature = "cuda")]
use network::{Architecture, MosrShape, Network, UpsamplerKind, parse_architecture};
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
    set_func_max_shared_carveout,
};
#[cfg(feature = "cuda")]
use std::collections::{BTreeMap, HashMap};
#[cfg(feature = "cuda")]
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::sync::Arc;
#[cfg(feature = "cuda")]
use weights::pack_half_weights;

const RGB_LANES_I32: i32 = 8;
const RGB_LANES: usize = RGB_LANES_I32.unsigned_abs() as usize;
#[cfg(feature = "cuda")]
const THREADS: i32 = 256;
#[cfg(feature = "cuda")]
const DEFAULT_WORKSPACE_MIB: u64 = 512;
#[cfg(feature = "cuda")]
const MAX_WORKSPACE_MIB: u64 = 4096;
#[cfg(feature = "cuda")]
const PLAN_SCHEMA: u32 = 6;

const fn lanes(count: usize) -> usize {
    (count + 7) & !7
}

#[cfg(feature = "cuda")]
const fn lanes_i32(count: i32) -> i32 {
    (count + 7) & !7
}

#[cfg(feature = "cuda")]
/// Diagnostics are best-effort numbers, so an unrepresentable size is clamped, not an error.
fn saturating_i64(bytes: usize) -> i64 {
    i64::try_from(bytes).unwrap_or(i64::MAX)
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum KernelFn {
    CopyNchwF32 = 0,
    PlainGateNchwF32 = 2,
    DwGateNchwF32 = 3,
    DwGateNchwF32K7 = 4,
    DwGateNchwF32K17 = 5,
    BiasNormNchwF32 = 6,
    MishResidualNormNchwF32 = 7,
    MishBiasResidualNchwF32 = 8,
    MishBiasInplaceNchwF32 = 9,
    CombineBodyShortcutNchwF32 = 10,
    GpsShuffleNchwF32 = 11,
    DysampleNchwF32 = 12,
    AddBiasNchwF32 = 13,
    PackRgbNhwcF32 = 14,
    PackRgbNhwcF16 = 15,
    PlainGateNhwc = 17,
    PlainGateNhwcVec8 = 18,
    DwGateNhwc = 19,
    DwGateNhwc8chK7 = 20,
    DwGateNhwc8chK17 = 21,
    BiasNormNhwc = 22,
    MishResidualNormNhwc = 23,
    MishBiasResidualNhwc = 24,
    MishBiasInplaceNhwc = 25,
    AddBiasNhwc = 26,
    CombineBodyShortcutNhwc = 27,
    GpsShuffleNhwcF32 = 28,
    GpsShuffleNhwcF16 = 29,
    DysampleNhwc = 30,
    UnpackRgbNhwcF32 = 31,
    UnpackRgbNhwcF16 = 32,
    FillNoiseF16 = 33,
    FillNoiseF32 = 34,
    MosrExpandGateFp16 = 35,
    MosrExpandGateMixed = 36,
    MosrExpandGateD48Fp16 = 37,
    MosrExpandGateD48Mixed = 38,
    MosrDwGatePlanarK7F16 = 39,
    MosrDwGatePlanarK7F32 = 40,
    MosrDwGatePlanarK17F16 = 41,
    MosrDwGatePlanarK17F32 = 42,
    MosrProjectResNormFp16 = 43,
    MosrProjectResFp16 = 44,
    MosrProjectResNormMixed = 45,
    MosrProjectResMixed = 46,
    MosrProjectResNormD48Fp16 = 47,
    MosrProjectResD48Fp16 = 48,
    MosrProjectResNormD48Mixed = 49,
    MosrProjectResD48Mixed = 50,
}

#[cfg(feature = "cuda")]
const KERNEL_NAMES: [&str; 51] = [
    "copy_nchw_f32",
    "layer_norm_nchw_f32",
    "plain_gate_nchw_f32",
    "dw_gate_nchw_f32",
    "dw_gate_nchw_f32_k7",
    "dw_gate_nchw_f32_k17",
    "bias_norm_nchw_f32",
    "mish_residual_norm_nchw_f32",
    "mish_bias_residual_nchw_f32",
    "mish_bias_inplace_nchw_f32",
    "combine_body_shortcut_nchw_f32",
    "gps_shuffle_nchw_f32",
    "dysample_nchw_f32",
    "add_bias_nchw_f32",
    "pack_rgb_nhwc_f32",
    "pack_rgb_nhwc_f16",
    "layer_norm_nhwc",
    "plain_gate_nhwc",
    "plain_gate_nhwc_vec8",
    "dw_gate_nhwc",
    "dw_gate_nhwc_8ch_k7",
    "dw_gate_nhwc_8ch_k17",
    "bias_norm_nhwc",
    "mish_residual_norm_nhwc",
    "mish_bias_residual_nhwc",
    "mish_bias_inplace_nhwc",
    "add_bias_nhwc",
    "combine_body_shortcut_nhwc",
    "gps_shuffle_nhwc_f32",
    "gps_shuffle_nhwc_f16",
    "dysample_nhwc",
    "unpack_rgb_nhwc_f32",
    "unpack_rgb_nhwc_f16",
    "fill_noise_f16",
    "fill_noise_f32",
    "mosr_expand_gate_fp16",
    "mosr_expand_gate_mixed",
    "mosr_expand_gate_d48_fp16",
    "mosr_expand_gate_d48_mixed",
    "mosr_dw_gate_planar_k7_f16",
    "mosr_dw_gate_planar_k7_f32",
    "mosr_dw_gate_planar_k17_f16",
    "mosr_dw_gate_planar_k17_f32",
    "mosr_project_res_norm_fp16",
    "mosr_project_res_fp16",
    "mosr_project_res_norm_mixed",
    "mosr_project_res_mixed",
    "mosr_project_res_norm_d48_fp16",
    "mosr_project_res_d48_fp16",
    "mosr_project_res_norm_d48_mixed",
    "mosr_project_res_d48_mixed",
];

#[cfg(feature = "cuda")]
struct SharedResources {
    primary: PrimaryContext,
    activations: SharedBuffers,
    _module: CudaModule,
    functions: [CUfunction; 51],
    _weights: DeviceBuffer,
    cudnn_shared: Option<CudnnHandleGuard>,
}

// SAFETY: only the cuDNN/cuBLASLt handles here are `!Sync`. They are used solely by
// the session that created these resources; clones open their own handles, so no
// two threads ever use a shared handle at once. Everything else here is `Sync`.
#[cfg(feature = "cuda")]
unsafe impl Sync for SharedResources {}

#[cfg(feature = "cuda")]
pub struct MosrSession {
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
    fused_gate: bool,
    dw_fp16: bool,
    fold_gps: bool,
    workspace_limit: u64,
    executable: Option<CudaGraphExec>,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    scratch: DeviceBuffer,
    arena: Arc<DeviceBuffer>,
    rgb_buf: CUdeviceptr,
    state: CUdeviceptr,
    norm_out: CUdeviceptr,
    projected: CUdeviceptr,
    gated: CUdeviceptr,
    upsample_buf: CUdeviceptr,
    dys_off_buf: CUdeviceptr,
    dys_scp_buf: CUdeviceptr,
    dys_smp_buf: CUdeviceptr,
    dys_end_buf: CUdeviceptr,
    shape: MosrShape,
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
impl MosrSession {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 {
            return Err(InferError::InvalidArgument(
                "Unsupported MoSR model payload version".into(),
            ));
        }
        let arch = parse_architecture(package.section(1))?;
        if package.section(4).len() != 32 {
            return Err(InferError::InvalidArgument("Invalid MoSR metadata".into()));
        }
        let model = Network::build(arch, false, false, false);
        let data = package.section(3);
        if !package.section(2).is_empty() || data.len() != model.bytes {
            return Err(InferError::InvalidArgument(
                "Invalid MoSR weight layout".into(),
            ));
        }
        let fp32 = options.precision == Precision::Fp32;
        let fp16 = options.precision == Precision::Fp16;

        let mut workspace_limit = DEFAULT_WORKSPACE_MIB << 20;
        let mut fused_gate_option = true;
        let mut dw_fp16_option = true;
        // FP16 folds the GPS tail by default; its FP32 compute (plan.rs) makes that faster and
        // closer to FP32 than the unfolded FP16 tail.
        let mut fold_gps_option = fp16;
        for (name, &value) in &options.kernel_options {
            match name.as_str() {
                "workspace_mib" => {
                    workspace_limit = mib_option("MoSR option", name, value, MAX_WORKSPACE_MIB)?;
                }
                "fused_gate" => fused_gate_option = flag_option("MoSR option", name, value)?,
                "dw_fp16" => dw_fp16_option = flag_option("MoSR option", name, value)?,
                "fold_gps" => fold_gps_option = flag_option("MoSR option", name, value)?,
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Unknown MoSR option: {name} (expected workspace_mib, fused_gate, dw_fp16, or fold_gps)"
                    )));
                }
            }
        }

        let fused_gate = !fp32
            && fused_gate_option
            && ((arch.d() == 64 && arch.hd() == 96) || (arch.d() == 48 && arch.hd() == 72))
            && (arch.k() == 7 || arch.k() == 17);
        let dw_fp16 = fp16 && dw_fp16_option && fused_gate;
        let fold_gps = !fp32 && fold_gps_option && arch.upsampler == UpsamplerKind::Gps as u32;
        let device_model = Network::build(arch, !fp32, fused_gate, fold_gps);

        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::MoSR);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; 51];
        for (i, name) in KERNEL_NAMES.iter().enumerate() {
            functions[i] = module.function(name)?;
        }
        for k in [
            KernelFn::MosrExpandGateFp16,
            KernelFn::MosrExpandGateMixed,
            KernelFn::MosrExpandGateD48Fp16,
            KernelFn::MosrExpandGateD48Mixed,
            KernelFn::MosrProjectResNormFp16,
            KernelFn::MosrProjectResFp16,
            KernelFn::MosrProjectResNormMixed,
            KernelFn::MosrProjectResMixed,
            KernelFn::MosrProjectResNormD48Fp16,
            KernelFn::MosrProjectResD48Fp16,
            KernelFn::MosrProjectResNormD48Mixed,
            KernelFn::MosrProjectResD48Mixed,
            KernelFn::MosrDwGatePlanarK7F16,
            KernelFn::MosrDwGatePlanarK7F32,
            KernelFn::MosrDwGatePlanarK17F16,
            KernelFn::MosrDwGatePlanarK17F32,
            KernelFn::BiasNormNchwF32,
            KernelFn::MishResidualNormNchwF32,
        ] {
            set_func_max_shared_carveout(functions[k as usize])?;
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
                "MoSR FP32 weights",
            )?;
            buf.upload(data)?;
            buf
        } else {
            let packed = pack_half_weights(
                &model,
                &device_model,
                data,
                fused_gate,
                fold_gps,
                arch.d(),
                arch.hd(),
            )?;
            let buf = DeviceBuffer::alloc(
                primary.context,
                primary.device,
                packed.len(),
                "MoSR FP16 weights",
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
                ModelFamily::MoSR.id(),
                PLAN_SCHEMA,
                &package.digest,
                image,
                primary.device,
            ) {
                Ok(key) => (
                    key.u32(mode)
                        .u32(u32::from(fused_gate) | (u32::from(fold_gps) << 1))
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
            fused_gate,
            dw_fp16,
            fold_gps,
            workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            arena: DeviceBuffer::empty(ctx).into(),
            rgb_buf: 0,
            state: 0,
            norm_out: 0,
            projected: 0,
            gated: 0,
            upsample_buf: 0,
            dys_off_buf: 0,
            dys_scp_buf: 0,
            dys_smp_buf: 0,
            dys_end_buf: 0,
            shape: MosrShape::default(),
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
            plan_cache: CudaPlanCache::new(ModelFamily::MoSR.id(), PLAN_SCHEMA, true),
            warnings: Vec::new(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        })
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
}

#[cfg(feature = "cuda")]
impl Drop for MosrSession {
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
impl MosrSession {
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
impl KernelSession for MosrSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "mosr",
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
        let concrete = self.checked_shape(request)?;
        let s = self.arch.scale_u32();
        let mut io = self.tensors();
        io.input.shape = request;
        io.input.bytes = concrete.rgb_bytes(self.fp16) as u64;
        // `checked_shape` already bounded the request dimensions.
        let [n, _, h, w] = request.dimensions;
        io.output.shape = Shape::nchw(n, 3, s * h, s * w);
        io.output.bytes = io.input.bytes * u64::from(s * s);
        Ok(io)
    }

    fn estimate_memory(&self, request: Shape) -> Result<MemoryInfo> {
        let concrete = self.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let elem = if self.fp32 { 4u64 } else { 2u64 };
        let s = u64::from(self.arch.scale_u32());
        Ok(MemoryInfo {
            buffer_bytes: [
                self.device_model.bytes as u64,
                (concrete.pixels() as u64) * (self.arena_channels() as u64) * elem,
                if self.shape == concrete {
                    self.workspace_bytes as u64
                } else {
                    self.workspace_limit
                },
                if self.graph {
                    (concrete.rgb_bytes(self.fp16) as u64) * (1 + s * s)
                } else {
                    0
                },
            ],
            device_free: vram.free_bytes as u64,
            device_total: vram.total_bytes as u64,
        })
    }

    fn prepare_shape(&mut self, request: Shape) -> Result<()> {
        let concrete = self.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)
    }

    fn run_host(&mut self, request: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let concrete = self.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)?;
        self.wait()?;
        self.ensure_staging()?;
        let input_bytes = concrete.rgb_bytes(self.fp16);
        let s = self.arch.s();
        let output_bytes = input_bytes * s * s;
        self.round_trip(&input[..input_bytes], &mut output[..output_bytes])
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
        let concrete = self.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)?;
        let res = self.enqueue_after_pending(input, output, stream);
        drain_on_failure(res, stream, &mut self.pending, &mut self.warnings)
    }

    fn device_io(&self, request: Shape) -> Result<Option<(u64, u64)>> {
        let shape = self.checked_shape(request)?;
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
                let s = u64::from(self.arch.scale_u32());
                (self.shape.rgb_bytes(self.fp16) as u64) * (1 + s * s)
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
        let base = if self.fp32 {
            "MoSR NCHW FP32"
        } else if self.fp16 {
            if self.fused_gate {
                "MoSR NHWC FP16 (fused tensor-core gate)"
            } else {
                "MoSR NHWC FP16"
            }
        } else if self.fused_gate {
            "MoSR NHWC mixed precision (fused tensor-core gate)"
        } else {
            "MoSR NHWC mixed precision"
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
            ("plan_workspace_bytes", saturating_i64(self.workspace_bytes)),
            (
                "peak_plan_workspace_bytes",
                saturating_i64(self.peak_workspace_bytes),
            ),
            ("fp16_fallback_plans", i64::from(self.fp16_fallback_plans)),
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
            fused_gate: self.fused_gate,
            dw_fp16: self.dw_fp16,
            fold_gps: self.fold_gps,
            workspace_limit: self.workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            arena: DeviceBuffer::empty(ctx).into(),
            rgb_buf: 0,
            state: 0,
            norm_out: 0,
            projected: 0,
            gated: 0,
            upsample_buf: 0,
            dys_off_buf: 0,
            dys_scp_buf: 0,
            dys_smp_buf: 0,
            dys_end_buf: 0,
            shape: MosrShape::default(),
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
            plan_cache: CudaPlanCache::new(ModelFamily::MoSR.id(), PLAN_SCHEMA, true),
            warnings: self.warnings.clone(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        }))
    }
}

#[cfg(feature = "vulkan")]
pub(super) mod vulkan;
