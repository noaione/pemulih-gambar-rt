//! ESRGAN (RRDBNet) kernel session: shared CUDA resources, session lifecycle, and `KernelSession`.

mod forward;
mod forward_fp32;
mod memory;
mod network;
mod plan;
mod weights;

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::{drain_on_failure, mib_option};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use memory::RdbPath;
use network::{Architecture, EsrganShape, Network, parse_architecture};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use umzi_common::model::{Dtype, IoDesc, TensorDesc};
use umzi_common::{
    Digest, ModelFamily, ModelInfo, ModelPackage, Precision, Shape, TilingConstraints,
};
use umzi_cuda::kernels::kernel_images;
use umzi_cuda::sys::cuda::{CUdeviceptr, CUfunction, CUstream};
use umzi_cuda::{
    CudaEvent, CudaGraphExec, CudaModule, CudaPlanCache, CudaStream, CudnnBackendPlan,
    CudnnDescriptor, CudnnHandleGuard, DeviceBuffer, PlanCacheStatus, PlanKeyBuilder, PlanShape,
    PrimaryContext, cudnn_set_stream, device_vram_info,
};
use weights::pack_half_weights;

const RGB_OUT_LANES_I32: i32 = 8;
const THREADS: i32 = 256;
const DEFAULT_WORKSPACE_MIB: u64 = 512;
const MAX_WORKSPACE_MIB: u64 = 4096;
const PLAN_SCHEMA: u32 = 5;

const fn lanes(count: usize) -> usize {
    (count + 7) & !7
}

const fn lanes_i32(count: i32) -> i32 {
    (count + 7) & !7
}

fn saturating_i64(bytes: usize) -> i64 {
    i64::try_from(bytes).unwrap_or(i64::MAX)
}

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
}

const KERNEL_NAMES: [&str; 27] = [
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
];

struct SharedResources {
    primary: PrimaryContext,
    _module: CudaModule,
    functions: [CUfunction; 27],
    _weights: DeviceBuffer,
    cudnn_shared: Option<CudnnHandleGuard>,
}

unsafe impl Sync for SharedResources {}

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
    rdb_path: RdbPath,
    tail_fused: Vec<bool>,
    workspace_limit: u64,
    executable: Option<CudaGraphExec>,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    scratch: DeviceBuffer,
    arena: DeviceBuffer,
    rgb_buf: CUdeviceptr,
    fea_buf: CUdeviceptr,
    rrdb_buf: CUdeviceptr,
    cat_buf: CUdeviceptr,
    conv5_buf: CUdeviceptr,
    tmp_gc_buf: CUdeviceptr,
    packed_in_buf: CUdeviceptr,
    tail_a: CUdeviceptr,
    tail_b: CUdeviceptr,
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
        let model = Network::build(arch, false, false);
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
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Unknown ESRGAN option: {name} (expected workspace_mib, rdb_mode, or winograd)"
                    )));
                }
            }
        }

        let with_winograd = fp16
            && winograd_opt != 0
            && rdb_mode == 0
            && arch.num_filters == 64
            && arch.growth_channels == 32;
        let device_model = Network::build(arch, !fp32, with_winograd);
        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::ESRGAN);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; 27];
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
            rdb_path: RdbPath::StridedXyFused,
            tail_fused: Vec::new(),
            workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            arena: DeviceBuffer::empty(ctx),
            rgb_buf: 0,
            fea_buf: 0,
            rrdb_buf: 0,
            cat_buf: 0,
            conv5_buf: 0,
            tmp_gc_buf: 0,
            packed_in_buf: 0,
            tail_a: 0,
            tail_b: 0,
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

    fn cudnn_raw(&self) -> umzi_cuda::sys::cudnn::CudnnHandle {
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
        let concrete = self.checked_shape(request)?;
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
        let concrete = self.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let (tail_a, tail_b) = self.buffer_sizes(concrete);
        let act_bytes = (tail_a + tail_b) as u64;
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
        let concrete = self.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)?;
        let res = self.enqueue_after_pending(input, output, stream);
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
            rdb_path: self.rdb_path,
            tail_fused: Vec::new(),
            workspace_limit: self.workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            arena: DeviceBuffer::empty(ctx),
            rgb_buf: 0,
            fea_buf: 0,
            rrdb_buf: 0,
            cat_buf: 0,
            conv5_buf: 0,
            tmp_gc_buf: 0,
            packed_in_buf: 0,
            tail_a: 0,
            tail_b: 0,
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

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
        for (model_path, h, w) in [
            ("output/native/mjn_2x_1300.ummodel", 256, 256),
            ("output/native/mjn_4x_1300.ummodel", 240, 224),
        ] {
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
            let pkg = ModelPackage::open(root.join(model_path))?;
            let opts = SessionOptions {
                precision: Precision::Fp16,
                cache_dir: Some(root.join("output/esrgan-cache/fp16")),
                enable_cuda_graph: true,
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
            let hb = shape.hb;
            let wb = shape.wb;
            let pb = shape.body_pixels_i32();
            let nf = sess.arch.num_filters;
            let gc = sess.arch.growth_channels;
            let s_cat = sess.arch.cat_channels() as i32;
            let rdb = sess.device_model.blocks[0].rdbs[0];
            let iters = 60;

            let engine_id = |s: &EsrganSession, hh: i32, ww: i32, cin: usize, cout: usize, kind: plan::PlanKind| -> String {
                let k = EsrganSession::shape_key(hh, ww, cin, cout, kind).unwrap();
                s.plan_cache.json_plans.get(&k).map(|c| {
                    c.json.split("\"engineId\":").nth(1).and_then(|x| x.split(',').next()).unwrap_or("?").to_string()
                }).unwrap_or_else(|| "none".to_string())
            };

            let stem = sess.device_model.conv_first;
            let stem_ms = time_op(&mut sess, iters, |s| {
                s.conv(s.fea_buf, s.rgb_buf, hb, wb, stem, plan::PlanKind::Unfused, 0)
            })?;
            let mut c_ms = [0.0f64; 5];
            let mut c_eids = Vec::new();
            for (i, &c) in rdb.convs.iter().enumerate().take(4) {
                let dst_off = ((i as i32) * gc + nf) as u64 * 2;
                c_eids.push(engine_id(&sess, hb, wb, c.cin, c.cout, plan::PlanKind::StridedXyLeaky));
                c_ms[i] = time_op(&mut sess, iters, |s| {
                    s.conv(s.cat_buf + dst_off, s.cat_buf, hb, wb, c, plan::PlanKind::StridedXyLeaky, s.weights + c.bias_half as u64)
                })?;
            }
            let c5 = rdb.convs[4];
            c_eids.push(engine_id(&sess, hb, wb, c5.cin, c5.cout, plan::PlanKind::Unfused));
            c_ms[4] = time_op(&mut sess, iters, |s| {
                s.conv(s.conv5_buf, s.cat_buf, hb, wb, c5, plan::PlanKind::Unfused, 0)
            })?;
            let rdb_res_ms = time_op(&mut sess, iters, |s| {
                let mut rx = s.cat_buf;
                let mut rs = s_cat;
                let mut cdst = 0u64;
                let mut cs = s_cat;
                let mut c5o = s.conv5_buf;
                let mut c5b = s.weights + c5.bias as u64;
                let mut nfa = nf;
                let mut pix = pb;
                let mut params: [*mut std::ffi::c_void; 8] = [
                    (&mut rx as *mut u64).cast(), (&mut rs as *mut i32).cast(),
                    (&mut cdst as *mut u64).cast(), (&mut cs as *mut i32).cast(),
                    (&mut c5o as *mut u64).cast(), (&mut c5b as *mut u64).cast(),
                    (&mut nfa as *mut i32).cast(), (&mut pix as *mut i32).cast(),
                ];
                s.launch(s.stream.raw(), KernelFn::RdbResidualNhwc, (pb * nf) >> 3, &mut params)
            })?;
            let rrdb_res_ms = time_op(&mut sess, iters, |s| {
                let mut rr = s.rrdb_buf;
                let mut cdst = s.cat_buf;
                let mut cs = s_cat;
                let mut rx = s.cat_buf;
                let mut rs = s_cat;
                let mut c5o = s.conv5_buf;
                let mut c5b = s.weights + c5.bias as u64;
                let mut nfa = nf;
                let mut pix = pb;
                let mut params: [*mut std::ffi::c_void; 9] = [
                    (&mut rr as *mut u64).cast(), (&mut cdst as *mut u64).cast(), (&mut cs as *mut i32).cast(),
                    (&mut rx as *mut u64).cast(), (&mut rs as *mut i32).cast(),
                    (&mut c5o as *mut u64).cast(), (&mut c5b as *mut u64).cast(),
                    (&mut nfa as *mut i32).cast(), (&mut pix as *mut i32).cast(),
                ];
                s.launch(s.stream.raw(), KernelFn::RrdbResidualNhwc, (pb * nf) >> 3, &mut params)
            })?;

            let mut cur_h = hb;
            let mut cur_w = wb;
            let mut n2x_ms = Vec::new();
            let mut up_ms = Vec::new();
            for (st, up) in sess.device_model.upconvs.clone().into_iter().enumerate() {
                let nm = time_op(&mut sess, iters, |s| {
                    let mut dst = s.tail_b;
                    let mut src = s.tail_a;
                    let mut n_arg = 1i32;
                    let mut ch_arg = cur_h;
                    let mut cw_arg = cur_w;
                    let mut nf_arg = nf;
                    let count = cur_h * cur_w * (nf >> 3);
                    let mut params: [*mut std::ffi::c_void; 6] = [
                        (&mut dst as *mut u64).cast(), (&mut src as *mut u64).cast(),
                        (&mut n_arg as *mut i32).cast(), (&mut ch_arg as *mut i32).cast(),
                        (&mut cw_arg as *mut i32).cast(), (&mut nf_arg as *mut i32).cast(),
                    ];
                    s.launch(s.stream.raw(), KernelFn::Nearest2xNhwc, count, &mut params)
                })?;
                cur_h *= 2;
                cur_w *= 2;
                let kind = if sess.tail_fused[st] { plan::PlanKind::FusedLeaky } else { plan::PlanKind::Unfused };
                let u_ms = time_op(&mut sess, iters, |s| {
                    s.conv(s.tail_a, s.tail_b, cur_h, cur_w, up, kind, s.weights + up.bias_half as u64)
                })?;
                let ue = engine_id(&sess, cur_h, cur_w, up.cin, up.cout, kind);
                n2x_ms.push(nm);
                up_ms.push((st, cur_h, cur_w, u_ms, ue));
            }
            let hr0 = sess.device_model.hr_conv0;
            let hr0_kind = if sess.tail_fused[sess.arch.upsample_stages] { plan::PlanKind::FusedLeaky } else { plan::PlanKind::Unfused };
            let hr0_eid = engine_id(&sess, cur_h, cur_w, hr0.cin, hr0.cout, hr0_kind);
            let hr0_ms = time_op(&mut sess, iters, |s| {
                s.conv(s.tail_b, s.tail_a, cur_h, cur_w, hr0, hr0_kind, s.weights + hr0.bias_half as u64)
            })?;
            let hr1 = sess.device_model.hr_conv1;
            let hr1_eid = engine_id(&sess, cur_h, cur_w, hr1.cin, hr1.cout, plan::PlanKind::Unfused);
            let hr1_ms = time_op(&mut sess, iters, |s| {
                s.conv(s.tail_a, s.tail_b, cur_h, cur_w, hr1, plan::PlanKind::Unfused, 0)
            })?;

            let st_in = sess.stage_in.as_ptr();
            let st_out = sess.stage_out.as_ptr();
            let graph_ms = time_op(&mut sess, 50, |s| {
                if let Some(exec) = &s.executable {
                    exec.launch(s.stream.raw())?;
                }
                Ok(())
            })?;
            let eager_ms = time_op(&mut sess, 20, |s| {
                let stream = s.stream.raw();
                s.forward(st_in, st_out, stream)
            })?;

            let rdb_convs = 69.0 * c_ms.iter().sum::<f64>();
            let res_sum = 46.0 * rdb_res_ms + 23.0 * rrdb_res_ms;
            let tail_sum = n2x_ms.iter().sum::<f64>() + up_ms.iter().map(|x| x.3).sum::<f64>() + hr0_ms + hr1_ms;
            println!("=== CUDNN STAGE PROFILE {model_path} ({h}x{w}, body {hb}x{wb}) ===");
            println!(
                "  total graph={graph_ms:.2}ms eager={eager_ms:.2}ms | sum_parts={:.2}ms",
                stem_ms + rdb_convs + res_sum + tail_sum
            );
            println!(
                "  eids(c1..5)={c_eids:?} | 69x(c1={:.3} c2={:.3} c3={:.3} c4={:.3} c5={:.3})={rdb_convs:.2}ms | res(rdb={rdb_res_ms:.3} rrdb={rrdb_res_ms:.3})={res_sum:.2}ms",
                c_ms[0], c_ms[1], c_ms[2], c_ms[3], c_ms[4]
            );
            println!(
                "  tail={tail_sum:.2}ms: n2x={n2x_ms:.3?} up={up_ms:.3?} hr0={hr0_ms:.3}(eid={hr0_eid}) hr1={hr1_ms:.3}(eid={hr1_eid})",
            );

            // Candidate sweep: compare Unfused+blr vs FusedLeaky on tail, and eid=1 vs eid=7 on RDB
            let cudnn = sess.cudnn_raw();
            let stream = sess.stream.raw();
            let limit = sess.workspace_limit as usize;
            let probe_best = |s: &mut EsrganSession, hh: i32, ww: i32, cin: usize, cout: usize, kind: plan::PlanKind, inp: u64, out: u64, wptr: u64, bptr: u64, label: &str| -> Result<()> {
                let g = umzi_cuda::CudnnConvGraph::new_strided(
                    cudnn,
                    &umzi_cuda::ConvGraphSpec {
                        shape: umzi_cuda::ConvShape { n: 1, h: hh, w: ww, cin: cin as i32, cout: cout as i32, kh: 3, kw: 3 },
                        groups: 1,
                        io_type: umzi_cuda::sys::cudnn::CUDNN_DATA_HALF,
                        fp16_compute: true,
                        layout: umzi_cuda::sys::cudnn::CUDNN_TENSOR_NHWC,
                        silu: if kind.is_fused() { umzi_cuda::SiluFusion::LeakyReluWithBias { float_bias: false } } else { umzi_cuda::SiluFusion::None },
                    },
                    kind.x_stride(s_cat as i64),
                    kind.y_stride(s_cat as i64),
                )?;
                let mut cands = g.candidates_matching(cudnn, limit, 0, |_, _| true, true)?;
                let run = umzi_cuda::CudnnConvRun { cudnn, stream, input: inp, weight: wptr, output: out, bias: if kind.is_fused() { bptr } else { 0 } };
                let mut by_eid: BTreeMap<String, (f32, usize)> = BTreeMap::new();
                for c in &mut cands {
                    let ms = umzi_cuda::time_cudnn_backend_plan(&run, &s.timing, &c.plan, c.workspace, &mut s.scratch, f32::INFINITY)?;
                    if ms.is_finite() {
                        let js = umzi_cuda::CudnnConvGraph::plan_json(&c.plan).unwrap_or_default();
                        let eid = js.split("\"engineId\":").nth(1).and_then(|x| x.split(',').next()).unwrap_or("?").to_string();
                        let e = by_eid.entry(eid).or_insert((f32::INFINITY, 0));
                        e.1 += 1;
                        if ms < e.0 { e.0 = ms; }
                    }
                }
                println!("    SWEEP {label} ({hh}x{ww} {cin}->{cout}): {by_eid:?}");
                Ok(())
            };
            let (cat_buf, tail_a, tail_b, weights) = (sess.cat_buf, sess.tail_a, sess.tail_b, sess.weights);
            for (i, &c) in rdb.convs.iter().enumerate().take(4) {
                let dst_off = ((i as i32) * gc + nf) as u64 * 2;
                probe_best(&mut sess, hb, wb, c.cin, c.cout, plan::PlanKind::StridedXyLeaky, cat_buf, cat_buf + dst_off, weights + c.weight as u64, weights + c.bias_half as u64, &format!("c{}", i+1))?;
            }
            let up0 = sess.device_model.upconvs[0];
            probe_best(&mut sess, hb*2, wb*2, up0.cin, up0.cout, plan::PlanKind::FusedLeaky, tail_b, tail_a, weights + up0.weight as u64, weights + up0.bias_half as u64, "up0_fused")?;
            probe_best(&mut sess, hb*2, wb*2, up0.cin, up0.cout, plan::PlanKind::Unfused, tail_b, tail_a, weights + up0.weight as u64, 0, "up0_unfused")?;
            let blr_up0 = time_op(&mut sess, iters, |s| s.bias_leakyrelu_nhwc(s.stream.raw(), tail_a, tail_a, weights + up0.bias as u64, nf, 0, nf, nf, (hb*2)*(wb*2)))?;
            println!("    up0 blr_only={blr_up0:.4}ms");
            probe_best(&mut sess, cur_h, cur_w, hr0.cin, hr0.cout, plan::PlanKind::FusedLeaky, tail_a, tail_b, weights + hr0.weight as u64, weights + hr0.bias_half as u64, "hr0_fused")?;
            probe_best(&mut sess, cur_h, cur_w, hr0.cin, hr0.cout, plan::PlanKind::Unfused, tail_a, tail_b, weights + hr0.weight as u64, 0, "hr0_unfused")?;
            let blr_hr0 = time_op(&mut sess, iters, |s| s.bias_leakyrelu_nhwc(s.stream.raw(), tail_b, tail_b, weights + hr0.bias as u64, nf, 0, nf, nf, cur_h*cur_w))?;
            println!("    hr0 blr_only={blr_hr0:.4}ms");
            probe_best(&mut sess, cur_h, cur_w, hr1.cin, hr1.cout, plan::PlanKind::Unfused, tail_b, tail_a, weights + hr1.weight as u64, 0, "hr1_unfused")?;
        }
        Ok(())
    }
}
