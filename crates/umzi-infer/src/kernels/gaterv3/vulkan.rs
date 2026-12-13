//! GateRV3 Vulkan session: one recorded command buffer per prepared shape, replayed per call.
//! Ported from the C++ `native/vulkan/kernels/gaterv3/runner.cpp` on the vulkanic-ash branch.

use std::time::Instant;

use half::f16;
use umzi_common::model::{Dtype, IoDesc, TensorDesc};
use umzi_common::{ModelInfo, ModelPackage, Precision, Shape, TilingConstraints, TilingOptions};
use umzi_cuda::sys::cuda::CUstream;
use umzi_vulkan::ash::vk;
use umzi_vulkan::{Buffer, Check, Context, NVIDIA_VENDOR, VulkanError, shaders};

use super::network::{GateShape, ModelFile, OpKind};
use crate::error::{InferError, Result, vk_err};
use crate::kernel::KernelSession;
use crate::kernels::flag_option;
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;
use crate::vulkan_tiler::{ModelBatch, VulkanTiler};

/// Push constants shared by every GateRV3 shader (`schedule.glsl`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Push {
    offsets: [i32; 4],
    channels: [i32; 4],
    weights: [i32; 4],
    output_offset: i32,
    output_channels: i32,
    h: i32,
    w: i32,
    batch: i32,
    kind: i32,
    input_h: i32,
    input_w: i32,
    kernel_size: i32,
    channel_offset: i32,
    mixed: i32,
    scratch: i32,
}
const _: () = assert!(size_of::<Push>() == 96);

impl Push {
    fn bytes(&self) -> &[u8] {
        // SAFETY: `Push` is `repr(C)` and made only of `i32`s, so it has no padding.
        unsafe { std::slice::from_raw_parts((self as *const Self).cast(), size_of::<Self>()) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pipe {
    Convolution,
    ConvolutionSpatial,
    ConvolutionSilu,
    Elementwise,
    Reduction,
    Attention,
    SpatialMean,
    Norm,
    LocalGate,
    InceptionGate,
    Winograd,
    WinogradSilu,
    Projection,
    MatrixSpatial,
    MatrixSilu,
    MatrixProjection,
    /// `conv_gemm.comp` with BN = 8 << (index - Gemm8), then the SiLU variants.
    Gemm8,
    Gemm16,
    Gemm32,
    Gemm64,
    Gemm8Silu,
    Gemm16Silu,
    Gemm32Silu,
    Gemm64Silu,
    /// `pointwise.comp`: element.comp's per-element kinds, four channels per invocation.
    Pointwise,
    /// `norm_quartet.comp`: RMSNorm and fused residual norm without subgroup operations.
    NormQuartet,
    /// `local_quartet.comp`: the local gate four channels per invocation.
    LocalQuartet,
    /// `inception_quartet.comp`: the Inception gate four channels per invocation.
    InceptionQuartet,
    /// `conv_coopmat.comp`, then its SiLU variant.
    Coopmat,
    CoopmatSilu,
    /// `conv_coopmat.comp` with 128-pixel × 32-channel tiles, for 32-channel outputs.
    CoopmatNarrow,
    CoopmatNarrowSilu,
    /// `inception_tiled.comp`: band convolutions staged per 16 × 16 tile.
    InceptionTiled,
    WinogradSpan,
    /// `conv_coopmat_halo.comp`: 3×3 on 8 × 16-pixel tiles staged once per chunk.
    Halo,
    HaloSilu,
}
const PIPELINE_COUNT: usize = Pipe::HaloSilu as usize + 1;
const GEMM_PIPES: [Pipe; 8] = [
    Pipe::Gemm8,
    Pipe::Gemm16,
    Pipe::Gemm32,
    Pipe::Gemm64,
    Pipe::Gemm8Silu,
    Pipe::Gemm16Silu,
    Pipe::Gemm32Silu,
    Pipe::Gemm64Silu,
];

/// Accumulator rows per subgroup in `conv_coopmat.comp`: BM = 2048 · rows / BN.
fn coopmat_rows(o: Options) -> u32 {
    if o.coopmat_fp16_accumulation() { 4 } else { 2 }
}

/// Kernel paths in declaration order, reported in the session diagnostics. Only
/// `PUBLIC_OPTIONS` can be set; the rest are chosen from the device's capabilities.
const OPTION_NAMES: [&str; 21] = [
    "reference",
    "profile",
    "fast_convolution",
    "fp16_storage",
    "fuse_silu",
    "subgroup_norm",
    "fuse_residual_norm",
    "chunked_mean",
    "paired_gates",
    "half2_convolution",
    "tiled_projection",
    "cooperative_matrix",
    "matrix_projection",
    "winograd_convolution",
    "winograd_input_reuse",
    "gemm_convolution",
    "coopmat_convolution",
    "coopmat_narrow",
    "tiled_inception",
    "fp16_accumulation",
    "coopmat_fp16_accumulation",
];
/// `reference` keeps only the scalar kernels; `cooperative_matrix=0` forces the path of GPUs
/// without cooperative matrices; `fp16_accumulation=1` trades precision for speed (FP16
/// accumulation, plus halo 3×3 and taller tiles in the cooperative-matrix kernels).
const PUBLIC_OPTIONS: [&str; 4] = [
    "reference",
    "profile",
    "cooperative_matrix",
    "fp16_accumulation",
];

#[derive(Clone, Copy)]
struct Options {
    values: [bool; OPTION_NAMES.len()],
}

macro_rules! option_accessors {
    ($($name:ident = $index:expr),* $(,)?) => {
        impl Options {
            $(
                fn $name(&self) -> bool { self.values[$index] }
            )*
        }
    };
}
option_accessors!(
    profile = 1,
    fast_convolution = 2,
    fp16_storage = 3,
    fuse_silu = 4,
    subgroup_norm = 5,
    fuse_residual_norm = 6,
    chunked_mean = 7,
    paired_gates = 8,
    half2_convolution = 9,
    tiled_projection = 10,
    cooperative_matrix = 11,
    matrix_projection = 12,
    winograd_convolution = 13,
    winograd_input_reuse = 14,
    gemm_convolution = 15,
    coopmat_convolution = 16,
    coopmat_narrow = 17,
    tiled_inception = 18,
    fp16_accumulation = 19,
    coopmat_fp16_accumulation = 20,
);

impl Options {
    fn read(options: &SessionOptions) -> Result<Self> {
        // Every path starts on except the public opt-ins; unsupported paths are disabled later.
        let mut values = [true; OPTION_NAMES.len()];
        values[0] = false;
        values[1] = false;
        values[19] = false;
        for (name, &value) in &options.kernel_options {
            let Some(index) = OPTION_NAMES
                .iter()
                .position(|n| n == name)
                .filter(|_| PUBLIC_OPTIONS.contains(&name.as_str()))
            else {
                return Err(InferError::InvalidArgument(format!(
                    "Unknown Vulkan GateRV3 option: {name} (expected one of {})",
                    PUBLIC_OPTIONS.join(", ")
                )));
            };
            values[index] = flag_option("Vulkan GateRV3 option", name, value)?;
        }
        Ok(Self { values })
    }

    fn set(&mut self, index: usize, value: bool) {
        self.values[index] = value;
    }
}

const MEAN_PROJECTION: i32 = 18;
const CONV3_STAGE: usize = 19;
const FUSED_NORM_STAGE: usize = 20;
const MEAN_CHUNK: i32 = 256;
const PROJECTION_TILE: i32 = 32;
const PROJECTION_DEPTH: i32 = 16;
const PROJECTION_MATRIX_WORKGROUP: u32 = 128;
const PROJECTION_MATRIX_SHARED: u32 =
    (2 * PROJECTION_TILE * PROJECTION_DEPTH * 2 + PROJECTION_TILE * PROJECTION_TILE * 4) as u32;
const MATRIX_TILE: i32 = 16;
const MATRIX_OUTPUT_TILE: i32 = 2 * MATRIX_TILE;
const WINOGRAD_TILES_PER_GROUP: i32 = 8;
const WINOGRAD_REUSE_TILES_PER_GROUP: i32 = 4;
const WINOGRAD_SHARED: u32 = 16 * 4 * (9 + 17) * 8;
const WINOGRAD_REUSE_SHARED: u32 = 4 * 4 * 32 * 8;
const WINOGRAD_FILTER_BYTES: usize = 32 * 32 * 16 * 2;
const PROFILE_NAMES: [&str; 21] = [
    "gpu_pack_ns",
    "gpu_conv1_ns",
    "gpu_rms_ns",
    "gpu_local_ns",
    "gpu_mean_ns",
    "gpu_local_skip_ns",
    "gpu_inception_ns",
    "gpu_global_skip_ns",
    "gpu_shuffle_ns",
    "gpu_concat_ns",
    "gpu_silu_ns",
    "gpu_span_ns",
    "gpu_depthwise_ns",
    "gpu_attention_ns",
    "gpu_gate_ns",
    "gpu_add_ns",
    "gpu_rgb_ns",
    "gpu_shuffle_concat_ns",
    "gpu_mean_project_ns",
    "gpu_conv3_ns",
    "gpu_fused_residual_norm_ns",
];

/// Whether `norm_quartet.comp` can run this Rms or fused residual norm.
fn quartet_norm(o: Options, push: &Push) -> bool {
    o.fp16_storage()
        && push.output_channels % 4 == 0
        && push.output_channels <= 2048
        && push.output_offset % 4 == 0
        && push.weights.iter().all(|&w| w < 0 || w % 4 == 0)
        && push
            .offsets
            .iter()
            .all(|&offset| offset < 0 || offset % 4 == 0)
}

/// Invocations per pixel in `norm_quartet.comp`; the shader computes the same value.
fn norm_threads(channels: i32) -> i32 {
    let quartets = channels / 4;
    let mut threads = 64;
    while threads > quartets || quartets % threads != 0 {
        threads >>= 1;
    }
    threads
}

/// Smallest 1×1 input depth routed to `conv_gemm.comp` (measured on RTX 3050, IDC/Original).
const GEMM_MIN_PROJECTION_DEPTH: i32 = 64;

/// Choose the widest exact channel tile, falling back to a padded tile of eight.
fn gemm_dispatch(pixels: i32, channels: i32, silu: bool) -> (Pipe, i32) {
    let index = (0..4)
        .rev()
        .find(|&i| channels % (8 << i) == 0)
        .unwrap_or(0);
    let bn = 8 << index;
    // conv_gemm.comp covers 4096 scalar outputs per workgroup.
    let groups = ceil_div(pixels, 4096 / bn) * ceil_div(channels, bn);
    (GEMM_PIPES[index + if silu { 4 } else { 0 }], groups)
}

fn ceil_div(value: i32, divisor: i32) -> i32 {
    (value - 1) / divisor + 1
}

/// Reflect padding that falls back to edge replication when the pad exceeds the image.
fn padding_index(i: i32, original: i32, padded: i32) -> i32 {
    if i < original {
        i
    } else if padded - original < original {
        2 * original - 2 - i
    } else {
        original - 1
    }
}

/// Winograd F(2×2, 3×3) filter transform G g Gᵀ for a 32→32 3×3 layer.
fn transform_winograd_filters(source: &[u8], destination: &mut [u8], row_major_output: bool) {
    const C: usize = 32;
    let load = |i: usize| f16::from_le_bytes([source[2 * i], source[2 * i + 1]]).to_f32();
    let transform = |a: f32, b: f32, c: f32| [a, (a + b + c) * 0.5, (a - b + c) * 0.5, c];
    for out in 0..C {
        for input in 0..C {
            let rows: [[f32; 4]; 3] = std::array::from_fn(|y| {
                let base = (out * 9 + y * 3) * C + input;
                transform(load(base), load(base + C), load(base + 2 * C))
            });
            for x in 0..4 {
                let column = transform(rows[0][x], rows[1][x], rows[2][x]);
                for (y, &value) in column.iter().enumerate() {
                    let index = if row_major_output {
                        ((y * C + input) * C + out) * 4 + x
                    } else {
                        (out * C + input) * 16 + y * 4 + x
                    };
                    destination[2 * index..2 * index + 2]
                        .copy_from_slice(&f16::from_f32(value).to_le_bytes());
                }
            }
        }
    }
}

fn ms_since(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

/// Per-shape resources: arena, staging, descriptor set and the recorded command buffer.
struct Prepared {
    device: umzi_vulkan::ash::Device,
    pool: vk::CommandPool,
    shape: GateShape,
    arena: Buffer,
    staging: Buffer,
    descriptor_pool: vk::DescriptorPool,
    command: vk::CommandBuffer,
    /// The model's dispatches as a secondary command buffer: `command` wraps it in
    /// the staging copies, and the page tiler runs it once per batch.
    core: vk::CommandBuffer,
    arena_bytes: u64,
    output_offset: u64,
    queries: vk::QueryPool,
    dispatch_stages: Vec<usize>,
    timestamps: Vec<u64>,
    durations: [i64; PROFILE_NAMES.len()],
    durations_valid: bool,
    rgb_bytes: usize,
    activation_bytes: usize,
    scratch_bytes: usize,
    allocation_ms: f64,
    recording_ms: f64,
    dispatch_count: i64,
}

impl Drop for Prepared {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for command in [self.command, self.core] {
                if command != vk::CommandBuffer::null() {
                    self.device.free_command_buffers(self.pool, &[command]);
                }
            }
            self.device.destroy_query_pool(self.queries, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
        }
    }
}

pub struct Gaterv3VulkanSession {
    // Field order is drop order: per-shape state and buffers before the device.
    tiler: Option<VulkanTiler>,
    prepared: Option<Prepared>,
    /// Recorded tile shapes of the last tiled page other than `prepared`'s.
    tile_models: Vec<Prepared>,
    weights: Buffer,
    descriptor_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline_cache: vk::PipelineCache,
    pipelines: [vk::Pipeline; PIPELINE_COUNT],
    model: ModelFile,
    device_description: String,
    precision: Precision,
    timestamp_bits: u32,
    options: Options,
    winograd_weights: Vec<i32>,
    context: Context,
}

impl Drop for Gaterv3VulkanSession {
    fn drop(&mut self) {
        self.tiler = None;
        self.prepared = None;
        self.tile_models.clear();
        let device = self.context.device();
        unsafe {
            let _ = device.device_wait_idle();
            for &pipeline in &self.pipelines {
                device.destroy_pipeline(pipeline, None);
            }
            device.destroy_pipeline_cache(self.pipeline_cache, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.descriptor_layout, None);
        }
    }
}

impl Gaterv3VulkanSession {
    pub fn open(package: &ModelPackage, config: &SessionOptions) -> Result<Self> {
        let model = ModelFile::parse(package)?;
        let precision = config.precision;
        let mut options = Options::read(config)?;
        let fp16_math = precision == Precision::Fp16;
        // Options that cannot apply are ignored: the scalar reference kernels have no FP16
        // arithmetic, and FP16 accumulation needs FP16 precision.
        if options.values[0] && !fp16_math {
            options.values[2..].fill(false);
        }
        options.set(0, options.values[0] && !fp16_math);
        options.set(19, options.fp16_accumulation() && fp16_math);

        let mut context = Context::open_instance().map_err(vk_err)?;
        let adapters = context.adapters().map_err(vk_err)?;
        let selected = usize::try_from(config.device_id)
            .ok()
            .and_then(|i| adapters.get(i))
            .ok_or_else(|| {
                InferError::InvalidArgument(
                    "Vulkan device index is out of range; enumerate Vulkan GPU devices first"
                        .into(),
                )
            })?;
        let timestamp_bits = selected.timestamp_bits;
        options.set(1, options.profile() && timestamp_bits != 0);
        let device = &selected.info;
        if fp16_math && !device.shader_float16 {
            return Err(InferError::InvalidArgument(
                "Vulkan FP16 arithmetic requires shaderFloat16".into(),
            ));
        }
        options.set(
            3,
            options.fp16_storage()
                && precision != Precision::Fp32
                && device.shader_float16
                && device.storage_buffer16,
        );
        options.set(19, options.fp16_accumulation() && options.fp16_storage());
        options.set(
            9,
            options.half2_convolution() && fp16_math && options.fp16_storage(),
        );
        options.set(
            10,
            options.tiled_projection() && options.half2_convolution(),
        );
        options.set(
            15,
            options.gemm_convolution() && options.half2_convolution(),
        );
        let matrix = options.cooperative_matrix()
            && fp16_math
            && options.fp16_storage()
            && context
                .supports_fp16_matrix(selected, MATRIX_TILE as u32, false)
                .map_err(vk_err)?;
        options.set(11, matrix);
        options.set(16, options.coopmat_convolution() && matrix);
        let half_matrix = options.fp16_accumulation()
            && options.coopmat_convolution()
            && context
                .supports_fp16_matrix(selected, MATRIX_TILE as u32, true)
                .map_err(vk_err)?;
        options.set(20, half_matrix);
        options.set(
            17,
            options.coopmat_narrow() && options.coopmat_convolution(),
        );
        options.set(5, options.subgroup_norm() && selected.subgroup32_arithmetic);
        // norm_quartet.comp fuses without subgroups on FP16 storage.
        options.set(
            6,
            options.fuse_residual_norm() && (options.subgroup_norm() || options.fp16_storage()),
        );
        options.set(4, options.fuse_silu() && options.fast_convolution());
        context
            .open_device(
                selected,
                options.fp16_storage(),
                fp16_math || options.fp16_storage(),
                options.cooperative_matrix(),
            )
            .map_err(vk_err)?;
        let device_description = format!(
            "{} / {} {}",
            device.device_name, device.driver_name, device.driver_info
        );
        let limits = context.limits;
        options.set(
            12,
            options.matrix_projection()
                && options.cooperative_matrix()
                && options.tiled_projection()
                && device.vendor_id == NVIDIA_VENDOR
                && limits.max_compute_work_group_invocations >= PROJECTION_MATRIX_WORKGROUP
                && limits.max_compute_work_group_size[0] >= PROJECTION_MATRIX_WORKGROUP
                && limits.max_compute_shared_memory_size >= PROJECTION_MATRIX_SHARED,
        );
        let shared_needed = if options.fast_convolution() {
            4224
        } else {
            4096
        };
        if limits.max_compute_work_group_invocations < 64
            || limits.max_compute_work_group_size[0] < 64
            || limits.max_compute_work_group_size[1] < 8
            || limits.max_compute_shared_memory_size < shared_needed
            || limits.max_push_constants_size < size_of::<Push>() as u32
            || limits.max_per_stage_descriptor_storage_buffers
                < if options.fp16_storage() { 3 } else { 2 }
        {
            return Err(InferError::InvalidArgument(
                "Vulkan GPU does not meet GateRV3 compute limits".into(),
            ));
        }

        let winograd_base = fp16_math && options.fp16_storage();
        let reuse_ok = winograd_base
            && options.winograd_input_reuse()
            && limits.max_compute_work_group_invocations >= 32
            && limits.max_compute_shared_memory_size >= WINOGRAD_REUSE_SHARED;
        let legacy_ok = winograd_base
            && limits.max_compute_work_group_invocations >= 128
            && limits.max_compute_shared_memory_size >= WINOGRAD_SHARED;
        options.set(
            13,
            options.winograd_convolution() && (reuse_ok || legacy_ok),
        );
        options.set(14, options.winograd_convolution() && reuse_ok);

        let packed_bytes = (model.weight_bytes + 7) & !7;
        let mut bytes = packed_bytes;
        let mut winograd_weights = vec![-1i32; model.ops.len()];
        if options.winograd_convolution() {
            let limit = (limits.max_storage_buffer_range as usize).min(i32::MAX as usize);
            for (i, op) in model.ops.iter().enumerate() {
                if op.kind != OpKind::Conv
                    || op.x != 3
                    || model.channels(op.input[0]) != 32
                    || model.channels(op.out) != 32
                {
                    continue;
                }
                if bytes + WINOGRAD_FILTER_BYTES > limit {
                    break;
                }
                winograd_weights[i] = bytes as i32;
                bytes += WINOGRAD_FILTER_BYTES;
            }
            options.set(13, bytes > packed_bytes);
            options.set(
                14,
                options.winograd_input_reuse() && options.winograd_convolution(),
            );
        }
        if bytes > limits.max_storage_buffer_range as usize {
            return Err(InferError::OutOfMemory(
                "GateRV3 weights exceed the Vulkan storage buffer limit".into(),
            ));
        }

        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let src = vk::BufferUsageFlags::TRANSFER_SRC;
        let dst = vk::BufferUsageFlags::TRANSFER_DST;
        let weights =
            Buffer::allocate(&context, bytes as u64, storage | dst, false).map_err(vk_err)?;
        {
            let mut upload = Buffer::allocate(&context, bytes as u64, src, true).map_err(vk_err)?;
            let source = package.section(3);
            let destination = upload.mapped();
            destination[..model.weight_bytes].copy_from_slice(&source[..model.weight_bytes]);
            destination[model.weight_bytes..packed_bytes].fill(0);
            for (i, &offset) in winograd_weights.iter().enumerate() {
                if offset >= 0 {
                    let offset = offset as usize;
                    transform_winograd_filters(
                        &source[model.ops[i].weight[0] as usize..],
                        &mut destination[offset..offset + WINOGRAD_FILTER_BYTES],
                        options.winograd_input_reuse(),
                    );
                }
            }
            upload.flush().map_err(vk_err)?;
            let command = context.allocate_command().map_err(vk_err)?;
            let recorded = (|| {
                context.begin(command, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;
                let copy = [vk::BufferCopy::default().size(bytes as u64)];
                let device = context.device();
                unsafe { device.cmd_copy_buffer(command, upload.handle, weights.handle, &copy) };
                context.barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                );
                unsafe { device.end_command_buffer(command) }
                    .check("Finish Vulkan weight upload commands")?;
                context.submit(command)
            })();
            context.free_command(command);
            recorded.map_err(vk_err)?;
        }

        let device = context.device();
        let binding_count = if options.fp16_storage() { 3 } else { 2 };
        let bindings: Vec<_> = (0..binding_count)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let descriptor_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .check("Create Vulkan descriptor layout")
        .map_err(vk_err)?;
        let mut session = Self {
            tiler: None,
            prepared: None,
            tile_models: Vec::new(),
            weights,
            descriptor_layout,
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline_cache: vk::PipelineCache::null(),
            pipelines: [vk::Pipeline::null(); PIPELINE_COUNT],
            model,
            device_description,
            precision,
            timestamp_bits,
            options,
            winograd_weights,
            context,
        };
        session.build_pipelines(fp16_math).map_err(vk_err)?;
        Ok(session)
    }

    fn build_pipelines(&mut self, fp16_math: bool) -> umzi_vulkan::Result<()> {
        let context = &self.context;
        let device = context.device();
        let constants = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<Push>() as u32)];
        let layouts = [self.descriptor_layout];
        self.pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&constants),
                None,
            )
        }
        .check("Create Vulkan pipeline layout")?;
        self.pipeline_cache =
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .check("Create Vulkan in-memory pipeline cache")?;

        let o = self.options;
        let half = o.fp16_storage();
        let pick =
            |half_code: &'static [u8], code: &'static [u8]| if half { half_code } else { code };
        let entry = |id: u32| {
            vk::SpecializationMapEntry::default()
                .constant_id(id)
                .offset(id * 4)
                .size(4)
        };
        let entries = [entry(0), entry(1)];
        let spatial: [u32; 2] = [1, 0];
        let silu: [u32; 2] = [1, 1];
        let as_bytes = |v: &[u32; 2]| -> [u8; 8] {
            let mut b = [0u8; 8];
            b[..4].copy_from_slice(&v[0].to_ne_bytes());
            b[4..].copy_from_slice(&v[1].to_ne_bytes());
            b
        };
        let spatial_bytes = as_bytes(&spatial);
        let silu_bytes = as_bytes(&silu);
        let specialize = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&spatial_bytes);
        let specialize_silu = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&silu_bytes);
        // Constant 1 (SiLU epilogue) alone, read from offset 4 of the data.
        let epilogue = vk::SpecializationInfo::default()
            .map_entries(&entries[1..])
            .data(&silu_bytes);

        let mut build = |pipe: Pipe, code: &[u8], spec: Option<&vk::SpecializationInfo>| {
            // Cooperative-matrix shaders index four 32-wide subgroups.
            let subgroup32 = matches!(
                pipe,
                Pipe::MatrixSpatial
                    | Pipe::MatrixSilu
                    | Pipe::MatrixProjection
                    | Pipe::Coopmat
                    | Pipe::CoopmatSilu
                    | Pipe::CoopmatNarrow
                    | Pipe::Halo
                    | Pipe::HaloSilu
                    | Pipe::CoopmatNarrowSilu
            );
            self.pipelines[pipe as usize] = context.create_pipeline(
                self.pipeline_layout,
                self.pipeline_cache,
                code,
                spec,
                subgroup32,
            )?;
            umzi_vulkan::Result::Ok(())
        };
        if !o.fast_convolution() {
            build(
                Pipe::Convolution,
                pick(shaders::GATERV3_CONV_HALF, shaders::GATERV3_CONV),
                None,
            )?;
        } else {
            let mut code = pick(shaders::GATERV3_CONV_FAST_HALF, shaders::GATERV3_CONV_FAST);
            if fp16_math {
                code = pick(
                    shaders::GATERV3_CONV_NATIVE_HALF,
                    shaders::GATERV3_CONV_NATIVE_HALF_FP32_STORAGE,
                );
            }
            if o.half2_convolution() {
                code = shaders::GATERV3_CONV_HALF2;
            }
            build(Pipe::Convolution, code, None)?;
            build(Pipe::ConvolutionSpatial, code, Some(&specialize))?;
            if o.fuse_silu() {
                build(Pipe::ConvolutionSilu, code, Some(&specialize_silu))?;
            }
            if o.tiled_projection() {
                build(Pipe::Projection, shaders::GATERV3_PROJECTION, None)?;
            }
            if o.matrix_projection() {
                build(
                    Pipe::MatrixProjection,
                    shaders::GATERV3_PROJECTION_MATRIX,
                    None,
                )?;
            }
            if o.cooperative_matrix() {
                build(Pipe::MatrixSpatial, shaders::GATERV3_CONV_MATRIX, None)?;
                if o.fuse_silu() {
                    build(
                        Pipe::MatrixSilu,
                        shaders::GATERV3_CONV_MATRIX,
                        Some(&epilogue),
                    )?;
                }
            }
            let coopmat = if o.coopmat_fp16_accumulation() {
                shaders::GATERV3_CONV_COOPMAT_FULL_HALF
            } else {
                shaders::GATERV3_CONV_COOPMAT
            };
            // Constants 1 (SiLU epilogue), 2 (BN) and 3 (accumulator rows per subgroup).
            let coopmat_entries = [1, 2, 3].map(|id| {
                vk::SpecializationMapEntry::default()
                    .constant_id(id)
                    .offset(4 * (id - 1))
                    .size(4)
            });
            let mut coopmat_pipes = Vec::new();
            if o.coopmat_convolution() {
                coopmat_pipes.extend([(Pipe::Coopmat, 0u32, 64u32), (Pipe::CoopmatSilu, 1, 64)]);
            }
            if o.coopmat_narrow() {
                coopmat_pipes.extend([
                    (Pipe::CoopmatNarrow, 0, 32),
                    (Pipe::CoopmatNarrowSilu, 1, 32),
                ]);
            }
            // With cooperative matrices, FP16 accumulation stays in their kernels: in the
            // small portable GEMM layers it costs 3.5 dB for no measurable speed (RTX 3050).
            let portable_half = o.fp16_accumulation() && !o.cooperative_matrix();
            if o.coopmat_fp16_accumulation() {
                let halo = shaders::GATERV3_CONV_COOPMAT_HALO_FULL_HALF;
                build(Pipe::Halo, halo, None)?;
                build(Pipe::HaloSilu, halo, Some(&epilogue))?;
            }
            for (pipe, silu, bn) in coopmat_pipes {
                // Narrow tiles stay at two rows: four lose occupancy.
                let rows = if bn == 64 { coopmat_rows(o) } else { 2 };
                let data: Vec<u8> = [silu, bn, rows]
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect();
                let info = vk::SpecializationInfo::default()
                    .map_entries(&coopmat_entries)
                    .data(&data);
                build(pipe, coopmat, Some(&info))?;
            }
            if o.gemm_convolution() {
                for (i, &pipe) in GEMM_PIPES.iter().enumerate() {
                    let bn = 8u32 << (i % 4);
                    let data: Vec<u8> = [bn, u32::from(i >= 4)]
                        .iter()
                        .flat_map(|v| v.to_ne_bytes())
                        .collect();
                    let info = vk::SpecializationInfo::default()
                        .map_entries(&entries)
                        .data(&data);
                    let code = if portable_half {
                        shaders::GATERV3_CONV_GEMM_FULL_HALF
                    } else {
                        shaders::GATERV3_CONV_GEMM
                    };
                    build(pipe, code, Some(&info))?;
                }
            }
            if o.winograd_convolution() {
                let code = if o.winograd_input_reuse() && portable_half {
                    shaders::GATERV3_CONV_WINOGRAD_REUSE_FULL_HALF
                } else if o.winograd_input_reuse() {
                    shaders::GATERV3_CONV_WINOGRAD_REUSE
                } else {
                    shaders::GATERV3_CONV_WINOGRAD
                };
                build(Pipe::Winograd, code, None)?;
                if o.fuse_silu() {
                    build(Pipe::WinogradSilu, code, Some(&epilogue))?;
                }
                if o.winograd_input_reuse() {
                    let code = if portable_half {
                        shaders::GATERV3_CONV_WINOGRAD_REUSE_SPAN_FULL_HALF
                    } else {
                        shaders::GATERV3_CONV_WINOGRAD_REUSE_SPAN
                    };
                    build(Pipe::WinogradSpan, code, None)?;
                }
            }
        }
        if o.chunked_mean() {
            build(
                Pipe::SpatialMean,
                pick(shaders::GATERV3_MEAN_FAST_HALF, shaders::GATERV3_MEAN_FAST),
                None,
            )?;
        }
        if o.paired_gates() {
            let gates = pick(shaders::GATERV3_GATES_HALF, shaders::GATERV3_GATES);
            build(Pipe::LocalGate, gates, None)?;
            build(
                Pipe::InceptionGate,
                pick(shaders::GATERV3_INCEPTION_HALF, shaders::GATERV3_INCEPTION),
                None,
            )?;
        }
        if o.subgroup_norm() {
            build(
                Pipe::Norm,
                pick(shaders::GATERV3_NORM_FAST_HALF, shaders::GATERV3_NORM_FAST),
                None,
            )?;
        }
        build(
            Pipe::Elementwise,
            pick(shaders::GATERV3_ELEMENT_HALF, shaders::GATERV3_ELEMENT),
            None,
        )?;
        if half {
            build(Pipe::Pointwise, shaders::GATERV3_POINTWISE, None)?;
            build(Pipe::NormQuartet, shaders::GATERV3_NORM_QUARTET, None)?;
            build(Pipe::LocalQuartet, shaders::GATERV3_LOCAL_QUARTET, None)?;
            build(
                Pipe::InceptionQuartet,
                shaders::GATERV3_INCEPTION_QUARTET,
                None,
            )?;
            if o.tiled_inception() {
                build(Pipe::InceptionTiled, shaders::GATERV3_INCEPTION_TILED, None)?;
            }
        }
        build(
            Pipe::Reduction,
            pick(shaders::GATERV3_REDUCE_HALF, shaders::GATERV3_REDUCE),
            None,
        )?;
        build(
            Pipe::Attention,
            pick(shaders::GATERV3_ATTENTION_HALF, shaders::GATERV3_ATTENTION),
            None,
        )?;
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

    fn element_bytes(&self) -> usize {
        if self.options.fp16_storage() { 2 } else { 4 }
    }

    fn prepare(&mut self, shape: GateShape) -> Result<()> {
        let padded = self.model.padded(shape);
        if self.prepared.as_ref().is_some_and(|p| p.shape == padded) {
            return Ok(());
        }
        self.prepared = None;
        self.prepared = Some(self.record_shape(padded, self.options.profile())?);
        Ok(())
    }

    fn record_shape(&self, padded: GateShape, profile: bool) -> Result<Prepared> {
        self.record(padded, profile).map_err(|e| match e {
            Recorded::Vulkan(e) => vk_err(e),
            Recorded::Infer(e) => e,
        })
    }

    fn record(&self, padded: GateShape, profile: bool) -> std::result::Result<Prepared, Recorded> {
        let started = Instant::now();
        let context = &self.context;
        let device = context.device();
        let o = self.options;
        let element_bytes = self.element_bytes();
        let resolved = self.model.resolve_with(padded, element_bytes, false)?;
        let n = padded.n;
        let rgb_bytes = padded.rgb_bytes(false) as usize;
        let mut scratch_bytes = if o.chunked_mean() {
            0
        } else {
            n as usize * 256 * element_bytes
        };
        let mut uses = vec![0i32; resolved.tensors.len()];
        for op in &self.model.ops {
            if o.chunked_mean() && op.kind == OpKind::MeanProject {
                let input = resolved.tensors[op.input[0] as usize];
                scratch_bytes = scratch_bytes.max(
                    n as usize
                        * ceil_div(input.pixels(), MEAN_CHUNK) as usize
                        * input.c as usize
                        * 4,
                );
            }
            for &id in &op.input {
                if id >= 0 {
                    uses[id as usize] += 1;
                }
            }
        }
        let bytes = rgb_bytes * 2 + resolved.arena_bytes + scratch_bytes;
        if bytes > context.limits.max_storage_buffer_range as usize || bytes > i32::MAX as usize {
            return Err(InferError::OutOfMemory(
                "GateRV3 activations exceed the Vulkan storage buffer limit; try a smaller tile or batch"
                    .into(),
            )
            .into());
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let arena = Buffer::allocate(context, bytes as u64, usage, false)?;
        let staging = Buffer::allocate(
            context,
            (rgb_bytes * 2) as u64,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            true,
        )?;
        let descriptor_count: u32 = if o.fp16_storage() { 3 } else { 2 };
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(descriptor_count)];
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .check("Create Vulkan descriptor pool")?;
        let mut plan = Prepared {
            device: device.clone(),
            pool: context.pool,
            shape: padded,
            arena,
            staging,
            descriptor_pool,
            command: vk::CommandBuffer::null(),
            core: vk::CommandBuffer::null(),
            arena_bytes: bytes as u64,
            output_offset: (rgb_bytes + resolved.arena_bytes) as u64,
            queries: vk::QueryPool::null(),
            dispatch_stages: Vec::new(),
            timestamps: Vec::new(),
            durations: [0; PROFILE_NAMES.len()],
            durations_valid: false,
            rgb_bytes,
            activation_bytes: resolved.arena_bytes,
            scratch_bytes,
            allocation_ms: 0.0,
            recording_ms: 0.0,
            dispatch_count: 0,
        };
        let layouts = [self.descriptor_layout];
        let set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(plan.descriptor_pool)
                    .set_layouts(&layouts),
            )
        }
        .check("Allocate Vulkan descriptor set")?[0];
        let infos = [
            [vk::DescriptorBufferInfo::default()
                .buffer(plan.arena.handle)
                .range(bytes as u64)],
            [vk::DescriptorBufferInfo::default()
                .buffer(self.weights.handle)
                .range(self.weights.bytes)],
            [vk::DescriptorBufferInfo::default()
                .buffer(plan.arena.handle)
                .range(bytes as u64)],
        ];
        let writes: Vec<_> = (0..descriptor_count as usize)
            .map(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&infos[i])
            })
            .collect();
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        plan.allocation_ms = ms_since(started);

        let recording = Instant::now();
        let command = context.allocate_command()?;
        plan.command = command;
        context.begin(command, vk::CommandBufferUsageFlags::empty())?;
        if profile {
            let count = (self.model.ops.len() * 2 + 1) as u32;
            plan.queries = unsafe {
                device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(count),
                    None,
                )
            }
            .check("Create Vulkan timestamp pool")?;
            unsafe { device.cmd_reset_query_pool(command, plan.queries, 0, count) };
        }
        let input_copy = [vk::BufferCopy::default().size(rgb_bytes as u64)];
        unsafe {
            device.cmd_copy_buffer(command, plan.staging.handle, plan.arena.handle, &input_copy)
        };
        context.barrier(
            command,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
        );
        let primary = command;
        let command = context.allocate_secondary()?;
        plan.core = command;
        let inheritance = vk::CommandBufferInheritanceInfo::default();
        // Simultaneous use: the page tiler executes it once per batch in one primary.
        unsafe {
            device.begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)
                    .inheritance_info(&inheritance),
            )
        }
        .check("Begin GateRV3 Vulkan secondary command buffer")?;
        unsafe {
            device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[set],
                &[],
            );
            if plan.queries != vk::QueryPool::null() {
                device.cmd_write_timestamp(
                    command,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    plan.queries,
                    0,
                );
            }
        }

        let output_offset = rgb_bytes + resolved.arena_bytes;
        let scratch_offset = output_offset + rgb_bytes;
        let last_tensor = resolved.tensors.len() - 1;
        let offset = |id: i32| -> i32 {
            if id <= 0 {
                id
            } else if id as usize == last_tensor {
                (output_offset / 4) as i32
            } else {
                ((rgb_bytes + resolved.tensors[id as usize].offset as usize * n as usize)
                    / element_bytes) as i32
            }
        };
        let record = |plan: &mut Prepared,
                      pipe: Pipe,
                      push: &Push,
                      groups: i32|
         -> umzi_vulkan::Result<()> {
            unsafe {
                device.cmd_bind_pipeline(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipelines[pipe as usize],
                );
                device.cmd_push_constants(
                    command,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push.bytes(),
                );
            }
            context.dispatch(command, groups as u32)?;
            plan.dispatch_count += 1;
            // The arena reuses dead tensor ranges, so order reads as well as writes.
            let rw = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
            context.barrier(
                command,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                rw,
                rw,
            );
            if plan.queries != vk::QueryPool::null() {
                let mut stage = push.kind as usize;
                if push.kind == OpKind::Conv as i32 && push.kernel_size == 3 {
                    stage = CONV3_STAGE;
                }
                if matches!(pipe, Pipe::Norm | Pipe::NormQuartet) && push.kind != OpKind::Rms as i32
                {
                    stage = FUSED_NORM_STAGE;
                }
                plan.dispatch_stages.push(stage);
                unsafe {
                    device.cmd_write_timestamp(
                        command,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        plan.queries,
                        plan.dispatch_count as u32,
                    );
                }
            }
            Ok(())
        };

        let ops = &self.model.ops;
        let mut index = 0;
        while index < ops.len() {
            let op = ops[index];
            let next = ops
                .get(index + 1)
                .filter(|next| next.input[0] == op.out)
                .copied();
            let input = resolved.tensors[op.input[0] as usize];
            let out = resolved.tensors[op.out as usize];
            let mut push = Push::default();
            for j in 0..4 {
                let id = op.input[j];
                push.offsets[j] = offset(id);
                push.channels[j] = if id >= 0 {
                    resolved.tensors[id as usize].c
                } else {
                    0
                };
                if j < 3 {
                    push.weights[j] = op.weight[j];
                }
            }
            push.output_offset = offset(op.out);
            push.output_channels = out.c;
            push.h = out.h;
            push.w = out.w;
            push.batch = n;
            push.kind = op.kind as i32;
            push.input_h = input.h;
            push.input_w = input.w;
            push.kernel_size = op.x;
            push.channel_offset = op.y;
            push.mixed = i32::from(self.precision != Precision::Fp32);
            push.scratch =
                (scratch_offset / if o.chunked_mean() { 4 } else { element_bytes }) as i32;
            let pixels = n * out.pixels();
            let elements = n * out.elements();
            match op.kind {
                OpKind::Conv
                    if o.coopmat_fp16_accumulation()
                        && op.x == 3
                        && input.c - op.y >= 32
                        && (input.c - op.y) % 32 == 0
                        && out.c % 32 == 0
                        && input.c % 4 == 0
                        && (push.offsets[0] + op.y) % 4 == 0
                        && push.output_offset % 4 == 0 =>
                {
                    let mut silu = false;
                    if o.fuse_silu()
                        && let Some(next) = next
                        && next.kind == OpKind::Silu
                        && uses[op.out as usize] == 1
                        && offset(next.out) % 4 == 0
                    {
                        silu = true;
                        push.output_offset = offset(next.out);
                        index += 1;
                    }
                    let pipe = if silu { Pipe::HaloSilu } else { Pipe::Halo };
                    let groups = n * ceil_div(out.h, 8) * ceil_div(out.w, 16) * (out.c / 32);
                    record(&mut plan, pipe, &push, groups)?;
                }
                OpKind::Conv
                    if o.coopmat_narrow()
                        && out.c == 32
                        && input.c - op.y >= 32
                        && (input.c - op.y) % 4 == 0
                        && input.c % 4 == 0
                        && (push.offsets[0] + op.y) % 4 == 0
                        && push.output_offset % 4 == 0 =>
                {
                    let mut silu = false;
                    if op.x == 3
                        && o.fuse_silu()
                        && let Some(next) = next
                        && next.kind == OpKind::Silu
                        && uses[op.out as usize] == 1
                        && offset(next.out) % 4 == 0
                    {
                        silu = true;
                        push.output_offset = offset(next.out);
                        index += 1;
                    }
                    let pipe = if silu {
                        Pipe::CoopmatNarrowSilu
                    } else {
                        Pipe::CoopmatNarrow
                    };
                    record(&mut plan, pipe, &push, ceil_div(pixels, 128))?;
                }
                OpKind::Conv
                    if o.coopmat_convolution()
                        && self.winograd_weights[index] < 0
                        // Shallow or narrow layers leave the 32-deep, 64-wide tiles half empty;
                        // GEMM and the projections are faster there (RTX 3050, both models).
                        && input.c - op.y >= 64
                        && out.c >= 64
                        && (input.c - op.y) % 4 == 0
                        && input.c % 4 == 0
                        && out.c % 4 == 0
                        && (push.offsets[0] + op.y) % 4 == 0
                        && push.output_offset % 4 == 0 =>
                {
                    let mut silu = false;
                    if op.x == 3
                        && o.fuse_silu()
                        && let Some(next) = next
                        && next.kind == OpKind::Silu
                        && uses[op.out as usize] == 1
                        && offset(next.out) % 4 == 0
                    {
                        silu = true;
                        push.output_offset = offset(next.out);
                        index += 1;
                    }
                    let pipe = if silu {
                        Pipe::CoopmatSilu
                    } else {
                        Pipe::Coopmat
                    };
                    let tile = 32 * coopmat_rows(o) as i32;
                    let groups = ceil_div(pixels, tile) * ceil_div(out.c, 64);
                    record(&mut plan, pipe, &push, groups)?;
                }
                OpKind::Conv
                    if o.gemm_convolution()
                        && self.winograd_weights[index] < 0
                        && (input.c - op.y) % 4 == 0
                        // 1×1 stays on the cooperative-matrix projection when enabled, and shallow
                        // 1×1 reductions on the tiled projection; both are faster there.
                        && (op.x == 3
                            || (!o.matrix_projection()
                                && input.c - op.y >= GEMM_MIN_PROJECTION_DEPTH))
                        && input.c % 4 == 0
                        && out.c % 4 == 0
                        && (push.offsets[0] + op.y) % 4 == 0
                        && push.output_offset % 4 == 0 =>
                {
                    let mut silu = false;
                    if op.x == 3
                        && o.fuse_silu()
                        && let Some(next) = next
                        && next.kind == OpKind::Silu
                        && uses[op.out as usize] == 1
                        && offset(next.out) % 4 == 0
                    {
                        silu = true;
                        push.output_offset = offset(next.out);
                        index += 1;
                    }
                    let (pipe, groups) = gemm_dispatch(pixels, out.c, silu);
                    record(&mut plan, pipe, &push, groups)?;
                }
                OpKind::Conv => {
                    let cin = input.c - op.y;
                    if o.tiled_projection()
                        && op.x == 1
                        && pixels % PROJECTION_TILE == 0
                        && out.c % PROJECTION_TILE == 0
                        && cin % PROJECTION_DEPTH == 0
                    {
                        let specialized = o.matrix_projection()
                            && input.c % 4 == 0
                            && (push.offsets[0] + op.y) % 4 == 0
                            && push.output_offset % 4 == 0;
                        let pipe = if specialized {
                            Pipe::MatrixProjection
                        } else {
                            Pipe::Projection
                        };
                        record(
                            &mut plan,
                            pipe,
                            &push,
                            (pixels / PROJECTION_TILE) * (out.c / PROJECTION_TILE),
                        )?;
                    } else {
                        let use_matrix = o.cooperative_matrix()
                            && op.x == 3
                            && pixels % MATRIX_TILE == 0
                            && out.c % MATRIX_OUTPUT_TILE == 0
                            && cin % MATRIX_TILE == 0
                            && input.c % 8 == 0
                            && (push.offsets[0] + op.y) % 8 == 0;
                        let transformed = if o.winograd_convolution() {
                            self.winograd_weights[index]
                        } else {
                            -1
                        };
                        let mut pipe = Pipe::Convolution;
                        if op.x == 3 && o.fast_convolution() {
                            pipe = Pipe::ConvolutionSpatial;
                            if o.fuse_silu()
                                && let Some(next) = next
                                && next.kind == OpKind::Silu
                                && uses[op.out as usize] == 1
                            {
                                pipe = Pipe::ConvolutionSilu;
                                push.output_offset = offset(next.out);
                                index += 1;
                            }
                        }
                        let silu = pipe == Pipe::ConvolutionSilu;
                        if transformed >= 0 {
                            let span = o.winograd_input_reuse()
                                && !silu
                                && next.is_some_and(|next| {
                                    next.kind == OpKind::Span
                                        && next.input[1] >= 0
                                        && uses[op.out as usize] == 1
                                        && {
                                            let skip = resolved.tensors[next.input[1] as usize];
                                            skip.h == out.h && skip.w == out.w && skip.c == out.c
                                        }
                                });
                            if span {
                                let next = next.expect("checked by the guard");
                                push.offsets[1] = offset(next.input[1]);
                                push.output_offset = offset(next.out);
                                index += 1;
                            }
                            push.weights[0] = transformed;
                            let tiles = n * ceil_div(out.h, 2) * ceil_div(out.w, 2);
                            let groups = if o.winograd_input_reuse() {
                                ceil_div(tiles, WINOGRAD_REUSE_TILES_PER_GROUP)
                            } else {
                                2 * ceil_div(tiles, WINOGRAD_TILES_PER_GROUP)
                            };
                            record(
                                &mut plan,
                                if span {
                                    Pipe::WinogradSpan
                                } else if silu {
                                    Pipe::WinogradSilu
                                } else {
                                    Pipe::Winograd
                                },
                                &push,
                                groups,
                            )?;
                        } else if use_matrix {
                            record(
                                &mut plan,
                                if silu {
                                    Pipe::MatrixSilu
                                } else {
                                    Pipe::MatrixSpatial
                                },
                                &push,
                                (pixels / MATRIX_TILE) * (out.c / MATRIX_OUTPUT_TILE),
                            )?;
                        } else {
                            record(
                                &mut plan,
                                pipe,
                                &push,
                                ceil_div(pixels, 32) * ceil_div(out.c, 32),
                            )?;
                        }
                    }
                }
                OpKind::Rms if quartet_norm(o, &push) => {
                    let groups = ceil_div(pixels, 64 / norm_threads(out.c));
                    record(&mut plan, Pipe::NormQuartet, &push, groups)?;
                }
                OpKind::Rms => {
                    if o.subgroup_norm() {
                        record(&mut plan, Pipe::Norm, &push, ceil_div(pixels, 2))?;
                    } else {
                        record(&mut plan, Pipe::Reduction, &push, pixels)?;
                    }
                }
                OpKind::MeanProject => {
                    let pipe = if o.chunked_mean() {
                        Pipe::SpatialMean
                    } else {
                        Pipe::Reduction
                    };
                    let chunks = if o.chunked_mean() {
                        ceil_div(input.pixels(), MEAN_CHUNK)
                    } else {
                        1
                    };
                    record(&mut plan, pipe, &push, n * (out.c / 8) * chunks)?;
                    push.kind = MEAN_PROJECTION;
                    let groups = if o.chunked_mean() {
                        n
                    } else {
                        ceil_div(n * out.c, 64)
                    };
                    record(&mut plan, pipe, &push, groups)?;
                }
                OpKind::Attention => {
                    let query_blocks = ceil_div(out.pixels(), 64);
                    record(&mut plan, Pipe::Attention, &push, n * 16 * query_blocks)?
                }
                OpKind::Local | OpKind::Inception => {
                    if o.paired_gates() {
                        if op.kind == OpKind::Local
                            && o.fp16_storage()
                            && out.c % 4 == 0
                            && push.offsets[0] % 4 == 0
                            && push.output_offset % 4 == 0
                            && push.weights[0] % 4 == 0
                            && push.weights[1] % 4 == 0
                        {
                            record(
                                &mut plan,
                                Pipe::LocalQuartet,
                                &push,
                                ceil_div(elements / 4, 64),
                            )?;
                        } else if op.kind == OpKind::Local {
                            record(
                                &mut plan,
                                Pipe::LocalGate,
                                &push,
                                ceil_div(elements / 2, 64),
                            )?;
                        } else {
                            let band = out.c / 12;
                            let aligned = input.c % 4 == 0
                                && push.offsets[0] % 4 == 0
                                && push.output_offset % 4 == 0
                                && push.weights[0] % 4 == 0
                                && push.weights[1] % 4 == 0;
                            // A one-quartet band (hidden 48) wins tiled; wider bands are faster
                            // on inception_quartet.comp (RTX 3050).
                            if o.tiled_inception() && o.fp16_storage() && band == 4 && aligned {
                                // Identity quartets (256 per workgroup), then one workgroup per
                                // band and 16 × 16 tile.
                                let tiles = n * ceil_div(out.h, 16) * ceil_div(out.w, 16);
                                let groups = ceil_div(pixels * (out.c - 3 * band) / 4, 256)
                                    + 3 * (band / 4) * tiles;
                                record(&mut plan, Pipe::InceptionTiled, &push, groups)?;
                            } else if o.fp16_storage()
                                // A one-quartet band (hidden 48) is faster on inception.comp.
                                && band % 4 == 0
                                && band >= 8
                                && input.c % 4 == 0
                                && push.offsets[0] % 4 == 0
                                && push.output_offset % 4 == 0
                                && push.weights[0] % 4 == 0
                                && push.weights[1] % 4 == 0
                            {
                                // Identity quartets, then each band's quartets (inception_quartet.comp).
                                let groups = ceil_div(pixels * (out.c - 3 * band) / 4, 64)
                                    + 3 * ceil_div(pixels * band / 4, 64);
                                record(&mut plan, Pipe::InceptionQuartet, &push, groups)?;
                            } else {
                                // Identity workgroups, then each band's 64-item workgroups (inception.comp).
                                let groups = ceil_div(pixels * (out.c - 3 * band), 256)
                                    + 3 * ceil_div(pixels * band, 64);
                                record(&mut plan, Pipe::InceptionGate, &push, groups)?;
                            }
                        }
                    } else {
                        record(&mut plan, Pipe::Elementwise, &push, ceil_div(elements, 64))?;
                    }
                }
                OpKind::LocalSkip | OpKind::GlobalSkip
                    if o.fuse_residual_norm()
                        && next
                            .is_some_and(|next| next.kind == OpKind::Rms && next.input[1] >= 0) =>
                {
                    let next = next.expect("checked by the guard");
                    push.offsets[3] = push.output_offset;
                    push.output_offset = offset(next.out);
                    push.weights[1] = next.weight[0];
                    push.weights[2] = next.weight[1];
                    if quartet_norm(o, &push) {
                        let groups = ceil_div(pixels, 64 / norm_threads(out.c));
                        record(&mut plan, Pipe::NormQuartet, &push, groups)?;
                    } else if o.subgroup_norm() {
                        record(&mut plan, Pipe::Norm, &push, ceil_div(pixels, 2))?;
                    } else {
                        return Err(Recorded::Infer(InferError::Unimplemented(
                            "fused residual norm needs FP16 storage alignment or subgroups",
                        )));
                    }
                    index += 1;
                }
                OpKind::LocalSkip
                | OpKind::GlobalSkip
                | OpKind::Concat
                | OpKind::Shuffle
                | OpKind::ShuffleConcat
                | OpKind::Silu
                | OpKind::Span
                | OpKind::Add
                | OpKind::Depthwise
                    if o.fp16_storage()
                        && out.c % 4 == 0
                        && push.output_offset % 4 == 0
                        // Absent inputs and weights are -1.
                        && push.weights[..2].iter().all(|&w| w < 0 || w % 4 == 0)
                        && (0..4).all(|j| {
                            push.offsets[j] < 0
                                || (push.offsets[j] % 4 == 0 && push.channels[j] % 4 == 0)
                        }) =>
                {
                    record(
                        &mut plan,
                        Pipe::Pointwise,
                        &push,
                        ceil_div(elements / 4, 64),
                    )?
                }
                _ => record(&mut plan, Pipe::Elementwise, &push, ceil_div(elements, 64))?,
            }
            index += 1;
        }
        unsafe { device.end_command_buffer(command) }
            .check("Finish GateRV3 Vulkan secondary command buffer")?;
        let command = primary;
        unsafe { device.cmd_execute_commands(command, &[plan.core]) };

        context.barrier(
            command,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        );
        let output_copy = [vk::BufferCopy::default()
            .src_offset(output_offset as u64)
            .dst_offset(rgb_bytes as u64)
            .size(rgb_bytes as u64)];
        unsafe {
            device.cmd_copy_buffer(
                command,
                plan.arena.handle,
                plan.staging.handle,
                &output_copy,
            )
        };
        context.barrier(
            command,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::HOST_READ,
        );
        unsafe { device.end_command_buffer(command) }
            .check("Finish GateRV3 Vulkan command buffer")?;
        if plan.queries != vk::QueryPool::null() {
            plan.timestamps = vec![0; plan.dispatch_count as usize + 1];
        }
        plan.recording_ms = ms_since(recording);
        Ok(plan)
    }

    fn run(&mut self, shape: GateShape, input: &[u8], output: &mut [u8]) -> Result<()> {
        self.prepare(shape)?;
        let timestamp_bits = self.timestamp_bits;
        let period = f64::from(self.context.limits.timestamp_period);
        let plan = self.prepared.as_mut().expect("prepare() records a plan");
        let padded = plan.shape;
        let rgb = plan.rgb_bytes;
        let (h, w, ph, pw) = (
            shape.h as usize,
            shape.w as usize,
            padded.h as usize,
            padded.w as usize,
        );
        let staging = plan.staging.mapped();
        if shape == padded {
            staging[..rgb].copy_from_slice(&input[..rgb]);
        } else {
            let mut dst = 0;
            for plane in 0..shape.n as usize * 3 {
                for y in 0..padded.h {
                    let row = padding_index(y, shape.h, padded.h) as usize;
                    let src = &input[(plane * h + row) * w * 4..][..w * 4];
                    staging[dst..dst + w * 4].copy_from_slice(src);
                    for x in shape.w..padded.w {
                        let sx = padding_index(x, shape.w, padded.w) as usize * 4;
                        let dx = dst + x as usize * 4;
                        staging[dx..dx + 4].copy_from_slice(&src[sx..sx + 4]);
                    }
                    dst += pw * 4;
                }
            }
        }
        plan.staging.flush().map_err(vk_err)?;
        let submitted = Instant::now();
        self.context.submit(plan.command).map_err(vk_err)?;
        if plan.queries != vk::QueryPool::null() {
            unsafe {
                plan.device.get_query_pool_results(
                    plan.queries,
                    0,
                    &mut plan.timestamps,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .check("Read Vulkan inference timestamps")
            .map_err(vk_err)?;
            let mask = u64::MAX >> (64 - timestamp_bits);
            // Some drivers report out-of-order per-dispatch samples; reject intervals
            // longer than the whole host submission window.
            let limit_ns = ms_since(submitted) * 1e6;
            plan.durations = [0; PROFILE_NAMES.len()];
            plan.durations_valid = true;
            let mut total_ns = 0.0;
            for (i, &stage) in plan.dispatch_stages.iter().enumerate() {
                let ticks = plan.timestamps[i + 1].wrapping_sub(plan.timestamps[i]) & mask;
                let ns = ticks as f64 * period;
                total_ns += ns;
                if total_ns > limit_ns {
                    plan.durations_valid = false;
                    plan.durations = [0; PROFILE_NAMES.len()];
                    break;
                }
                plan.durations[stage] += ns as i64;
            }
        }
        plan.staging.invalidate().map_err(vk_err)?;
        let result = &plan.staging.mapped()[rgb..2 * rgb];
        if shape == padded {
            output[..rgb].copy_from_slice(result);
        } else {
            let mut dst = 0;
            for plane in 0..shape.n as usize * 3 {
                for y in 0..h {
                    let src = (plane * ph + y) * pw * 4;
                    output[dst..dst + w * 4].copy_from_slice(&result[src..src + w * 4]);
                    dst += w * 4;
                }
            }
        }
        Ok(())
    }
}

/// Errors while recording a shape: Vulkan calls or shape/arena validation.
enum Recorded {
    Vulkan(VulkanError),
    Infer(InferError),
}

impl From<VulkanError> for Recorded {
    fn from(e: VulkanError) -> Self {
        Self::Vulkan(e)
    }
}

impl From<InferError> for Recorded {
    fn from(e: InferError) -> Self {
        Self::Infer(e)
    }
}

fn rgb_io(shape: Shape, bytes: u64) -> IoDesc {
    let tensor = |name| TensorDesc {
        name,
        shape,
        dtype: Dtype::Float32,
        bytes,
    };
    IoDesc {
        input: tensor("input"),
        output: tensor("output"),
    }
}

impl KernelSession for Gaterv3VulkanSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "gaterv3",
            scale: 1,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: self.model.padded(GateShape { n: 1, h: 1, w: 1 }).h,
            minimum: 1,
            internal_border: 0,
            fixed_spatial_through: 0,
        }
    }

    fn tensors(&self) -> IoDesc {
        rgb_io(
            Shape {
                rank: 4,
                dimensions: [0, 3, 0, 0],
            },
            0,
        )
    }

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        let dims = Self::checked_shape(shape)?;
        self.model.check_shape(self.model.padded(dims))?;
        Ok(rgb_io(shape, dims.rgb_bytes(false)))
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let padded = self.model.padded(Self::checked_shape(shape)?);
        let resolved = self
            .model
            .resolve_with(padded, self.element_bytes(), false)?;
        Ok(MemoryInfo {
            buffer_bytes: [
                self.weights.bytes,
                resolved.arena_bytes as u64,
                0,
                padded.rgb_bytes(false) * 4,
            ],
            device_free: 0,
            device_total: 0,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        self.prepare(Self::checked_shape(shape)?)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        self.run(Self::checked_shape(shape)?, input, output)
    }

    fn run_tiled_native(
        &mut self,
        page: PageBuffers<'_>,
        options: TilingOptions,
        variable: bool,
    ) -> Result<()> {
        let PageBuffers {
            height,
            width,
            input,
            output,
        } = page;
        let page = plan_page(
            &*self,
            height,
            width,
            input.len(),
            output.len(),
            options,
            variable,
        )?;
        // Each group shape runs on a model recorded at its padded shape; the first
        // group's is the session's own plan, the rest are kept for the next page.
        let mut shapes = Vec::new();
        for group in &page.plan.groups {
            if !shapes.iter().any(|&(s, _)| s == group.shape) {
                let padded = self.model.padded(Self::checked_shape(group.shape)?);
                shapes.push((group.shape, padded));
            }
        }
        // Profiled plans write timestamps once per submit, so tiling records its own.
        let profile = self.options.profile();
        if !profile {
            self.prepare(shapes[0].1)?;
        }
        let base_shape = self.prepared.as_ref().filter(|_| !profile).map(|p| p.shape);
        self.tile_models
            .retain(|p| Some(p.shape) != base_shape && shapes.iter().any(|&(_, s)| s == p.shape));
        for &(_, padded) in &shapes {
            if Some(padded) != base_shape && !self.tile_models.iter().any(|p| p.shape == padded) {
                let recorded = self.record_shape(padded, false)?;
                self.tile_models.push(recorded);
            }
        }
        let base = self.prepared.as_ref().filter(|_| !profile);
        let models: Vec<ModelBatch> = shapes
            .iter()
            .map(|&(shape, padded)| {
                let p = base
                    .into_iter()
                    .chain(&self.tile_models)
                    .find(|p| p.shape == padded)
                    .expect("recorded above");
                ModelBatch {
                    shape,
                    command: p.core,
                    arena: p.arena.handle,
                    arena_bytes: p.arena_bytes,
                    input_offset: 0,
                    output_offset: p.output_offset,
                    tile_h: padded.h,
                    tile_w: padded.w,
                }
            })
            .collect();
        let tiler = match &mut self.tiler {
            Some(tiler) => tiler,
            None => self.tiler.insert(VulkanTiler::new(&self.context)?),
        };
        tiler.run(&self.context, &page, &models, input, output)
    }

    fn enqueue_device(&mut self, _: Shape, _: u64, _: u64, _: CUstream) -> Result<()> {
        Err(InferError::Unimplemented(
            "CUDA device pointers on a Vulkan session; use host input",
        ))
    }

    fn session_info(&self) -> SessionInfo {
        let mut info = SessionInfo {
            cache_status: CacheStatus::Disabled,
            buffer_bytes: [self.weights.bytes, 0, 0, 0],
            ..SessionInfo::default()
        };
        if let Some(plan) = &self.prepared {
            let s = plan.shape;
            info.prepared_input = Some(Shape::nchw(s.n as u32, 3, s.h as u32, s.w as u32));
            info.buffer_bytes[1] = plan.activation_bytes as u64;
            info.buffer_bytes[2] = plan.scratch_bytes as u64;
            info.buffer_bytes[3] = 2 * plan.rgb_bytes as u64 + plan.staging.bytes;
            info.shape_setup_ms[0] = plan.allocation_ms;
            info.shape_setup_ms[3] = plan.recording_ms;
        }
        info
    }

    fn kernel_message(&self) -> String {
        format!("vulkan: {}", self.device_description)
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        let plan = self.prepared.as_ref();
        let mut out = vec![("dispatches", plan.map_or(0, |p| p.dispatch_count))];
        if self.options.profile() {
            out.push((
                "gpu_timestamps_valid",
                i64::from(plan.is_some_and(|p| p.durations_valid)),
            ));
            for (i, &name) in PROFILE_NAMES.iter().enumerate() {
                out.push((name, plan.map_or(0, |p| p.durations[i])));
            }
        }
        for (i, &name) in OPTION_NAMES.iter().enumerate() {
            out.push((name, i64::from(self.options.values[i])));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_are_public_and_opt_in() {
        let mut config = SessionOptions::default();
        let defaults = Options::read(&config).unwrap();
        assert!(!defaults.fp16_accumulation());
        assert!(defaults.cooperative_matrix());
        config.kernel_options.insert("fp16_accumulation".into(), 1);
        assert!(Options::read(&config).unwrap().fp16_accumulation());
        config.kernel_options.clear();
        config
            .kernel_options
            .insert("winograd_convolution".into(), 0);
        assert!(Options::read(&config).is_err());
    }

    #[test]
    fn gemm_dispatch_covers_full_and_partial_tiles() {
        assert_eq!(gemm_dispatch(128, 96, false), (Pipe::Gemm32, 3));
        assert_eq!(gemm_dispatch(64, 768, true), (Pipe::Gemm64Silu, 12));
        assert_eq!(gemm_dispatch(65, 64, false), (Pipe::Gemm64, 2));
        assert_eq!(gemm_dispatch(256, 16, false), (Pipe::Gemm16, 1));
        assert_eq!(gemm_dispatch(512, 8, false), (Pipe::Gemm8, 1));
        assert_eq!(gemm_dispatch(513, 12, false), (Pipe::Gemm8, 4));
    }

    #[test]
    fn padding_reflects_then_replicates() {
        assert_eq!(padding_index(3, 5, 8), 3);
        assert_eq!(padding_index(5, 5, 8), 3);
        assert_eq!(padding_index(7, 5, 8), 1);
        // Pad wider than the image: replicate the last pixel.
        assert_eq!(padding_index(4, 2, 16), 1);
    }

    #[test]
    fn winograd_identity_filter() {
        // A centre-tap filter transforms to G·e1·Gᵀ = outer([0, .5, -.5, 0]).
        let mut source = vec![0u8; 32 * 9 * 32 * 2];
        let centre = (4 * 32) * 2; // out 0, tap (1,1), in 0
        source[centre..centre + 2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        let mut dst = vec![0u8; WINOGRAD_FILTER_BYTES];
        transform_winograd_filters(&source, &mut dst, false);
        let at = |y: usize, x: usize| {
            f16::from_le_bytes([dst[2 * (y * 4 + x)], dst[2 * (y * 4 + x) + 1]]).to_f32()
        };
        let g = [0.0, 0.5, -0.5, 0.0];
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(at(y, x), g[y] * g[x]);
            }
        }
    }
}
