//! Scalar Vulkan execution for model families with planar FP32 activations.
//! Each graph step writes a new tensor. Offsets become concrete after liveness analysis.
use crate::error::{InferError, Result, vk_err};
use crate::kernel::KernelSession;
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;
use crate::vulkan_tiler::{ModelBatch, VulkanTiler};
use umzi_common::model::{Dtype, IoDesc, TensorDesc};
use umzi_common::{ModelFamily, ModelInfo, ModelPackage, Shape, TilingConstraints, TilingOptions};
use umzi_cuda::sys::cuda::CUstream;
use umzi_vulkan::ash::vk;
use umzi_vulkan::{Buffer, Check, Context};

#[derive(Clone, Copy)]
pub(in crate::kernels) struct Tensor {
    id: usize,
    pub c: i32,
    pub h: i32,
    pub w: i32,
}

// Bits select storage, grouping and bias in baseline.glsl.
#[repr(i32)]
#[derive(Clone, Copy)]
pub(in crate::kernels) enum FilterLayout {
    Oihw = 0,
    Ohwi = 1,
    HalfOhwi = 3,
    Depthwise = 4,
    NoBias = 8,
    ChannelPairs = 16,
}

struct Step {
    inputs: Vec<Tensor>,
    push: [i32; 24],
}
pub(in crate::kernels) struct Graph {
    n: i32,
    steps: Vec<Step>,
}
impl Graph {
    pub fn op(
        &mut self,
        op: Op,
        inputs: &[Tensor],
        c: i32,
        h: i32,
        w: i32,
        args: &[i32],
    ) -> Tensor {
        // Push layout matches Params in baseline.glsl. Offsets are in 32-bit words.
        let mut p = [0; 24];
        let x = inputs[0];
        p[..9].copy_from_slice(&[
            op as i32,
            [self.n, c, h, w]
                .into_iter()
                .try_fold(1i32, i32::checked_mul)
                .unwrap_or(0),
            c,
            h,
            w,
            x.c,
            x.h,
            x.w,
            self.n,
        ]);
        p[14..14 + args.len()].copy_from_slice(args);
        self.steps.push(Step {
            inputs: inputs.to_vec(),
            push: p,
        });
        Tensor {
            id: self.steps.len(),
            c,
            h,
            w,
        }
    }
    pub fn map(&mut self, op: Op, inputs: &[Tensor], args: &[i32]) -> Tensor {
        let x = inputs[0];
        self.op(op, inputs, x.c, x.h, x.w, args)
    }
    pub fn conv(
        &mut self,
        x: Tensor,
        c: i32,
        k: [i32; 2],
        weight: usize,
        bias: usize,
        layout: FilterLayout,
    ) -> Tensor {
        self.op(
            Op::Conv,
            &[x],
            c,
            x.h,
            x.w,
            &[
                k[0],
                k[1],
                (weight / 4) as i32,
                (bias / 4) as i32,
                layout as i32,
            ],
        )
    }
    pub fn shuffle(&mut self, x: Tensor, s: i32, c: i32) -> Tensor {
        self.op(Op::Shuffle, &[x], c, x.h * s, x.w * s, &[s])
    }
    pub fn add(&mut self, x: Tensor, y: Tensor) -> Tensor {
        self.map(Op::Add, &[x, y], &[])
    }
    // Reuse a region only after the last consumer has been recorded.
    fn finish(self, input: Tensor, output: Tensor) -> Result<Plan> {
        let mut last = vec![0; self.steps.len() + 1];
        for (i, s) in self.steps.iter().enumerate() {
            for x in &s.inputs {
                last[x.id] = i + 1
            }
        }
        let mut offsets = vec![0];
        let mut live = vec![(0, 0, self.n * input.c * input.h * input.w)];
        let mut size = live[0].2;
        let mut pushes = Vec::new();
        for (i, s) in self.steps.into_iter().enumerate() {
            let mut p = s.push;
            if p[1] <= 0 {
                return Err(InferError::OutOfMemory(
                    "Vulkan tensor exceeds the indexing limit".into(),
                ));
            }
            live.retain(|&(id, _, _)| last[id] > i);
            let mut start = 0i32;
            for &(_, a, b) in &live {
                if a - start >= p[1] {
                    break;
                }
                start = b
            }
            let end = start
                .checked_add(p[1])
                .ok_or_else(|| InferError::OutOfMemory("Vulkan arena overflow".into()))?;
            size = size.max(end);
            live.push((i + 1, start, end));
            live.sort_by_key(|x| x.1);
            p[9] = start;
            for (slot, x) in s.inputs.iter().enumerate() {
                p[10 + slot] = offsets[x.id];
            }
            offsets.push(start);
            pushes.push(p);
        }
        Ok(Plan {
            bytes: size as u64 * 4,
            output: offsets[output.id] as u64 * 4,
            pushes,
        })
    }
}
struct Plan {
    bytes: u64,
    output: u64,
    pushes: Vec<[i32; 24]>,
}
type Forward = Box<dyn Fn(&mut Graph, Tensor) -> Tensor + Send>;
pub(in crate::kernels) struct Model {
    pub shader: &'static [u8],
    pub info: ModelInfo,
    pub constraints: TilingConstraints,
    pub forward: Forward,
}
pub(in crate::kernels) fn validate(
    package: &ModelPackage,
    config: &[u32],
    bytes: usize,
) -> Result<()> {
    if package.section(1)
        != config
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
        || !package.section(2).is_empty()
        || package.section(3).len() != bytes
        || package.section(4).len() != 32
    {
        return Err(InferError::InvalidArgument(
            "Invalid Vulkan model package".into(),
        ));
    }
    Ok(())
}
struct Prepared {
    device: umzi_vulkan::ash::Device,
    pool: vk::DescriptorPool,
    commands: vk::CommandPool,
    batch: ModelBatch,
    primary: vk::CommandBuffer,
    arena: Buffer,
    stage: Buffer,
}
impl Drop for Prepared {
    fn drop(&mut self) {
        unsafe {
            self.device
                .free_command_buffers(self.commands, &[self.batch.command, self.primary]);
            self.device.destroy_descriptor_pool(self.pool, None);
        }
    }
}
pub(in crate::kernels) struct Session {
    model: Model,
    name: String,
    prepared: Vec<Prepared>,
    tiler: Option<VulkanTiler>,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSetLayout,
    weights: Buffer,
    context: Context,
}
impl Drop for Session {
    fn drop(&mut self) {
        self.prepared.clear();
        self.tiler = None;
        let d = self.context.device();
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set, None);
        }
    }
}

impl Session {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if options.precision == umzi_common::Precision::Fp16 {
            return Err(InferError::InvalidArgument(
                "This Vulkan kernel supports mixed and fp32 with FP32 activations".into(),
            ));
        }
        if package.schema != 1 && !(package.family == ModelFamily::SMoSR && package.schema == 2)
            || !options.kernel_options.is_empty()
        {
            return Err(InferError::InvalidArgument(
                "Unsupported Vulkan schema or kernel options".into(),
            ));
        }
        let model = match package.family {
            ModelFamily::MoSR => crate::kernels::mosr::vulkan::model(package)?,
            ModelFamily::MoESR => crate::kernels::moesr::vulkan::model(package)?,
            ModelFamily::FiGSR => crate::kernels::figsr::vulkan::model(package)?,
            ModelFamily::GFISRv2 => crate::kernels::gfisrv2::vulkan::model(package)?,
            ModelFamily::GateRV2 => crate::kernels::gaterv2::vulkan::model(package)?,
            _ => unreachable!(),
        };
        let mut context = Context::open_instance().map_err(vk_err)?;
        let adapters = context.adapters().map_err(vk_err)?;
        let a = adapters
            .get(options.device_id as usize)
            .ok_or_else(|| InferError::InvalidArgument("Invalid Vulkan device".into()))?;
        context
            .open_device(a, false, false, false)
            .map_err(vk_err)?;
        let data = package.section(3);
        if data.len() > context.limits.max_storage_buffer_range as usize {
            return Err(InferError::OutOfMemory("Vulkan weight limit".into()));
        }
        let mut weights = Buffer::allocate(
            &context,
            data.len() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
        )
        .map_err(vk_err)?;
        weights.mapped().copy_from_slice(data);
        weights.flush().map_err(vk_err)?;
        let mut s = Self {
            model,
            name: a.info.device_name.clone(),
            prepared: vec![],
            tiler: None,
            pipeline: Default::default(),
            layout: Default::default(),
            set: Default::default(),
            weights,
            context,
        };
        s.init().map_err(vk_err)?;
        Ok(s)
    }
    fn init(&mut self) -> umzi_vulkan::Result<()> {
        let d = self.context.device();
        let bindings = [0, 1].map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        unsafe {
            self.set = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .check("Vulkan bindings")?;
            self.layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[self.set])
                        .push_constant_ranges(&[vk::PushConstantRange::default()
                            .stage_flags(vk::ShaderStageFlags::COMPUTE)
                            .size(96)]),
                    None,
                )
                .check("Vulkan layout")?;
        }
        self.pipeline = self.context.create_pipeline(
            self.layout,
            Default::default(),
            self.model.shader,
            None,
            false,
        )?;
        Ok(())
    }
    fn plan(&self, shape: Shape) -> Result<Plan> {
        self.describe(shape)?;
        let [n, _, h, w] = shape.dimensions.map(|v| v as i32);
        let mut g = Graph { n, steps: vec![] };
        let input = Tensor { id: 0, c: 3, h, w };
        let output = (self.model.forward)(&mut g, input);
        let p = g.finish(input, output)?;
        if p.bytes > self.context.limits.max_storage_buffer_range as u64 {
            return Err(InferError::OutOfMemory(
                "Vulkan activation limit, reduce batch or tile".into(),
            ));
        }
        Ok(p)
    }
    fn record(&self, shape: Shape, plan: Plan, io: IoDesc) -> umzi_vulkan::Result<Prepared> {
        let ctx = &self.context;
        let d = ctx.device();
        use vk::BufferUsageFlags as U;
        let arena = Buffer::allocate(
            ctx,
            plan.bytes,
            U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST,
            false,
        )?;
        let stage = Buffer::allocate(
            ctx,
            io.input.bytes.max(io.output.bytes),
            U::TRANSFER_SRC | U::TRANSFER_DST,
            true,
        )?;
        let primary = ctx.allocate_command()?;
        let command = match ctx.allocate_secondary() {
            Ok(c) => c,
            Err(e) => {
                ctx.free_command(primary);
                return Err(e);
            }
        };
        let batch = ModelBatch {
            shape,
            command,
            arena: arena.handle,
            arena_bytes: plan.bytes,
            input_offset: 0,
            output_offset: plan.output,
            tile_h: shape.dimensions[2] as i32,
            tile_w: shape.dimensions[3] as i32,
        };
        let mut p = Prepared {
            device: d.clone(),
            pool: Default::default(),
            commands: ctx.pool,
            batch,
            primary,
            arena,
            stage,
        };
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        unsafe {
            p.pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&[vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::STORAGE_BUFFER,
                            descriptor_count: 2,
                        }]),
                    None,
                )
                .check("Vulkan model pool")?;
            let set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(p.pool)
                        .set_layouts(&[self.set]),
                )
                .check("Vulkan model set")?[0];
            for (i, b) in [&p.arena, &self.weights].iter().enumerate() {
                d.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&[vk::DescriptorBufferInfo::default()
                            .buffer(b.handle)
                            .range(b.bytes)])],
                    &[],
                );
            }
            d.begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)
                    .inheritance_info(&vk::CommandBufferInheritanceInfo::default()),
            )
            .check("Begin model")?;
            d.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[set],
                &[],
            );
            for push in plan.pushes {
                ctx.barrier(
                    command,
                    S::COMPUTE_SHADER,
                    S::COMPUTE_SHADER,
                    A::SHADER_WRITE,
                    A::SHADER_WRITE | A::SHADER_READ,
                );
                d.cmd_push_constants(
                    command,
                    self.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    std::slice::from_raw_parts(push.as_ptr().cast(), size_of_val(&push)),
                );
                ctx.dispatch(command, (push[1] as u32).div_ceil(128))?;
            }
            d.end_command_buffer(command).check("Record Vulkan model")?;
            ctx.begin(primary, Default::default())?;
            d.cmd_copy_buffer(
                primary,
                p.stage.handle,
                p.arena.handle,
                &[vk::BufferCopy::default().size(io.input.bytes)],
            );
            ctx.barrier(
                primary,
                S::TRANSFER,
                S::COMPUTE_SHADER,
                A::TRANSFER_WRITE,
                A::SHADER_READ | A::SHADER_WRITE,
            );
            d.cmd_execute_commands(primary, &[command]);
            ctx.barrier(
                primary,
                S::COMPUTE_SHADER,
                S::TRANSFER,
                A::SHADER_WRITE,
                A::TRANSFER_READ,
            );
            d.cmd_copy_buffer(
                primary,
                p.arena.handle,
                p.stage.handle,
                &[vk::BufferCopy::default()
                    .src_offset(plan.output)
                    .size(io.output.bytes)],
            );
            d.end_command_buffer(primary)
                .check("Record model transfers")?;
        }
        Ok(p)
    }
    fn ensure(&mut self, shape: Shape) -> Result<()> {
        if !self.prepared.iter().any(|p| p.batch.shape == shape) {
            self.prepared.push(
                self.record(shape, self.plan(shape)?, self.describe(shape)?)
                    .map_err(vk_err)?,
            )
        }
        Ok(())
    }
}

impl KernelSession for Session {
    fn model_info(&self) -> ModelInfo {
        self.model.info.clone()
    }
    fn tiling_constraints(&self) -> TilingConstraints {
        self.model.constraints
    }
    fn tensors(&self) -> IoDesc {
        let t = |name| TensorDesc {
            name,
            shape: Shape::nchw(0, 3, 0, 0),
            bytes: 0,
            dtype: Dtype::Float32,
        };
        IoDesc {
            input: t("input"),
            output: t("output"),
        }
    }
    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        let [n, c, h, w] = shape.dimensions;
        let t = self.model.constraints;
        let m = t.minimum as u32;
        if shape.rank != 4
            || n == 0
            || c != 3
            || h < m
            || w < m
            // DFT phase products must fit signed 32-bit indices after padding.
            || h > 46340 - 16
            || w > 46340 - 16
            || u64::from(n)
                .saturating_mul(u64::from(h) + 8)
                .saturating_mul(u64::from(w) + 8)
                > i32::MAX as u64 / (3 * 8 * 8)
        {
            return Err(InferError::InvalidArgument(
                "Invalid Vulkan RGB input dimensions".into(),
            ));
        }
        let mut io = self.tensors();
        let s = self.model.info.scale;
        io.input.shape = shape;
        io.input.bytes = 12 * n as u64 * h as u64 * w as u64;
        io.output.shape = Shape::nchw(n, 3, h * s, w * s);
        io.output.bytes = io.input.bytes * (s * s) as u64;
        Ok(io)
    }
    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        Ok(MemoryInfo {
            buffer_bytes: [
                self.weights.bytes,
                self.plan(shape)?.bytes,
                0,
                self.describe(shape)?.output.bytes,
            ],
            ..Default::default()
        })
    }
    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        self.prepared.retain(|p| p.batch.shape == shape);
        self.ensure(shape)
    }
    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let io = self.describe(shape)?;
        if io.input.bytes != input.len() as u64 || io.output.bytes != output.len() as u64 {
            return Err(InferError::InvalidArgument(
                "Invalid Vulkan host buffer sizes".into(),
            ));
        }
        self.prepare_shape(shape)?;
        let p = &mut self.prepared[0];
        p.stage.mapped()[..input.len()].copy_from_slice(input);
        p.stage.flush().map_err(vk_err)?;
        self.context.submit(p.primary).map_err(vk_err)?;
        p.stage.invalidate().map_err(vk_err)?;
        output.copy_from_slice(&p.stage.mapped()[..output.len()]);
        Ok(())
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
        let plan = plan_page(
            self,
            height,
            width,
            input.len(),
            output.len(),
            options,
            variable,
        )?;
        self.prepared
            .retain(|p| plan.plan.groups.iter().any(|g| g.shape == p.batch.shape));
        for group in &plan.plan.groups {
            self.ensure(group.shape)?;
        }
        let models: Vec<_> = self.prepared.iter().map(|p| p.batch).collect();
        if self.tiler.is_none() {
            self.tiler = Some(VulkanTiler::new(&self.context)?);
        }
        self.tiler
            .as_mut()
            .unwrap()
            .run(&self.context, &plan, &models, input, output)
    }
    fn enqueue_device(&mut self, _: Shape, _: u64, _: u64, _: CUstream) -> Result<()> {
        Err(InferError::Unimplemented("CUDA pointers on Vulkan"))
    }
    fn session_info(&self) -> SessionInfo {
        let mut info = SessionInfo {
            cache_status: CacheStatus::Disabled,
            prepared_input: self.prepared.first().map(|p| p.batch.shape),
            buffer_bytes: [self.weights.bytes, 0, 0, 0],
            ..Default::default()
        };
        for p in &self.prepared {
            info.buffer_bytes[1] += p.arena.bytes;
            info.buffer_bytes[3] += p.stage.bytes;
        }
        info
    }
    fn kernel_message(&self) -> String {
        format!("vulkan: {} (FP32 activations)", self.name)
    }
}

impl Graph {
    pub fn concat(&mut self, x: Tensor, y: Tensor) -> Tensor {
        self.op(Op::Join, &[x, y], x.c + y.c, x.h, x.w, &[x.c, y.c])
    }
    pub fn spectrum(&mut self, x: Tensor) -> Tensor {
        let rows = self.op(Op::DftRows, &[x], 2 * x.c, x.h, x.w / 2 + 1, &[]);
        self.map(Op::DftColumns, &[rows], &[])
    }
    pub fn inverse(&mut self, x: Tensor, width: i32) -> Tensor {
        let gelu = self.map(Op::SpectralGelu, &[x], &[]);
        let cols = self.map(Op::DftColumns, &[gelu], &[1]);
        let rows = i64::from(self.n) * i64::from(x.c / 2) * i64::from(x.h);
        self.op(
            Op::InverseRows,
            &[cols],
            x.c / 2,
            x.h,
            width,
            &[i32::from(packed_inverse(width, rows))],
        )
    }
}

// Numeric values match the dispatch cases in baseline.comp.
#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(in crate::kernels) enum Op {
    Conv = 1,
    Shuffle = 2,
    Add = 3,
    ReflectPad = 4,
    Silu = 5,
    TanhGate = 6,
    Join = 7,
    LayerNorm = 8,
    MishScaledResidual = 9,
    LeakyUnshuffle = 10,
    LeakyResidual = 11,
    Slice = 12,
    MishInception = 13,
    Crop = 14,
    Mish = 15,
    ShiftedAdd = 16,
    MishGate = 17,
    EnsembleShuffle = 18,
    DySample = 19,
    RmsNorm = 20,
    DftRows = 21,
    DftColumns = 22,
    InverseRows = 23,
    SpectralGelu = 24,
    SiluGate = 25,
    NormalizeRgb = 26,
    RestoreRgb = 27,
    ScaledResidual = 28,
    MultiplyHalves = 29,
    Mean = 30,
    PoolResidual = 31,
    Unshuffle = 32,
    NormalizeQk = 33,
    AttentionMatrix = 34,
    Attention = 35,
}

#[test]
fn arena_keeps_skip_alive_until_its_final_consumer() {
    let mut g = Graph {
        n: 2,
        steps: vec![],
    };
    let x = Tensor {
        id: 0,
        c: 3,
        h: 4,
        w: 5,
    };
    let a = g.map(Op::Mish, &[x], &[]);
    let b = g.map(Op::Silu, &[a], &[]);
    let out = g.add(x, b);
    let plan = g.finish(x, out).unwrap();
    assert_eq!(plan.bytes, 3 * 120 * 4);
    assert_eq!(plan.output, 120 * 4);
    assert_eq!(&plan.pushes[2][10..12], &[0, 240]);
}

// The learned complex projection leaves imaginary DC and Nyquist values.
// shortcut: these are measured cuFFT plan boundaries, recheck when changing the reference GPU or toolkit.
fn packed_inverse(width: i32, rows: i64) -> bool {
    match width {
        128 | 256 => rows >= 4096,
        1024 | 2048 => rows >= 2048,
        _ => false,
    }
}

#[test]
fn inverse_matches_reference_row_boundaries() {
    assert!(!packed_inverse(128, 30 * 128));
    assert!(packed_inverse(256, 30 * 256));
    assert!(!packed_inverse(256, 4095));
    assert!(packed_inverse(256, 4096));
    assert!(!packed_inverse(512, 16384));
    assert!(!packed_inverse(1024, 2047));
    assert!(packed_inverse(1024, 2048));
}
