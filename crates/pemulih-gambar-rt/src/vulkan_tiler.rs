//! Page tiling on Vulkan. The shared [`PageWalk`] is played into a list of steps,
//! which one command buffer per page records: upload the 8-bit page, then per batch
//! extract tiles into the model input, run the model's recorded commands, and copy
//! or blend its output; normalize the page, then download it. One submit per page.
//! Each tile shape of the plan runs its own recorded model with its own descriptor set.

use pemulih_gambar_common::Shape;
use pemulih_gambar_common::tiling::TileGroup;
use pemulih_gambar_vulkan::ash::vk;
use pemulih_gambar_vulkan::{Buffer, Check, Context, shaders};

use crate::error::{InferError, Result, narrow, vk_err};
use crate::tiling::{BlendRegion, PagePlan, PageWalk, TileGrid, TileOps};

const EXTRACT: usize = 0;
const COPY: usize = 1;
const BLEND: usize = 2;
const FINISH: usize = 3;
const FINISH_STRIP: usize = 4;
const MODES: usize = 5;
/// Rows per blend workgroup, as in `tiling.comp`.
const BLEND_ROWS: usize = 16;

const GRID_INTS: usize = 27;
const _: () = assert!(size_of::<TileGrid>() == GRID_INTS * 4);
/// Ints per dispatch record in `tiling.comp`: the grid, then the step's arguments.
const RECORD_INTS: usize = GRID_INTS + 13;
/// Record ints 9..13 (after the grid): the model's input and output offsets and tile size.
const MODEL_ARGS: usize = GRID_INTS + 9;
/// `tiling.comp` args: the 256-entry /255 table, then 8 header ints, then records.
const HEADER_INTS: usize = 256 + 8;
const WORKGROUP: usize = 256;

/// A model's recorded batch for the plan groups of `shape`: a secondary command buffer
/// that reads planar FP32 input at `input_offset` of `arena` and writes planar FP32
/// output at `output_offset`. Its tiles are `tile_h` × `tile_w`, which may be larger
/// (aligned) than the group's.
#[derive(Clone, Copy)]
pub(crate) struct ModelBatch {
    pub shape: Shape,
    pub command: vk::CommandBuffer,
    pub arena: vk::Buffer,
    pub arena_bytes: u64,
    pub input_offset: u64,
    pub output_offset: u64,
    pub tile_h: i32,
    pub tile_w: i32,
}

enum Step {
    Dispatch {
        mode: usize,
        groups: [u32; 2],
        record: u32,
        model: usize,
    },
    Model(usize),
}

/// [`TileOps`] that lists the page's steps and writes their dispatch records.
struct Steps<'m> {
    args: Vec<i32>,
    steps: Vec<Step>,
    pixels: usize,
    models: &'m [ModelBatch],
    model: usize,
}

impl Steps<'_> {
    fn dispatch(
        &mut self,
        mode: usize,
        grid: &TileGrid,
        extra: &[i32],
        work: [usize; 2],
    ) -> Result<()> {
        let record = narrow(
            (self.args.len() - HEADER_INTS) / RECORD_INTS,
            "Vulkan tiling records",
        )?;
        // SAFETY: TileGrid is repr(C) with GRID_INTS i32 fields (asserted above).
        let ints = unsafe {
            std::slice::from_raw_parts((grid as *const TileGrid).cast::<i32>(), GRID_INTS)
        };
        self.args.extend_from_slice(ints);
        self.args.extend_from_slice(extra);
        let start = HEADER_INTS + record as usize * RECORD_INTS;
        self.args.resize(start + RECORD_INTS, 0);
        let model = &self.models[self.model];
        self.args[start + MODEL_ARGS..start + RECORD_INTS].copy_from_slice(&[
            narrow(model.input_offset / 4, "Vulkan model input offset")?,
            narrow(model.output_offset / 4, "Vulkan model output offset")?,
            model.tile_w,
            model.tile_h,
        ]);
        // Grid-stride loops in the shader cover work past the guaranteed 65535 groups.
        let x = work[0].div_ceil(WORKGROUP).clamp(1, 65535) as u32;
        let y = work[1].clamp(1, 65535) as u32;
        self.steps.push(Step::Dispatch {
            mode,
            groups: [x, y],
            record,
            model: self.model,
        });
        Ok(())
    }
}

impl TileOps for Steps<'_> {
    fn extract(
        &mut self,
        grid: &TileGrid,
        first_column: i32,
        first_row: i32,
        real: i32,
    ) -> Result<()> {
        let work = [grid.input_plane()?, grid.batch as usize];
        self.dispatch(EXTRACT, grid, &[first_column, first_row, real], work)
    }

    fn begin_group(&mut self, _: bool, group: &TileGroup) -> Result<()> {
        self.model = self
            .models
            .iter()
            .position(|m| m.shape == group.shape)
            .ok_or_else(|| {
                InferError::InvalidArgument("No recorded Vulkan model for a tile shape".into())
            })?;
        Ok(())
    }

    fn model(&mut self, _: &TileGroup) -> Result<()> {
        self.steps.push(Step::Model(self.model));
        Ok(())
    }

    fn copy(
        &mut self,
        grid: &TileGrid,
        first_column: i32,
        first_row: i32,
        real: i32,
    ) -> Result<()> {
        let work = [grid.output_plane()?, real as usize];
        self.dispatch(COPY, grid, &[first_column, first_row, real], work)
    }

    fn blend(&mut self, grid: &TileGrid, region: BlendRegion) -> Result<()> {
        let first: i32 = narrow(region.first, "Vulkan tiling tile index")?;
        let extra = [
            first,
            region.real,
            region.left,
            region.top,
            region.width,
            region.height,
        ];
        let rows = (region.height as usize).div_ceil(BLEND_ROWS);
        let work = [region.width as usize, rows];
        self.dispatch(BLEND, grid, &extra, work)
    }

    fn finish_strip(&mut self, grid: &TileGrid, y_start: i32, rows: i32) -> Result<()> {
        let work = [(grid.width * grid.scale) as usize, rows as usize];
        self.dispatch(FINISH_STRIP, grid, &[y_start, rows], work)
    }

    fn finish(&mut self, grid: &TileGrid) -> Result<()> {
        self.dispatch(FINISH, grid, &[], [self.pixels, 1])
    }
}

/// Pipelines and reusable buffers of the Vulkan page tiler; buffers grow to the
/// largest page seen.
pub(crate) struct VulkanTiler {
    device: pemulih_gambar_vulkan::ash::Device,
    descriptor_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipelines: [vk::Pipeline; MODES],
    /// One set per model of the page; the pool grows with the page's tile shapes.
    descriptor_pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    arena: Option<Buffer>,
    staging: Option<Buffer>,
    args: Option<Buffer>,
}

impl Drop for VulkanTiler {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.arena = None;
            self.staging = None;
            self.args = None;
            for &pipeline in &self.pipelines {
                self.device.destroy_pipeline(pipeline, None);
            }
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_layout, None);
        }
    }
}

/// Reuses `slot`'s buffer when it holds `bytes`, else replaces it.
fn ensure<'a>(
    context: &Context,
    slot: &'a mut Option<Buffer>,
    bytes: u64,
    usage: vk::BufferUsageFlags,
    host_visible: bool,
) -> Result<&'a mut Buffer> {
    if slot.as_ref().is_some_and(|b| b.bytes >= bytes) {
        return Ok(slot.as_mut().expect("checked above"));
    }
    *slot = None;
    let buffer = Buffer::allocate(context, bytes.max(4), usage, host_visible).map_err(vk_err)?;
    Ok(slot.insert(buffer))
}

fn align(bytes: usize) -> usize {
    bytes.div_ceil(256) * 256
}

impl VulkanTiler {
    pub fn new(context: &Context) -> Result<Self> {
        if !context.storage8 {
            return Err(InferError::Unimplemented(
                "Vulkan page tiling without storageBuffer8BitAccess",
            ));
        }
        let device = context.device().clone();
        let bindings: Vec<_> = (0..4)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let mut tiler = Self {
            device: device.clone(),
            descriptor_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipelines: [vk::Pipeline::null(); MODES],
            descriptor_pool: vk::DescriptorPool::null(),
            sets: Vec::new(),
            arena: None,
            staging: None,
            args: None,
        };
        let build = |tiler: &mut Self| -> pemulih_gambar_vulkan::Result<()> {
            tiler.descriptor_layout = unsafe {
                device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
            }
            .check("Create Vulkan tiling descriptor layout")?;
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(4)];
            let layouts = [tiler.descriptor_layout];
            tiler.pipeline_layout = unsafe {
                device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&ranges),
                    None,
                )
            }
            .check("Create Vulkan tiling pipeline layout")?;
            let entry = [vk::SpecializationMapEntry::default().size(4)];
            for mode in 0..MODES {
                let value = (mode as i32).to_ne_bytes();
                let specialization = vk::SpecializationInfo::default()
                    .map_entries(&entry)
                    .data(&value);
                tiler.pipelines[mode] = context.create_pipeline(
                    tiler.pipeline_layout,
                    context.pipeline_cache,
                    shaders::TILING,
                    Some(&specialization),
                    false,
                )?;
            }
            Ok(())
        };
        build(&mut tiler).map_err(vk_err)?;
        tiler.ensure_sets(1).map_err(vk_err)?;
        Ok(tiler)
    }

    /// Makes at least `count` descriptor sets available, replacing the pool if needed.
    fn ensure_sets(&mut self, count: usize) -> pemulih_gambar_vulkan::Result<()> {
        if self.sets.len() >= count {
            return Ok(());
        }
        // Not in use: every page waits for its submit before returning.
        unsafe {
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None)
        };
        self.descriptor_pool = vk::DescriptorPool::null();
        self.sets.clear();
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(4 * count as u32)];
        self.descriptor_pool = unsafe {
            self.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(count as u32)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .check("Create Vulkan tiling descriptor pool")?;
        let layouts = vec![self.descriptor_layout; count];
        self.sets = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&layouts),
            )
        }
        .check("Allocate Vulkan tiling descriptor sets")?;
        Ok(())
    }

    /// Runs one planned page with a model for each of its tile shapes; `input` and
    /// `output` are interleaved HWC.
    pub fn run(
        &mut self,
        context: &Context,
        page: &PagePlan,
        models: &[ModelBatch],
        input: &[u8],
        output: &mut [u8],
    ) -> Result<()> {
        if page.grid.input_half != 0 || page.grid.output_half != 0 {
            return Err(InferError::Unimplemented(
                "FP16 model I/O on the Vulkan page tiler",
            ));
        }
        // Tiler arena: page bytes, sums, weights, then the result (or over the sums).
        let sums_offset = align(page.source_size);
        let weights_offset = sums_offset + align(page.sum_size);
        let result_offset = if page.reuse_sums {
            sums_offset
        } else {
            weights_offset + align(page.weight_size)
        };
        let arena_bytes = (result_offset + page.result_size.next_multiple_of(4))
            .max(weights_offset + page.weight_size);
        let limit = (context.limits.max_storage_buffer_range as usize).min(i32::MAX as usize);
        if arena_bytes > limit {
            return Err(InferError::OutOfMemory(
                "The page exceeds the Vulkan storage buffer limit; tile a smaller page".into(),
            ));
        }
        let mut args = Vec::with_capacity(HEADER_INTS + 64 * RECORD_INTS);
        args.extend((0..256).map(|v| (v as f32 / 255.0).to_bits() as i32));
        let result_index = if page.raw {
            result_offset / 4
        } else {
            result_offset
        };
        args.extend([
            0,
            (sums_offset / 4) as i32,
            (weights_offset / 4) as i32,
            result_index as i32,
            0,
            0,
            0,
            0,
        ]);
        let mut steps = Steps {
            args,
            steps: Vec::new(),
            pixels: page.num_pixels,
            models,
            model: 0,
        };
        PageWalk::new(page).run(&mut steps)?;

        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let src = vk::BufferUsageFlags::TRANSFER_SRC;
        let dst = vk::BufferUsageFlags::TRANSFER_DST;
        let arena = ensure(
            context,
            &mut self.arena,
            arena_bytes as u64,
            storage | src | dst,
            false,
        )?
        .handle;
        let staging_bytes = page.source_size.max(page.result_size);
        let staging = ensure(
            context,
            &mut self.staging,
            staging_bytes as u64,
            src | dst,
            true,
        )?;
        staging.mapped()[..page.source_size].copy_from_slice(&input[..page.source_size]);
        staging.flush().map_err(vk_err)?;
        let staging = staging.handle;
        let args_bytes = (steps.args.len() * 4) as u64;
        let args_buffer = ensure(context, &mut self.args, args_bytes, storage, true)?;
        for (chunk, value) in args_buffer
            .mapped()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&steps.args)
        {
            chunk.copy_from_slice(&value.to_ne_bytes());
        }
        args_buffer.flush().map_err(vk_err)?;
        let args_buffer = args_buffer.handle;

        self.ensure_sets(models.len()).map_err(vk_err)?;
        let infos: Vec<_> = models
            .iter()
            .map(|model| {
                [
                    [vk::DescriptorBufferInfo::default()
                        .buffer(args_buffer)
                        .range(args_bytes)],
                    [vk::DescriptorBufferInfo::default()
                        .buffer(arena)
                        .range(arena_bytes as u64)],
                    [vk::DescriptorBufferInfo::default()
                        .buffer(arena)
                        .range(arena_bytes as u64)],
                    [vk::DescriptorBufferInfo::default()
                        .buffer(model.arena)
                        .range(model.arena_bytes)],
                ]
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .zip(&self.sets)
            .flat_map(|(model_infos, &set)| {
                model_infos.iter().enumerate().map(move |(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };

        let command = context.allocate_command().map_err(vk_err)?;
        let recorded = self.record(
            context,
            command,
            page,
            models,
            &steps.steps,
            [arena, staging],
            result_offset,
        );
        let run = recorded.and_then(|()| context.submit(command));
        context.free_command(command);
        run.map_err(vk_err)?;

        let staging = self.staging.as_mut().expect("allocated above");
        staging.invalidate().map_err(vk_err)?;
        output[..page.result_size].copy_from_slice(&staging.mapped()[..page.result_size]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        context: &Context,
        command: vk::CommandBuffer,
        page: &PagePlan,
        models: &[ModelBatch],
        steps: &[Step],
        [arena, staging]: [vk::Buffer; 2],
        result_offset: usize,
    ) -> pemulih_gambar_vulkan::Result<()> {
        let device = &self.device;
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let rw = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        context.begin(command, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;
        unsafe {
            device.cmd_copy_buffer(
                command,
                staging,
                arena,
                &[vk::BufferCopy::default().size(page.source_size as u64)],
            );
            if page.grid.overlap != 0 {
                let sums = align(page.source_size) as u64;
                device.cmd_fill_buffer(command, arena, sums, page.sum_size as u64, 0);
                let weights = sums + align(page.sum_size) as u64;
                device.cmd_fill_buffer(command, arena, weights, page.weight_size as u64, 0);
            }
            if page.ring_strip {
                // Neither blending nor finish_strip writes uncovered pixels.
                let size = page.result_size.next_multiple_of(4) as u64;
                device.cmd_fill_buffer(command, arena, result_offset as u64, size, 0);
            }
        }
        context.barrier(
            command,
            transfer,
            compute,
            vk::AccessFlags::TRANSFER_WRITE,
            rw,
        );
        // The set bound now, if any; executed commands leave it undefined.
        let mut bound = None;
        for step in steps {
            match *step {
                Step::Dispatch {
                    mode,
                    groups,
                    record,
                    model,
                } => unsafe {
                    if bound != Some(model) {
                        device.cmd_bind_descriptor_sets(
                            command,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipeline_layout,
                            0,
                            &[self.sets[model]],
                            &[],
                        );
                        bound = Some(model);
                    }
                    device.cmd_bind_pipeline(
                        command,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipelines[mode],
                    );
                    device.cmd_push_constants(
                        command,
                        self.pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &record.to_ne_bytes(),
                    );
                    device.cmd_dispatch(command, groups[0], groups[1], 1);
                },
                Step::Model(model) => {
                    unsafe { device.cmd_execute_commands(command, &[models[model].command]) };
                    bound = None;
                }
            }
            context.barrier(command, compute, compute, rw, rw);
        }
        context.barrier(
            command,
            compute,
            transfer,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        );
        unsafe {
            device.cmd_copy_buffer(
                command,
                arena,
                staging,
                &[vk::BufferCopy::default()
                    .src_offset(result_offset as u64)
                    .size(page.result_size as u64)],
            );
        }
        context.barrier(
            command,
            transfer,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::HOST_READ,
        );
        unsafe { device.end_command_buffer(command) }.check("Finish Vulkan page command buffer")
    }
}
