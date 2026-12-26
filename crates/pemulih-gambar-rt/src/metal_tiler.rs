//! Page tiling on Metal. The shared [`PageWalk`] is played into a list of steps,
//! which one Metal command buffer per page executes: copy the 8-bit page into the
//! shared arena, extract tiles into the model input buffer, dispatch the model's
//! compute kernels, blend or copy its output, finish the page, and read it back.

use pemulih_gambar_common::Shape;
use pemulih_gambar_common::tiling::TileGroup;
use pemulih_gambar_metal::{
    Buffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLComputePipelineState, MetalContext, MetalError, ProtocolObject, Retained,
};

use crate::error::{InferError, Result, narrow};
use crate::tiling::{BlendRegion, PagePlan, PageWalk, TileGrid, TileOps};

const EXTRACT: usize = 0;
const COPY: usize = 1;
const BLEND: usize = 2;
const FINISH: usize = 3;
const FINISH_STRIP: usize = 4;
const MODES: [&str; 5] = [
    "tiling_extract",
    "tiling_copy",
    "tiling_blend",
    "tiling_finish",
    "tiling_finish_strip",
];

const BLEND_ROWS: usize = 16;
const WORKGROUP: usize = 256;

const GRID_INTS: usize = 27;
const _: () = assert!(size_of::<TileGrid>() == GRID_INTS * 4);
const RECORD_INTS: usize = GRID_INTS + 13;
const MODEL_ARGS: usize = GRID_INTS + 9;
const HEADER_INTS: usize = 256 + 8;

/// Metadata for one tile shape's model I/O buffer inside `MetalTiler`.
#[derive(Clone, Copy)]
pub(crate) struct MetalModelBatch {
    pub shape: Shape,
    pub input_offset: u64,
    pub output_offset: u64,
    pub tile_h: i32,
    pub tile_w: i32,
}

enum Step {
    Dispatch {
        mode: usize,
        groups: [usize; 2],
        record: i32,
        model: usize,
    },
    Model(usize),
}

struct Steps<'m> {
    args: Vec<i32>,
    steps: Vec<Step>,
    pixels: usize,
    models: &'m [MetalModelBatch],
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
        let record: i32 = narrow(
            (self.args.len() - HEADER_INTS) / RECORD_INTS,
            "Metal tiling records",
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
            narrow(model.input_offset / 4, "Metal model input offset")?,
            narrow(model.output_offset / 4, "Metal model output offset")?,
            model.tile_w,
            model.tile_h,
        ]);
        let x = work[0].div_ceil(WORKGROUP).clamp(1, 65535);
        let y = work[1].clamp(1, 65535);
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
                InferError::InvalidArgument("No prepared Metal model for a tile shape".into())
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
        let first: i32 = narrow(region.first, "Metal tiling tile index")?;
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

fn align(bytes: usize) -> usize {
    bytes.div_ceil(256) * 256
}

fn ensure_buffer<'a>(
    context: &MetalContext,
    slot: &'a mut Option<Buffer>,
    bytes: usize,
) -> Result<&'a mut Buffer> {
    if slot.as_ref().is_some_and(|b| b.len() >= bytes) {
        return Ok(slot.as_mut().expect("checked above"));
    }
    *slot = None;
    let buffer = context.new_buffer(bytes.max(16))?;
    Ok(slot.insert(buffer))
}

/// Passed to models that fuse tiling extract/copy directly into their input/output kernels.
#[derive(Clone, Copy)]
pub(crate) struct TiledIo<'a> {
    pub args: &'a Buffer,
    pub arena: &'a Buffer,
    pub extract_record: i32,
    pub skip_copy: bool,
}

/// Reusable shared-memory buffers and cached pipelines for Metal GPU page tiling.
#[derive(Default)]
pub(crate) struct MetalTiler {
    arena: Option<Buffer>,
    args: Option<Buffer>,
    pipelines: Option<[Retained<ProtocolObject<dyn MTLComputePipelineState>>; MODES.len()]>,
}

impl MetalTiler {
    fn ensure_pipelines(&mut self, context: &mut MetalContext) -> Result<()> {
        if self.pipelines.is_some() {
            return Ok(());
        }
        let pipes = [
            Retained::from(context.pipeline(MODES[0])?),
            Retained::from(context.pipeline(MODES[1])?),
            Retained::from(context.pipeline(MODES[2])?),
            Retained::from(context.pipeline(MODES[3])?),
            Retained::from(context.pipeline(MODES[4])?),
        ];
        self.pipelines = Some(pipes);
        Ok(())
    }

    /// Runs one planned page with a model callback for each unique tile shape.
    /// Reuses a single `MTLComputeCommandEncoder` across all tiling and model dispatches
    /// and zeroes overlap buffers on the GPU via blit `fillBuffer`.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn run<F>(
        &mut self,
        context: &mut MetalContext,
        page: &PagePlan,
        models: &[MetalModelBatch],
        model_io_buffers: &[&Buffer],
        input: &[u8],
        output: &mut [u8],
        mut encode_model: F,
    ) -> Result<()>
    where
        F: FnMut(
            &MetalContext,
            &ProtocolObject<dyn MTLCommandBuffer>,
            &ProtocolObject<dyn MTLComputeCommandEncoder>,
            usize,
        ) -> pemulih_gambar_metal::Result<()>,
    {
        self.run_inner(
            context,
            page,
            models,
            model_io_buffers,
            input,
            output,
            false,
            |ctx, cmd, enc, model_idx, _| encode_model(ctx, cmd, enc, model_idx),
        )
    }

    /// Variant of [`Self::run`] for models that fuse `tiling_extract` (and `tiling_copy`
    /// when `skip_copy` is true) directly into their own Pack/Rgb kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn run_fused<F>(
        &mut self,
        context: &mut MetalContext,
        page: &PagePlan,
        models: &[MetalModelBatch],
        model_io_buffers: &[&Buffer],
        input: &[u8],
        output: &mut [u8],
        encode_model: F,
    ) -> Result<()>
    where
        F: FnMut(
            &MetalContext,
            &ProtocolObject<dyn MTLCommandBuffer>,
            &ProtocolObject<dyn MTLComputeCommandEncoder>,
            usize,
            TiledIo<'_>,
        ) -> pemulih_gambar_metal::Result<()>,
    {
        self.run_inner(
            context,
            page,
            models,
            model_io_buffers,
            input,
            output,
            true,
            encode_model,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_inner<F>(
        &mut self,
        context: &mut MetalContext,
        page: &PagePlan,
        models: &[MetalModelBatch],
        model_io_buffers: &[&Buffer],
        input: &[u8],
        output: &mut [u8],
        fuse_io: bool,
        mut encode_model: F,
    ) -> Result<()>
    where
        F: FnMut(
            &MetalContext,
            &ProtocolObject<dyn MTLCommandBuffer>,
            &ProtocolObject<dyn MTLComputeCommandEncoder>,
            usize,
            TiledIo<'_>,
        ) -> pemulih_gambar_metal::Result<()>,
    {
        if page.grid.input_half != 0 || page.grid.output_half != 0 {
            return Err(InferError::Unimplemented(
                "FP16 model I/O on the Metal page tiler",
            ));
        }
        self.ensure_pipelines(context)?;

        let sums_offset = align(page.source_size);
        let weights_offset = sums_offset + align(page.sum_size);
        let result_offset = if page.reuse_sums {
            sums_offset
        } else {
            weights_offset + align(page.weight_size)
        };
        let arena_bytes = (result_offset + page.result_size.next_multiple_of(4))
            .max(weights_offset + page.weight_size);
        if arena_bytes > i32::MAX as usize {
            return Err(InferError::OutOfMemory(
                "The page exceeds the Metal tiling 32-bit offset limit; tile a smaller page".into(),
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

        let arena = ensure_buffer(context, &mut self.arena, arena_bytes)?;
        arena.contents_mut()[..page.source_size].copy_from_slice(&input[..page.source_size]);

        let args_bytes = steps.args.len() * 4;
        let args_buf = ensure_buffer(context, &mut self.args, args_bytes)?;
        for (chunk, value) in args_buf
            .contents_mut()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&steps.args)
        {
            chunk.copy_from_slice(&value.to_ne_bytes());
        }

        let arena = self.arena.as_ref().expect("allocated above");
        let args_buf = self.args.as_ref().expect("allocated above");
        let pipelines = self.pipelines.as_ref().expect("initialized above");

        context.submit_and_wait(|cmd| {
            // Zero overlap/ring buffers on the GPU using blit encoder before compute starts.
            if page.grid.overlap != 0 {
                MetalContext::fill_zero(cmd, arena, sums_offset, page.sum_size)?;
                MetalContext::fill_zero(cmd, arena, weights_offset, page.weight_size)?;
            }
            if page.ring_strip {
                let size = page.result_size.next_multiple_of(4);
                MetalContext::fill_zero(cmd, arena, result_offset, size)?;
            }

            let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
                MetalError::Runtime("Failed to create Metal compute encoder for tiling".into())
            })?;
            let step_list = &steps.steps;
            let mut idx = 0usize;
            while idx < step_list.len() {
                if fuse_io
                    && let Step::Dispatch {
                        mode: EXTRACT,
                        record: ext_rec,
                        ..
                    } = step_list[idx]
                    && let Some(&Step::Model(model)) = step_list.get(idx + 1)
                {
                    let skip_copy = matches!(
                        step_list.get(idx + 2),
                        Some(Step::Dispatch { mode: COPY, .. })
                    ) && !page.raw;
                    encode_model(
                        context,
                        cmd,
                        &encoder,
                        model,
                        TiledIo {
                            args: args_buf,
                            arena,
                            extract_record: ext_rec,
                            skip_copy,
                        },
                    )?;
                    idx += if skip_copy { 3 } else { 2 };
                    continue;
                }
                match step_list[idx] {
                    Step::Dispatch {
                        mode,
                        groups,
                        record,
                        model,
                    } => {
                        // SAFETY: arena, args_buf, and model_io_buffers stay alive until submit_and_wait returns.
                        unsafe {
                            MetalContext::dispatch_with_bytes(
                                &encoder,
                                &pipelines[mode],
                                &[
                                    args_buf.raw(),
                                    arena.raw(),
                                    arena.raw(),
                                    model_io_buffers[model].raw(),
                                ],
                                &record,
                                [groups[0], groups[1], 1],
                                [WORKGROUP, 1, 1],
                            );
                        }
                    }
                    Step::Model(model) => {
                        encode_model(
                            context,
                            cmd,
                            &encoder,
                            model,
                            TiledIo {
                                args: args_buf,
                                arena,
                                extract_record: -1,
                                skip_copy: false,
                            },
                        )?;
                    }
                }
                idx += 1;
            }
            encoder.endEncoding();
            Ok(())
        })?;

        let arena = self.arena.as_ref().expect("allocated above");
        output[..page.result_size]
            .copy_from_slice(&arena.contents()[result_offset..result_offset + page.result_size]);
        Ok(())
    }
}
