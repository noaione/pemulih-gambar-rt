//! Backend-neutral page tiling: validation, the tile plan, and the order of GPU
//! steps. CUDA launches them in `tiler.rs`; the HIP GateRV3 session launches them
//! directly, and the Vulkan GateRV3 session records them.

use std::ops::Range;

use pemulih_gambar_common::ModelInfo;
use pemulih_gambar_common::model::Dtype;
use pemulih_gambar_common::tiling::{
    OverlapMethod, PageFormat, PlanTilesInput, TileGroup, TileLayout, TilePlan, TilingOptions,
    plan_tiles, tile_origin,
};

use crate::error::{InferError, Result, narrow};
use crate::kernel::KernelSession;

/// Page and tile geometry shared with the tiling kernels; the CUDA `TileGrid` in
/// `grid.h` and the Vulkan `tiling.comp` declare the same layout.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct TileGrid {
    pub width: i32,
    pub height: i32,
    pub input_channels: i32,
    pub output_channels: i32,
    pub tile_h: i32,
    pub tile_w: i32,
    pub batch: i32,
    pub overlap: i32,
    pub context: i32,
    pub scale: i32,
    pub step_x: i32,
    pub step_y: i32,
    pub columns: i32,
    pub rows: i32,
    pub background: i32,
    pub input_half: i32,
    pub output_half: i32,
    pub raw: i32,
    pub row: i32,
    pub column: i32,
    pub page_rows: i32,
    pub page_columns: i32,
    pub replicate: i32,
    pub strip_height: i32,
    pub centered: i32,
    pub flush_edges: i32,
    pub even: i32,
}

impl TileGrid {
    /// Points the grid at `group`'s rectangle of tiles and its tile shape.
    fn select(&mut self, group: &TileGroup) -> Result<()> {
        self.row = group.row;
        self.column = group.column;
        self.rows = group.rows;
        self.columns = group.columns;
        self.batch = group_dim(group, 0)?;
        self.tile_h = group_dim(group, 2)?;
        self.tile_w = group_dim(group, 3)?;
        Ok(())
    }

    /// Tiles per row of the selected group's rectangle.
    fn column_count(&self) -> Result<u64> {
        narrow(self.columns, "GPU tiling column count")
    }

    /// One past the last tile index of `group`, once the grid has selected it.
    fn group_end(&self, group: &TileGroup) -> Result<u64> {
        if group.tiles != 0 {
            Ok(group.first + group.tiles)
        } else {
            let rows: u64 = narrow(self.rows, "GPU tiling row count")?;
            Ok(self.column_count()? * rows)
        }
    }

    /// Pixels in one input tile of the selected group.
    pub fn input_plane(&self) -> Result<usize> {
        checked_mul(
            narrow(self.tile_h, "GPU tiling tile height")?,
            narrow(self.tile_w, "GPU tiling tile width")?,
        )
    }

    /// Pixels in one output tile core of the selected group.
    pub fn output_plane(&self) -> Result<usize> {
        checked_mul(
            narrow(
                (self.tile_h - 2 * self.context) * self.scale,
                "GPU tiling output tile height",
            )?,
            narrow(
                (self.tile_w - 2 * self.context) * self.scale,
                "GPU tiling output tile width",
            )?,
        )
    }
}

/// Dimension `axis` of a group's tile shape as the `int` the kernels take.
fn group_dim(group: &TileGroup, axis: usize) -> Result<i32> {
    narrow(group.shape.dimensions[axis], "GPU tiling tile dimension")
}

pub(crate) fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| {
        InferError::InvalidArgument("pemulih-gambar tiling buffer size overflow".into())
    })
}

/// The output rectangle one batch blends into, and the tiles it covers.
#[derive(Clone, Copy)]
pub(crate) struct BlendRegion {
    pub first: u64,
    pub real: i32,
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
}

/// The GPU work of one tiled page, step by step. CUDA and HIP launch each step
/// on a stream; Vulkan records it into a command buffer. [`PageWalk`] decides the order.
pub(crate) trait TileOps {
    /// Packs tiles `first_column..` of row `first_row` in the selected group into the
    /// model input, repeating the last of the `real` tiles to fill `grid.batch`.
    fn extract(
        &mut self,
        grid: &TileGrid,
        first_column: i32,
        first_row: i32,
        real: i32,
    ) -> Result<()>;
    /// Selects the model for `group`'s batches before any of them is extracted. `base`
    /// selects the session's own kernel; other group shapes may need an edge session.
    fn begin_group(&mut self, base: bool, group: &TileGroup) -> Result<()>;
    /// Runs the selected model on the packed batch.
    fn model(&mut self, group: &TileGroup) -> Result<()>;
    /// Writes the batch's `real` output cores straight to the page (no overlap).
    fn copy(&mut self, grid: &TileGrid, first_column: i32, first_row: i32, real: i32)
    -> Result<()>;
    /// Adds the batch's feathered outputs to the weighted sums.
    fn blend(&mut self, grid: &TileGrid, region: BlendRegion) -> Result<()>;
    /// Normalizes output rows `y_start..y_start + rows` from the ring strip.
    fn finish_strip(&mut self, grid: &TileGrid, y_start: i32, rows: i32) -> Result<()>;
    /// Normalizes the whole page from the weighted sums.
    fn finish(&mut self, grid: &TileGrid) -> Result<()>;
}

/// A validated page: its tile plan, kernel geometry, and buffer sizes.
pub(crate) struct PagePlan {
    pub plan: TilePlan,
    pub grid: TileGrid,
    pub source_size: usize,
    pub result_size: usize,
    pub num_pixels: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub accum_values: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub accum_pixels: usize,
    pub sum_size: usize,
    pub weight_size: usize,
    #[cfg_attr(not(any(feature = "cuda", feature = "vulkan")), allow(dead_code))]
    pub raw: bool,
    /// The raw float result is normalized in place over the sums.
    pub reuse_sums: bool,
    /// Overlapping 8-bit output accumulates in a ring strip of `grid.strip_height` rows.
    pub ring_strip: bool,
    pub out_height: i32,
    tile_out_h: i32,
    output_step: i32,
    flush_edges: bool,
    sequential: bool,
}

/// Validates a page and its options against `kernel` and plans its tiles.
pub(crate) fn plan_page(
    kernel: &dyn KernelSession,
    height: u32,
    width: u32,
    input_len: usize,
    output_len: usize,
    options: TilingOptions,
    variable: bool,
) -> Result<PagePlan> {
    let model: ModelInfo = kernel.model_info();
    let use_centered = options.overlap_method == OverlapMethod::Centered;
    let even = options.layout != TileLayout::Default;
    let max_dim = height.max(width).max(options.tile_size);
    if model.scale == 0
        || height == 0
        || width == 0
        || options.tile_size == 0
        || options.batch_size == 0
        || max_dim > (i32::MAX as u32) / model.scale
        || options.batch_size > i32::MAX as u32
        || model.context > (options.tile_size - 1) / 2
        || (model.context != 0 && model.scale != 1)
        || (!use_centered && options.overlap >= options.tile_size - 2 * model.context)
        || (options.background != 0 && options.background != 255)
    {
        return Err(InferError::InvalidArgument(
            "Invalid GPU tiling dimensions, overlap, background, or output format".into(),
        ));
    }

    let channels = kernel.tensors().input.shape.dimensions[1];
    let core = options.tile_size - 2 * model.context;
    let overlap = if use_centered {
        options.overlap.min(core / 2)
    } else {
        options.overlap
    };
    let centered = use_centered && overlap > 0;
    let flush_edges = centered && !variable;
    let constraints = kernel.tiling_constraints();

    // The check above bounds the page, tile, batch and scale, so these fit the
    // kernels' `int` arguments; the batch and tile size are positive.
    let height_i: i32 = narrow(height, "GPU tiling page height")?;
    let width_i: i32 = narrow(width, "GPU tiling page width")?;
    let tile_i: i32 = narrow(options.tile_size, "GPU tiling tile size")?;
    let batch_i: i32 = narrow(options.batch_size, "GPU tiling batch size")?;
    let overlap_i: i32 = narrow(overlap, "GPU tiling overlap")?;
    let context_i: i32 = narrow(model.context, "GPU tiling context")?;
    let scale_i: i32 = narrow(model.scale, "GPU tiling scale")?;

    let plan = plan_tiles(
        &PlanTilesInput {
            channels,
            constraints,
            height: height_i,
            width: width_i,
            tile: tile_i,
            batch: batch_i,
            overlap: overlap_i,
            context: context_i,
            scale: scale_i,
            variable,
            even,
            align_even: options.layout == TileLayout::Even,
        },
        |s| {
            kernel
                .describe(s)
                .map_err(|e| pemulih_gambar_common::CommonError::InvalidInput(e.to_string()))
        },
    )?;

    let first_io = &plan.groups[0].io;
    let output_channels = first_io.output.shape.dimensions[1];
    let input_elem = first_io.input.dtype.element_bytes();
    let output_elem = first_io.output.dtype.element_bytes();
    if channels == 0
        || channels > i32::MAX as u32
        || output_channels == 0
        || output_channels > i32::MAX as u32
    {
        return Err(InferError::InvalidArgument(
            "Invalid GPU tiling channel count".into(),
        ));
    }
    let channels_i: i32 = narrow(channels, "GPU tiling channel count")?;
    let output_channels_i: i32 = narrow(output_channels, "GPU tiling channel count")?;

    for group in &plan.groups {
        let dims = group.shape.dimensions;
        let out_t = &group.io.output;
        let out_h = (dims[2] - 2 * model.context) * model.scale;
        let out_w = (dims[3] - 2 * model.context) * model.scale;
        if out_t.shape.rank != 4
            || out_t.shape.dimensions[0] != dims[0]
            || out_t.shape.dimensions[1] != output_channels
            || out_t.shape.dimensions[2] != out_h
            || out_t.shape.dimensions[3] != out_w
            || group.io.input.dtype != first_io.input.dtype
            || out_t.dtype != first_io.output.dtype
        {
            return Err(InferError::InvalidArgument(
                "GPU tiling requires NCHW and the model's declared scale and context".into(),
            ));
        }
        let in_sz = checked_mul(
            checked_mul(dims[2] as usize, dims[3] as usize)?,
            checked_mul(
                dims[0] as usize,
                checked_mul(channels as usize, input_elem)?,
            )?,
        )?;
        let out_sz = checked_mul(
            checked_mul(out_h as usize, out_w as usize)?,
            checked_mul(
                dims[0] as usize,
                checked_mul(output_channels as usize, output_elem)?,
            )?,
        )?;
        if group.io.input.bytes != in_sz as u64 || out_t.bytes != out_sz as u64 {
            return Err(InferError::InvalidArgument(
                "GPU tiling requires contiguous model I/O".into(),
            ));
        }
    }

    let out_width = width_i * scale_i;
    let out_height = height_i * scale_i;
    let num_pixels = checked_mul(
        narrow(out_width, "GPU tiling output width")?,
        narrow(out_height, "GPU tiling output height")?,
    )?;
    let num_values = checked_mul(num_pixels, output_channels as usize)?;
    let raw = options.output_format == PageFormat::Float32;
    let source_size = checked_mul(
        checked_mul(width as usize, height as usize)?,
        channels as usize,
    )?;
    let result_size = checked_mul(num_values, if raw { 4 } else { 1 })?;
    if input_len < source_size || output_len < result_size {
        return Err(InferError::InvalidArgument(
            "Invalid GPU tiling page buffers".into(),
        ));
    }

    let tile_h = group_dim(&plan.groups[0], 2)?;
    let tile_w = group_dim(&plan.groups[0], 3)?;
    let core_h = (if even { tile_h } else { tile_i }) - 2 * context_i;
    let step_y = 1.max(core_h - overlap_i);
    let core_w = (if even { tile_w } else { tile_i }) - 2 * context_i;
    let step_x = 1.max(core_w - overlap_i);
    let output_step = step_y * scale_i;

    let sequential = plan.is_sequential();
    let strip_h = if overlap > 0 && !raw {
        plan.strip_height(out_height, core_h, output_step, context_i, scale_i)?
    } else {
        0
    };

    let grid = TileGrid {
        width: width_i,
        height: height_i,
        input_channels: channels_i,
        output_channels: output_channels_i,
        tile_h: 0,
        tile_w: 0,
        batch: 0,
        overlap: overlap_i,
        context: context_i,
        scale: scale_i,
        step_x,
        step_y,
        columns: 0,
        rows: 0,
        background: narrow(options.background, "GPU tiling background")?,
        input_half: i32::from(first_io.input.dtype == Dtype::Float16),
        output_half: i32::from(first_io.output.dtype == Dtype::Float16),
        raw: i32::from(raw),
        row: 0,
        column: 0,
        page_rows: plan.rows,
        page_columns: plan.columns,
        replicate: i32::from(plan.replicate),
        strip_height: strip_h,
        centered: i32::from(centered),
        flush_edges: i32::from(flush_edges),
        even: i32::from(even && overlap > 0),
    };

    let ring_strip = grid.overlap != 0 && !raw && grid.strip_height > 0;
    let accum_pixels = if ring_strip {
        checked_mul(
            narrow(out_width, "GPU tiling output width")?,
            narrow(grid.strip_height, "GPU tiling strip height")?,
        )?
    } else {
        num_pixels
    };
    let accum_values = checked_mul(accum_pixels, output_channels as usize)?;
    let (sum_size, weight_size) = if grid.overlap != 0 {
        (checked_mul(accum_values, 4)?, checked_mul(accum_pixels, 4)?)
    } else {
        (0, 0)
    };
    Ok(PagePlan {
        plan,
        grid,
        source_size,
        result_size,
        num_pixels,
        accum_values,
        accum_pixels,
        sum_size,
        weight_size,
        raw,
        reuse_sums: raw && grid.overlap != 0,
        ring_strip,
        out_height,
        tile_out_h: core_h * scale_i,
        output_step,
        flush_edges,
        sequential,
    })
}

impl PagePlan {
    /// Gives 8-bit pages without overlap a strip height too, so their rows are flushed strip by
    /// strip like overlapping pages. Only for tilers whose `finish_strip` skips normalization
    /// when there is no overlap (CUDA's).
    #[cfg(feature = "cuda")]
    pub fn strip_copies(&mut self) -> Result<()> {
        if self.raw || self.grid.overlap != 0 {
            return Ok(());
        }
        let scale = self.grid.scale;
        let strip_h = self.plan.strip_height(
            self.out_height,
            self.tile_out_h / scale,
            self.output_step,
            self.grid.context,
            scale,
        )?;
        self.grid.strip_height = strip_h;
        self.ring_strip = strip_h > 0;
        Ok(())
    }
}

/// Called after each batch with the next batch's first tile row (-1 at the
/// end of the range) and the first output row not yet normalized.
type OnBatch<'b> = dyn FnMut(&mut dyn TileOps, i32, &mut i32) -> Result<()> + 'b;

/// Walks a page's tile plan in batches and tells [`TileOps`] what to run, normalizing
/// ring-strip rows as soon as no later batch can blend into them.
pub(crate) struct PageWalk<'a> {
    page: &'a PagePlan,
    committed_y: i32,
}

impl<'a> PageWalk<'a> {
    pub fn new(page: &'a PagePlan) -> Self {
        Self {
            page,
            committed_y: 0,
        }
    }

    /// Runs every tile of the page, ending with the page normalized.
    pub fn run(mut self, ops: &mut dyn TileOps) -> Result<()> {
        let mut grid = self.page.grid;
        if !self.page.ring_strip {
            self.run_whole_page(ops, &mut grid)
        } else if self.page.sequential {
            self.run_sequential_strips(ops, &mut grid)
        } else {
            self.run_banded_strips(ops, &mut grid)
        }
    }

    /// Normalizes and writes every output row in `[committed_y, ready_y)`.
    fn flush_rows(
        ops: &mut dyn TileOps,
        grid: &TileGrid,
        out_height: i32,
        ready_y: i32,
        committed_y: &mut i32,
    ) -> Result<()> {
        let ready = out_height.min(ready_y);
        if ready <= *committed_y {
            return Ok(());
        }
        ops.finish_strip(grid, *committed_y, ready - *committed_y)?;
        *committed_y = ready;
        Ok(())
    }

    fn submit(
        &mut self,
        ops: &mut dyn TileOps,
        base: bool,
        group: &TileGroup,
        grid: TileGrid,
        tiles: Range<u64>,
        on_batch: &mut OnBatch<'_>,
    ) -> Result<()> {
        let Range { start: begin, end } = tiles;
        let out_width = grid.width * grid.scale;
        let out_height = grid.height * grid.scale;
        let output_w = (grid.tile_w - 2 * grid.context) * grid.scale;
        let output_h = (grid.tile_h - 2 * grid.context) * grid.scale;
        let even_scale = if grid.even != 0 { grid.scale } else { 0 };
        let flush = grid.flush_edges != 0;

        let column_start = |col: i32| -> i32 {
            tile_origin(
                grid.column + col,
                grid.page_columns,
                out_width,
                output_w,
                grid.step_x * grid.scale,
                flush,
                even_scale,
            )
        };
        let row_start = |row: i32| -> i32 {
            tile_origin(
                grid.row + row,
                grid.page_rows,
                out_height,
                output_h,
                grid.step_y * grid.scale,
                flush,
                even_scale,
            )
        };

        let batch: u32 = narrow(grid.batch, "GPU tiling batch size")?;
        let columns = grid.column_count()?;

        ops.begin_group(base, group)?;
        let mut first = begin;
        while first < end {
            // Tiles in this batch: a full batch, or what is left of the range.
            let real_count = batch.min(u32::try_from(end - first).unwrap_or(u32::MAX));
            let real: i32 = narrow(real_count, "GPU tiling batch size")?;
            let first_column: i32 = narrow(first % columns, "GPU tiling tile column")?;
            let first_row: i32 = narrow(first / columns, "GPU tiling tile row")?;
            ops.extract(&grid, first_column, first_row, real)?;
            ops.model(group)?;

            let last = first + u64::from(real_count) - 1;
            let last_row: i32 = narrow(last / columns, "GPU tiling tile row")?;
            let one_row = first_row == last_row;
            let left = column_start(if one_row { first_column } else { 0 });
            let top = row_start(first_row);
            let right_start = column_start(if one_row {
                narrow(last % columns, "GPU tiling tile column")?
            } else {
                grid.columns - 1
            });
            let bottom_start = row_start(last_row);
            let region_width = right_start - left + output_w.min(out_width - right_start);
            let region_height = bottom_start - top + output_h.min(out_height - bottom_start);
            if self.page.ring_strip
                && grid.strip_height > 0
                && top + region_height - self.committed_y > grid.strip_height
            {
                return Err(InferError::InvalidArgument(format!(
                    "GPU tiling strip of {} rows is smaller than the {} rows still being blended",
                    grid.strip_height,
                    top + region_height - self.committed_y
                )));
            }
            if grid.overlap == 0 {
                ops.copy(&grid, first_column, first_row, real)?;
            } else {
                ops.blend(
                    &grid,
                    BlendRegion {
                        first,
                        real,
                        left,
                        top,
                        width: region_width,
                        height: region_height,
                    },
                )?;
            }

            let next_row = if first + u64::from(real_count) < end {
                narrow(
                    (first + u64::from(real_count)) / columns,
                    "GPU tiling tile row",
                )?
            } else {
                -1
            };
            on_batch(ops, next_row, &mut self.committed_y)?;
            first += u64::from(batch);
        }
        Ok(())
    }

    /// Without a ring strip: runs every group, then normalizes the whole page.
    fn run_whole_page(&mut self, ops: &mut dyn TileOps, grid: &mut TileGrid) -> Result<()> {
        let page = self.page;
        for (i, group) in page.plan.groups.iter().enumerate() {
            grid.select(group)?;
            let tiles = group.first..grid.group_end(group)?;
            self.submit(ops, i == 0, group, *grid, tiles, &mut |_, _, _| Ok(()))?;
        }
        if grid.overlap != 0 {
            ops.finish(grid)?;
        }
        Ok(())
    }

    /// Ring strip with one band: normalizes output rows as soon as no later
    /// batch can blend into them.
    fn run_sequential_strips(&mut self, ops: &mut dyn TileOps, grid: &mut TileGrid) -> Result<()> {
        let page = self.page;
        let plan = &page.plan;
        let out_height = page.out_height;
        let (tile_out_h, output_step, flush_edges) =
            (page.tile_out_h, page.output_step, page.flush_edges);
        let even_scale = if grid.even != 0 { grid.scale } else { 0 };
        let row_start = |row: i32| -> i32 {
            tile_origin(
                row,
                plan.rows,
                out_height,
                tile_out_h,
                output_step,
                flush_edges,
                even_scale,
            )
        };
        for (i, group) in plan.groups.iter().enumerate() {
            grid.select(group)?;
            let selected = *grid;
            let columns = selected.column_count()?;
            let next_group_first = plan.groups.get(i + 1).map(|g| g.first);
            let mut on_batch = |ops: &mut dyn TileOps, next_row: i32, committed_y: &mut i32| {
                let ready = if next_row >= 0 {
                    row_start(next_row)
                } else if let Some(nf) = next_group_first {
                    row_start(narrow(nf / columns, "GPU tiling tile row")?)
                } else {
                    out_height
                };
                Self::flush_rows(ops, &selected, out_height, ready, committed_y)
            };
            let tiles = group.first..selected.group_end(group)?;
            self.submit(ops, i == 0, group, selected, tiles, &mut on_batch)?;
        }
        Ok(())
    }

    /// Ring strip with several bands of group shapes: runs each band chunk by
    /// chunk and normalizes rows as each chunk finishes.
    fn run_banded_strips(&mut self, ops: &mut dyn TileOps, grid: &mut TileGrid) -> Result<()> {
        let page = self.page;
        let plan = &page.plan;
        let out_height = page.out_height;
        let output_step = page.output_step;
        let mut b_start = 0usize;
        while b_start < plan.groups.len() {
            let mut b_end = b_start + 1;
            while b_end < plan.groups.len() && plan.groups[b_end].row == plan.groups[b_start].row {
                b_end += 1;
            }
            let band_rows = plan.groups[b_start].rows;
            let band_row = plan.groups[b_start].row;
            let next_band_y = if b_end < plan.groups.len() {
                plan.groups[b_end].row * output_step
            } else {
                out_height
            };
            if b_end - b_start == 1 {
                let group = &plan.groups[b_start];
                grid.select(group)?;
                let selected = *grid;
                let mut on_batch = |ops: &mut dyn TileOps, next_row: i32, committed_y: &mut i32| {
                    let target_y = if next_row >= 0 {
                        (band_row + next_row) * output_step
                    } else {
                        next_band_y
                    };
                    Self::flush_rows(ops, &selected, out_height, target_y, committed_y)
                };
                let tiles = group.first..selected.group_end(group)?;
                self.submit(ops, b_start == 0, group, selected, tiles, &mut on_batch)?;
            } else {
                let chunk_rows = TilePlan::band_chunk_rows(&plan.groups[b_start..b_end])?;
                let mut r = 0i32;
                while r < band_rows {
                    let r_end = band_rows.min(r + chunk_rows);
                    for (gi, group) in (b_start..b_end).zip(&plan.groups[b_start..b_end]) {
                        grid.select(group)?;
                        let columns = grid.column_count()?;
                        let begin_idx = narrow::<_, u64>(r, "GPU tiling tile row")? * columns;
                        let end_idx = narrow::<_, u64>(r_end, "GPU tiling tile row")? * columns;
                        self.submit(
                            ops,
                            gi == 0,
                            group,
                            *grid,
                            begin_idx..end_idx,
                            &mut |_, _, _| Ok(()),
                        )?;
                    }
                    let ready_y = if r_end < band_rows {
                        (band_row + r_end) * output_step
                    } else {
                        next_band_y
                    };
                    Self::flush_rows(ops, grid, out_height, ready_y, &mut self.committed_y)?;
                    r += chunk_rows;
                }
            }
            b_start = b_end;
        }
        Ok(())
    }
}
