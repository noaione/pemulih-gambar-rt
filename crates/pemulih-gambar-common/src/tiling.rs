use crate::model::{IoDesc, Shape};
use crate::{CommonError, Result};

/// Converts between integer types, failing instead of truncating or wrapping.
fn convert<T, U>(value: T, what: &str) -> Result<U>
where
    T: Copy + std::fmt::Display,
    U: TryFrom<T>,
{
    U::try_from(value)
        .map_err(|_| CommonError::InvalidInput(format!("Tiling {what} {value} is out of range")))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum PageFormat {
    #[default]
    U8 = 0,
    Float32 = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum OverlapMethod {
    #[default]
    Centered = 0,
    Linear = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum TileLayout {
    #[default]
    Default = 0,
    Even = 1,
    FewestEven = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TilingOptions {
    pub tile_size: u32,
    pub batch_size: u32,
    pub overlap: u32,
    pub background: u32,
    pub output_format: PageFormat,
    pub overlap_method: OverlapMethod,
    pub layout: TileLayout,
}

impl Default for TilingOptions {
    fn default() -> Self {
        Self {
            tile_size: 512,
            batch_size: 1,
            overlap: 0,
            background: 255,
            output_format: PageFormat::U8,
            overlap_method: OverlapMethod::Centered,
            layout: TileLayout::Default,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TilingConstraints {
    pub alignment: i32,
    pub minimum: i32,
    pub internal_border: i32,
    pub fixed_spatial_through: i32,
}

impl Default for TilingConstraints {
    fn default() -> Self {
        Self {
            alignment: 1,
            minimum: 1,
            internal_border: 0,
            fixed_spatial_through: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileGroup {
    pub row: i32,
    pub column: i32,
    pub rows: i32,
    pub columns: i32,
    pub shape: Shape,
    pub io: IoDesc,
    pub first: u64,
    pub tiles: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TilePlan {
    pub groups: Vec<TileGroup>,
    pub rows: i32,
    pub columns: i32,
    pub pixels: f64,
    pub calls: u64,
    pub replicate: bool,
}

fn gcd(mut a: i32, mut b: i32) -> i32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.abs().max(1)
}

impl TilePlan {
    pub fn is_sequential(&self) -> bool {
        self.groups.iter().all(|g| {
            g.row == 0 && g.column == 0 && g.rows == self.rows && g.columns == self.columns
        })
    }

    pub fn band_chunk_rows(band: &[TileGroup]) -> Result<i32> {
        let mut chunk_rows = 1i32;
        for g in band {
            let g_batch: i32 = convert(g.shape.dimensions[0], "batch size")?;
            let g_rows = (g_batch + g.columns - 1) / g.columns;
            chunk_rows = chunk_rows.max(g_rows);
        }
        if let Some(first) = band.first() {
            let b0: i32 = convert(first.shape.dimensions[0], "batch size")?;
            let cycle = b0 / gcd(b0, first.columns);
            if cycle <= 4 {
                chunk_rows = chunk_rows.max(cycle);
            }
        }
        Ok(chunk_rows)
    }

    /// Ring-strip height in output pixels when `overlap > 0` and normalizing to
    /// `u8`, or `0` when the whole page fits in one strip.
    pub fn strip_height(
        &self,
        out_height: i32,
        core_h: i32,
        output_step: i32,
        context: i32,
        scale: i32,
    ) -> Result<i32> {
        let mut strip_h = 0i32;
        if self.is_sequential() {
            let max_batch = self
                .groups
                .iter()
                .map(|g| g.shape.dimensions[0])
                .max()
                .unwrap_or(1);
            let max_batch: i32 = convert(max_batch, "batch size")?;
            let tile_out_h = core_h * scale;
            let max_batch_rows = if max_batch > 1 {
                1 + (max_batch - 2) / self.columns
            } else {
                0
            };
            let strip_rows =
                i64::from(max_batch_rows) * i64::from(output_step) + i64::from(tile_out_h);
            strip_h = convert(i64::from(out_height).min(strip_rows), "strip height")?;
        } else {
            let mut b_start = 0usize;
            while b_start < self.groups.len() {
                let mut b_end = b_start + 1;
                while b_end < self.groups.len()
                    && self.groups[b_end].row == self.groups[b_start].row
                {
                    b_end += 1;
                }
                let band_tile_h: i32 =
                    convert(self.groups[b_start].shape.dimensions[2], "tile height")?;
                let band_out_h = (band_tile_h - 2 * context) * scale;
                if b_end - b_start == 1 {
                    let g = &self.groups[b_start];
                    let g_batch: i32 = convert(g.shape.dimensions[0], "batch size")?;
                    let max_batch_rows = (g_batch - 1 + g.columns - 1) / g.columns;
                    strip_h =
                        strip_h.max(out_height.min(max_batch_rows * output_step + band_out_h));
                } else {
                    let chunk_rows = Self::band_chunk_rows(&self.groups[b_start..b_end])?;
                    strip_h =
                        strip_h.max(out_height.min((chunk_rows - 1) * output_step + band_out_h));
                }
                b_start = b_end;
            }
        }
        if strip_h >= out_height {
            strip_h = 0;
        }
        Ok(strip_h)
    }
}

pub fn tile_origin(
    index: i32,
    count: i32,
    length: i32,
    core: i32,
    step: i32,
    flush_edges: bool,
    even_scale: i32,
) -> i32 {
    if even_scale != 0 && count > 1 {
        let origin = i64::from(index) * i64::from((length - core) / even_scale)
            / i64::from(count - 1)
            * i64::from(even_scale);
        // In range for `index < count`, since the origin never passes `length - core`.
        return i32::try_from(origin).unwrap_or(i32::MAX);
    }
    if flush_edges && index == count - 1 {
        if length > core { length - core } else { 0 }
    } else {
        index * step
    }
}

pub const fn tile_count(length: i32, overlap: i32, step: i32) -> i32 {
    if length <= overlap {
        1
    } else {
        1 + (length - overlap - 1) / step
    }
}

pub const fn align_tile(length: i64, alignment: i64) -> i64 {
    ((length + alignment - 1) / alignment) * alignment
}

/// Minimum spatial bucket for variable and `"even"` tile sizes, capping
/// distinct compiled/cached kernel shapes while preserving larger alignments.
pub const SHAPE_BUCKET: i32 = 16;

pub fn even_tile_size(
    length: i32,
    count: i32,
    overlap: i32,
    context: i32,
    minimum: i32,
    maximum: i32,
    alignment: i32,
) -> i32 {
    let covered = i64::from(length) + i64::from(count - 1) * i64::from(overlap);
    let needed = i64::from(minimum)
        .max((covered + i64::from(count) - 1) / i64::from(count) + 2 * i64::from(context));
    // Saturates at `i32::MAX`; a tile that large fails the model's shape checks.
    let to_i32 = |v: i64| i32::try_from(v).unwrap_or(i32::MAX);
    if alignment <= 1 {
        return to_i32(needed);
    }
    let aligned = align_tile(needed, i64::from(alignment));
    if aligned <= i64::from(maximum) {
        to_i32(aligned)
    } else {
        to_i32(needed)
    }
}

/// Page and tiling parameters for [`plan_tiles`].
#[derive(Debug, Clone, Copy)]
pub struct PlanTilesInput {
    pub channels: u32,
    pub constraints: TilingConstraints,
    pub height: i32,
    pub width: i32,
    pub tile: i32,
    pub batch: i32,
    pub overlap: i32,
    /// Border pixels each tile reads beyond its core.
    pub context: i32,
    pub scale: i32,
    /// Allows edge groups with their own tile shapes.
    pub variable: bool,
    /// Splits the page into evenly sized tiles.
    pub even: bool,
    /// Aligns even tile sizes to the model's alignment.
    pub align_even: bool,
}

pub fn plan_tiles<F>(input: &PlanTilesInput, describe: F) -> Result<TilePlan>
where
    F: Fn(Shape) -> Result<IoDesc>,
{
    let PlanTilesInput {
        channels,
        constraints,
        height,
        width,
        tile,
        batch,
        overlap,
        context,
        scale,
        variable,
        even,
        align_even,
    } = *input;
    let core = tile - 2 * context;
    let step = core - overlap;
    let columns = tile_count(width, overlap, step);
    let rows = tile_count(height, overlap, step);
    // Sizes and counts become shape dimensions, so they must be non-negative.
    let batch_n: u32 = convert(batch, "batch")?;
    let tile_n: u32 = convert(tile, "size")?;
    let page_tiles = u64::from(convert::<_, u32>(rows, "row count")?)
        * u64::from(convert::<_, u32>(columns, "column count")?);
    // Tiles per call: the batch, or fewer when only that many tiles are left.
    let call_tiles = |useful: u64| batch_n.min(u32::try_from(useful).unwrap_or(u32::MAX));

    let fixed = || -> Result<TilePlan> {
        let shape = Shape::nchw(batch_n, channels, tile_n, tile_n);
        Ok(TilePlan {
            groups: vec![TileGroup {
                row: 0,
                column: 0,
                rows,
                columns,
                shape,
                io: describe(shape)?,
                first: 0,
                tiles: 0,
            }],
            rows,
            columns,
            pixels: 0.0,
            calls: 0,
            replicate: false,
        })
    };

    if !variable {
        return fixed();
    }

    if even {
        if tile < constraints.minimum {
            return Err(CommonError::InvalidInput(
                "Tile is smaller than the model's minimum spatial size".into(),
            ));
        }
        let minimum = constraints
            .minimum
            .max(tile.min(constraints.fixed_spatial_through));
        let even_alignment = if align_even {
            SHAPE_BUCKET.max(constraints.alignment)
        } else {
            0
        };
        let useful = page_tiles;
        let n = call_tiles(useful);
        let tile_h: u32 = convert(
            even_tile_size(
                height,
                rows,
                overlap,
                context,
                minimum,
                tile,
                even_alignment,
            ),
            "height",
        )?;
        let tile_w: u32 = convert(
            even_tile_size(
                width,
                columns,
                overlap,
                context,
                minimum,
                tile,
                even_alignment,
            ),
            "width",
        )?;
        let mut shape = Shape::nchw(n, channels, tile_h, tile_w);
        let mut groups = vec![TileGroup {
            row: 0,
            column: 0,
            rows,
            columns,
            shape,
            io: describe(shape)?,
            first: 0,
            tiles: 0,
        }];
        let tail: u32 = convert(useful % u64::from(n), "tail batch")?;
        if tail != 0 {
            groups[0].tiles = useful - u64::from(tail);
            shape.dimensions[0] = tail;
            groups.push(TileGroup {
                row: 0,
                column: 0,
                rows,
                columns,
                shape,
                io: describe(shape)?,
                first: useful - u64::from(tail),
                tiles: u64::from(tail),
            });
        }
        return Ok(TilePlan {
            groups,
            rows,
            columns,
            pixels: 0.0,
            calls: 0,
            replicate: true,
        });
    }

    if tile <= constraints.fixed_spatial_through {
        let mut plan = fixed()?;
        plan.replicate = true;
        let useful = page_tiles;
        let tail: u32 = convert(useful % u64::from(batch_n), "tail batch")?;
        if tail != 0 {
            let mut last = plan.groups[0].clone();
            last.shape.dimensions[0] = tail;
            last.io = describe(last.shape)?;
            if useful == u64::from(tail) {
                plan.groups[0] = last;
            } else {
                plan.groups[0].tiles = useful - u64::from(tail);
                last.first = useful - u64::from(tail);
                last.tiles = u64::from(tail);
                plan.groups.push(last);
            }
        }
        return Ok(plan);
    }

    if tile < constraints.minimum {
        return Err(CommonError::InvalidInput(
            "Tile is smaller than the model's minimum spatial size".into(),
        ));
    }

    let bucket = SHAPE_BUCKET.max(constraints.alignment);
    let tolerance = 64.min(tile / 8);
    let may_absorb = |length: i32, count: i32| -> i32 {
        i32::from(
            count > 1
                && i64::from(length) - (i64::from(count - 2) * i64::from(step) + i64::from(core))
                    <= i64::from(tolerance),
        )
    };
    #[derive(Clone, Copy)]
    struct Span {
        first: i32,
        count: i32,
        tile: i64,
    }
    let spans = |length: i32, count: i32| -> [Span; 2] {
        let needed =
            i64::from(length) - i64::from(count - 1) * i64::from(step) + 2 * i64::from(context);
        let mut tail = align_tile(
            needed.max(i64::from(constraints.minimum)),
            i64::from(bucket),
        );
        if needed <= i64::from(tile) {
            tail = tail.min(i64::from(tile));
        }
        if tail == i64::from(tile) {
            [
                Span {
                    first: 0,
                    count,
                    tile: i64::from(tile),
                },
                Span {
                    first: 0,
                    count: 0,
                    tile: 0,
                },
            ]
        } else {
            [
                Span {
                    first: 0,
                    count: count - 1,
                    tile: i64::from(tile),
                },
                Span {
                    first: count - 1,
                    count: 1,
                    tile: tail,
                },
            ]
        }
    };

    let mut best: Option<TilePlan> = match fixed() {
        Ok(mut plan) => {
            let useful = page_tiles;
            let calls = 1 + (useful - 1) / u64::from(batch_n);
            let padded = align_tile(
                i64::from(tile) + i64::from(constraints.internal_border),
                i64::from(constraints.alignment),
            ) as f64;
            plan.calls = calls;
            plan.pixels = ((calls * u64::from(batch_n)) as f64) * padded * padded;
            Some(plan)
        }
        Err(e @ CommonError::Allocation(_)) => return Err(e),
        Err(_) => None,
    };

    let max_dy = may_absorb(height, rows);
    let max_dx = may_absorb(width, columns);
    for dy in 0..=max_dy {
        for dx in 0..=max_dx {
            let cand_rows = rows - dy;
            let cand_cols = columns - dx;
            let mut groups = Vec::with_capacity(4);
            let mut pixels = 0.0f64;
            let mut calls = 0u64;
            let mut valid = true;
            for y in spans(height, cand_rows) {
                for x in spans(width, cand_cols) {
                    if x.count == 0 || y.count == 0 {
                        continue;
                    }
                    if y.tile.max(x.tile) > i64::from(i32::MAX / scale) {
                        valid = false;
                        continue;
                    }
                    let useful = convert::<_, u64>(y.count, "row count")?
                        * convert::<_, u64>(x.count, "column count")?;
                    let n = call_tiles(useful);
                    let shape = Shape::nchw(
                        n,
                        channels,
                        convert(y.tile, "height")?,
                        convert(x.tile, "width")?,
                    );
                    match describe(shape) {
                        Ok(io) => {
                            groups.push(TileGroup {
                                row: y.first,
                                column: x.first,
                                rows: y.count,
                                columns: x.count,
                                shape,
                                io,
                                first: 0,
                                tiles: 0,
                            });
                        }
                        Err(e @ CommonError::Allocation(_)) => return Err(e),
                        Err(_) => {
                            valid = false;
                            continue;
                        }
                    }
                    let g_calls = 1 + (useful - 1) / u64::from(n);
                    let padded_h = align_tile(
                        y.tile + i64::from(constraints.internal_border),
                        i64::from(constraints.alignment),
                    ) as f64;
                    let padded_w = align_tile(
                        x.tile + i64::from(constraints.internal_border),
                        i64::from(constraints.alignment),
                    ) as f64;
                    pixels += ((g_calls * u64::from(n)) as f64) * padded_h * padded_w;
                    calls += g_calls;
                }
            }
            if valid {
                let better = match &best {
                    None => true,
                    Some(prev) => {
                        (pixels, calls, groups.len()) < (prev.pixels, prev.calls, prev.groups.len())
                    }
                };
                if better {
                    best = Some(TilePlan {
                        groups,
                        rows: cand_rows,
                        columns: cand_cols,
                        pixels,
                        calls,
                        replicate: true,
                    });
                }
            }
        }
    }

    let mut chosen = best.ok_or_else(|| {
        CommonError::InvalidInput("No variable tile layout fits the model's input limits".into())
    })?;
    chosen.replicate = true;
    Ok(chosen)
}

#[cfg(test)]
mod tests {
    use crate::model::{Dtype, TensorDesc};

    use super::*;

    fn dummy_describe(shape: Shape) -> Result<IoDesc> {
        let elems = shape
            .dimensions
            .iter()
            .copied()
            .map(u64::from)
            .product::<u64>();
        Ok(IoDesc {
            input: TensorDesc {
                name: "input",
                shape,
                dtype: Dtype::Float16,
                bytes: elems * 2,
            },
            output: TensorDesc {
                name: "output",
                shape,
                dtype: Dtype::Float16,
                bytes: elems * 2,
            },
        })
    }

    #[test]
    fn even_tile_size_respects_requested_alignment() {
        assert_eq!(even_tile_size(100, 1, 0, 0, 1, 128, 0), 100);
        assert_eq!(even_tile_size(100, 1, 0, 0, 1, 128, 16), 112);
        assert_eq!(even_tile_size(100, 1, 0, 0, 1, 128, 32), 128);
        // Falls back to unaligned `needed` when aligning exceeds `maximum`.
        assert_eq!(even_tile_size(120, 1, 0, 0, 1, 124, 16), 120);
    }

    #[test]
    fn variable_fixed_spatial_through_sets_replicate() {
        let plan = plan_tiles(
            &PlanTilesInput {
                channels: 3,
                constraints: TilingConstraints {
                    alignment: 16,
                    minimum: 1,
                    internal_border: 0,
                    fixed_spatial_through: 128,
                },
                height: 200,
                width: 200,
                tile: 128,
                batch: 16,
                overlap: 0,
                context: 0,
                scale: 1,
                variable: true,
                even: false,
                align_even: false,
            },
            dummy_describe,
        )
        .unwrap();
        assert!(plan.replicate);
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(plan.groups[0].shape, Shape::nchw(4, 3, 128, 128));
    }
}
