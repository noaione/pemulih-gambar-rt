//! GateRV2 HIP adapter for the FP16/mixed NHWC path with FP32 linear attention.

use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::ptr;

use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelInfo, ModelPackage, Precision, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_hip::{Device, DeviceBuffer, GraphExec, Kernel, Module, PinnedBuffer, Stream};

use super::hip_weights::pack_weights;
use super::network::{Architecture, Latent, Level, Meta, Network, parse_architecture};
use super::{GaterShape, MAX_LEVELS};
use crate::error::{InferError, Result, narrow};
use crate::kernel::KernelSession;
use crate::kernels::hip_page::{self, HipTilerSession, PageMemory};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

const THREADS: usize = 256;
const MISSING: u64 = u64::MAX;

fn hip_error(error: pemulih_gambar_hip::Error) -> InferError {
    if error.is_out_of_memory() {
        InferError::OutOfMemory(error.to_string())
    } else {
        InferError::InvalidArgument(error.to_string())
    }
}

fn checked_shape(arch: Architecture, shape: Shape) -> Result<GaterShape> {
    if shape.rank != 4 || shape.dimensions[1] != 3 {
        return Err(InferError::InvalidArgument(
            "GateRV2 input requires RGB NCHW".into(),
        ));
    }
    let n = shape.dimensions[0];
    let h = shape.dimensions[2];
    let w = shape.dimensions[3];
    if n == 0 || h == 0 || w == 0 || n > 4096 || h > 65536 || w > 65536 {
        return Err(InferError::InvalidArgument(
            "Batch, height and width must be positive and fit native indexing".into(),
        ));
    }
    let n: i32 = narrow(n, "GateRV2 batch")?;
    let h: i32 = narrow(h, "GateRV2 height")?;
    let w: i32 = narrow(w, "GateRV2 width")?;
    let align = arch.alignment;
    let pad_h = (align - h % align) % align;
    let pad_w = (align - w % align) % align;
    if pad_h >= h || pad_w >= w {
        return Err(InferError::InvalidArgument(format!(
            "GateRV2 reflection padding is invalid for {h}x{w}"
        )));
    }
    Ok(GaterShape { n, h, w })
}

fn padded_shape(arch: Architecture, shape: GaterShape) -> GaterShape {
    let align = arch.alignment;
    GaterShape {
        n: shape.n,
        h: (shape.h + align - 1) / align * align,
        w: (shape.w + align - 1) / align * align,
    }
}

fn total_elements(arch: Architecture, shape: GaterShape) -> Result<()> {
    let total = (shape.n as u64) * (shape.h as u64) * (shape.w as u64) * 3 * arch.base as u64;
    if total > (i32::MAX as u64) - 256 {
        return Err(InferError::InvalidArgument(
            "Requested shape exceeds native tensor indexing limits".into(),
        ));
    }
    Ok(())
}

fn tokens(arch: Architecture, shape: GaterShape) -> i32 {
    (shape.h >> arch.levels) * (shape.w >> arch.levels)
}

fn chunks(arch: Architecture, shape: GaterShape) -> i32 {
    (tokens(arch, shape) + 63) / 64
}

fn io_bytes_for(shape: GaterShape, fp16: bool) -> u64 {
    (shape.n as u64) * 3 * (shape.h as u64) * (shape.w as u64) * if fp16 { 2 } else { 4 }
}

fn gate_grid(dim: i32, h: i32, w: i32, n: i32) -> (u32, u32, u32) {
    let columns = 256 / (dim / 2);
    (
        ((w + columns - 1) / columns) as u32,
        ((h + 3) / 4) as u32,
        n as u32,
    )
}

struct Layout {
    arena_bytes: usize,
    local_part_bytes: usize,
    multiplier_bytes: usize,
    skips: [usize; MAX_LEVELS],
    projected: [usize; MAX_LEVELS + 1],
    downsampled: [usize; MAX_LEVELS],
    upsampled: [usize; MAX_LEVELS],
    norm: usize,
    gated: usize,
    latent_x: usize,
    qkv: usize,
    key_sum: usize,
    value_sum: usize,
    matrix: usize,
    key_part: usize,
    value_part: usize,
    matrix_part: usize,
}

fn to_usize(value: u64, label: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| InferError::InvalidArgument(format!("{label} overflow")))
}

fn layout_for(arch: Architecture, padded: GaterShape, fp32: bool) -> Result<Layout> {
    let n = padded.n as u64;
    let pixels = (padded.h as u64) * (padded.w as u64);
    let levels = arch.levels;
    let elem = if fp32 { 4u64 } else { 2u64 };
    let aligned = |b: u64| (b + 255) & !255;
    let features = |level: usize| n * (arch.dim(level) as u64) * (pixels >> (2 * level)) * elem;
    let mut prefix = 0u64;
    let mut skip_offsets_all = [0u64; MAX_LEVELS + 1];
    let mut skip_ends = [0u64; MAX_LEVELS + 1];
    let mut projection_sizes = [0u64; MAX_LEVELS + 1];
    for level in 0..=levels {
        let off = prefix;
        prefix += aligned(features(level));
        skip_offsets_all[level] = off;
        skip_ends[level] = prefix;
    }
    let mut reserve = |bytes: u64| -> u64 {
        let off = prefix;
        prefix += aligned(bytes);
        off
    };
    let latent_dim = arch.latent_dim() as u64;
    let keys = arch.keys() as u64;
    let t = pixels >> (2 * levels);
    let c = t.div_ceil(64);
    let qkv_offset = reserve(n * t * (2 * keys + latent_dim) * 4);
    let key_offset = reserve(n * keys * 4);
    let value_offset = reserve(n * latent_dim * 4);
    let matrix_offset = reserve(n * keys * latent_dim * 4);
    let key_part_offset = reserve(if c > 1 { n * c * keys * 4 } else { 0 });
    let value_part_offset = reserve(if c > 1 { n * c * latent_dim * 4 } else { 0 });
    let matrix_part_offset = reserve(if c > 1 {
        n * c * keys * latent_dim * 4
    } else {
        0
    });
    projection_sizes[levels] = aligned(3 * features(levels));
    let mut projection_end = prefix + projection_sizes[levels];
    for level in 0..levels {
        let size = features(level);
        projection_sizes[level] = aligned(3 * size).max(aligned(size) + aligned(2 * size));
        projection_end = projection_end
            .max(skip_ends[level] + projection_sizes[level])
            .max(skip_ends[level + 1] + aligned(size));
    }
    let share_norm = arch.base != 48;
    let gate_bytes = aligned(3 * features(0) / 2);
    let gate_offset = projection_end + if share_norm { 0 } else { aligned(features(0)) };
    let arena_bytes = gate_offset + gate_bytes;

    let mut skips = [0usize; MAX_LEVELS];
    for level in 0..levels {
        skips[level] = to_usize(skip_offsets_all[level], "GateRV2 skip offset")?;
    }
    let mut projected = [0usize; MAX_LEVELS + 1];
    let mut downsampled = [0usize; MAX_LEVELS];
    let mut upsampled = [0usize; MAX_LEVELS];
    for level in 0..levels {
        projected[level] = to_usize(
            projection_end - projection_sizes[level],
            "GateRV2 projected",
        )?;
        downsampled[level] = to_usize(
            projection_end - aligned(features(level + 1)),
            "GateRV2 downsampled",
        )?;
        upsampled[level] = to_usize(
            projection_end - aligned(features(level)),
            "GateRV2 upsampled",
        )?;
    }
    projected[levels] = to_usize(
        projection_end - projection_sizes[levels],
        "GateRV2 projected latent",
    )?;

    let mut parts = 0u64;
    for level in 0..levels {
        let dim = arch.dim(level);
        let grid = gate_grid(dim, padded.h >> level, padded.w >> level, 1);
        parts = parts.max(u64::from(grid.0) * u64::from(grid.1) * dim.cast_unsigned() as u64);
    }
    let local_part_bytes = to_usize(n * parts * 4, "GateRV2 local_part bytes")?;
    let multiplier_bytes = to_usize(n * 256 * 4, "GateRV2 multiplier bytes")?;

    Ok(Layout {
        arena_bytes: to_usize(arena_bytes, "GateRV2 arena bytes")?,
        local_part_bytes,
        multiplier_bytes,
        skips,
        projected,
        downsampled,
        upsampled,
        norm: to_usize(projection_end, "GateRV2 norm offset")?,
        gated: to_usize(gate_offset, "GateRV2 gated offset")?,
        latent_x: to_usize(skip_offsets_all[levels], "GateRV2 latent offset")?,
        qkv: to_usize(qkv_offset, "GateRV2 qkv offset")?,
        key_sum: to_usize(key_offset, "GateRV2 key offset")?,
        value_sum: to_usize(value_offset, "GateRV2 value offset")?,
        matrix: to_usize(matrix_offset, "GateRV2 matrix offset")?,
        key_part: if c > 1 {
            to_usize(key_part_offset, "GateRV2 key part offset")?
        } else {
            0
        },
        value_part: if c > 1 {
            to_usize(value_part_offset, "GateRV2 value part offset")?
        } else {
            0
        },
        matrix_part: if c > 1 {
            to_usize(matrix_part_offset, "GateRV2 matrix part offset")?
        } else {
            0
        },
    })
}

fn pick_tiles(cout: i32) -> i32 {
    for tiles in (1..=8).rev() {
        let channels = 16 * tiles;
        if cout > 0 && cout % channels == 0 {
            return tiles;
        }
    }
    ((cout + 15) / 16).clamp(1, 8)
}

#[derive(Clone, Copy)]
struct Projection {
    out: *mut c_void,
    input: *mut c_void,
    input_stride: i32,
    cin: i32,
    cout: i32,
    rows: i32,
    weight_idx: usize,
    bias_idx: usize,
    fp32_output: bool,
}

struct PixelNorm {
    name: &'static str,
    out_x: *mut c_void,
    out_norm: *mut c_void,
    a: *mut c_void,
    b: *mut c_void,
    vec: *mut c_void,
    scale: Option<usize>,
    offset: Option<usize>,
    channels: i32,
    pixels: i32,
    width: i32,
}

struct Forward<'a, 'm> {
    list: Launches<'m>,
    arch: Architecture,
    network: &'a Network,
    offsets32: &'a [u64],
    offsets16: &'a [u64],
    weights32: *mut c_void,
    weights16: *mut c_void,
    no_matmul: bool,
    fp16: bool,
    padded: GaterShape,
    request: GaterShape,
    norm: *mut c_void,
    gated: *mut c_void,
    skips: [*mut c_void; MAX_LEVELS],
    projected: [*mut c_void; MAX_LEVELS + 1],
    downsampled: [*mut c_void; MAX_LEVELS],
    upsampled: [*mut c_void; MAX_LEVELS],
    latent_x: *mut c_void,
    qkv: *mut c_void,
    key_sum: *mut c_void,
    value_sum: *mut c_void,
    matrix: *mut c_void,
    key_part: *mut c_void,
    value_part: *mut c_void,
    matrix_part: *mut c_void,
    local_part: *mut c_void,
    multiplier: *mut c_void,
    input_rgb: *mut c_void,
    output_rgb: *mut c_void,
}

impl<'a, 'm> Forward<'a, 'm> {
    fn param(&self, index: usize) -> Result<*mut c_void> {
        let off = self
            .offsets32
            .get(index)
            .copied()
            .filter(|&value| value != MISSING)
            .ok_or_else(|| {
                InferError::InvalidArgument("GateRV2 parameter has no FP32 copy".into())
            })?;
        Ok(self.weights32.wrapping_byte_add(off as usize))
    }

    fn filter(&self, index: usize) -> Result<*mut c_void> {
        let off = self
            .offsets16
            .get(index)
            .copied()
            .filter(|&value| value != MISSING)
            .ok_or_else(|| {
                InferError::InvalidArgument("GateRV2 parameter has no FP16 copy".into())
            })?;
        Ok(self.weights16.wrapping_byte_add(off as usize))
    }

    fn push(&mut self, name: &str, grid: [u32; 3], threads: u32, args: Vec<Arg>) -> Result<()> {
        self.list.push(name, grid, threads, args)
    }

    fn elementwise(&mut self, name: &str, total: i32, mut args: Vec<Arg>) -> Result<()> {
        if total <= 0 {
            return Err(InferError::InvalidArgument(
                "GateRV2 elementwise launch has no work".into(),
            ));
        }
        args.push(total.into());
        let grid = [((total as usize).div_ceil(THREADS)).max(1) as u32, 1, 1];
        self.push(name, grid, THREADS as u32, args)
    }

    fn proj(&mut self, proj: Projection) -> Result<()> {
        let weight = self.filter(proj.weight_idx)?;
        let bias = self.param(proj.bias_idx)?;
        if self.no_matmul {
            let name = if proj.fp32_output {
                "gaterv2_proj_f32"
            } else {
                "gaterv2_proj_h"
            };
            let grid = [
                ((proj.rows as usize).div_ceil(64)).max(1) as u32,
                ((proj.cout as usize).div_ceil(32)).max(1) as u32,
                1,
            ];
            self.push(
                name,
                grid,
                128,
                vec![
                    proj.out.into(),
                    proj.input.into(),
                    weight.into(),
                    bias.into(),
                    1i32.into(),
                    proj.rows.into(),
                    proj.input_stride.into(),
                    proj.cin.into(),
                    proj.cout.into(),
                    1i32.into(),
                    1i32.into(),
                ],
            )
        } else {
            let tiles = pick_tiles(proj.cout);
            let name = if proj.fp32_output {
                format!("gaterv2_proj_lds_f32_{tiles}")
            } else {
                format!("gaterv2_proj_lds_h_{tiles}")
            };
            let grid = [
                ((proj.rows as usize).div_ceil(64)).max(1) as u32,
                ((proj.cout as usize).div_ceil((16 * tiles) as usize)).max(1) as u32,
                1,
            ];
            self.push(
                &name,
                grid,
                128,
                vec![
                    proj.out.into(),
                    proj.input.into(),
                    weight.into(),
                    bias.into(),
                    proj.rows.into(),
                    proj.input_stride.into(),
                    proj.cin.into(),
                    proj.cout.into(),
                ],
            )
        }
    }

    fn conv3(
        &mut self,
        out: *mut c_void,
        input: *mut c_void,
        h: i32,
        w: i32,
        cin: i32,
        cout: i32,
        weight_idx: usize,
    ) -> Result<()> {
        let weight = self.filter(weight_idx)?;
        let sites = (self.padded.n as usize) * (h as usize) * (w as usize);
        if self.no_matmul {
            let null: *mut c_void = ptr::null_mut();
            let grid = [
                sites.div_ceil(64).max(1) as u32,
                (cout as usize).div_ceil(32).max(1) as u32,
                1,
            ];
            self.push(
                "gaterv2_conv3_h",
                grid,
                128,
                vec![
                    out.into(),
                    input.into(),
                    weight.into(),
                    null.into(),
                    h.into(),
                    w.into(),
                    cin.into(),
                    cin.into(),
                    cout.into(),
                    self.padded.n.into(),
                    3i32.into(),
                ],
            )
        } else {
            let tiles = pick_tiles(cout);
            let name = format!("gaterv2_conv3_lds_h_{tiles}");
            let grid = [
                sites.div_ceil(64).max(1) as u32,
                (cout as usize).div_ceil((16 * tiles) as usize).max(1) as u32,
                1,
            ];
            self.push(
                &name,
                grid,
                128,
                vec![
                    out.into(),
                    input.into(),
                    weight.into(),
                    h.into(),
                    w.into(),
                    cin.into(),
                    cin.into(),
                    cout.into(),
                    self.padded.n.into(),
                ],
            )
        }
    }

    fn pixel_norm(&mut self, args: PixelNorm) -> Result<()> {
        if args.channels <= 0 || args.channels % 8 != 0 {
            return Err(InferError::InvalidArgument(format!(
                "GateRV2 cannot normalize {} channels",
                args.channels
            )));
        }
        let vectors = args.channels / 8;
        let mut lanes = 1i32;
        while vectors > 4 * lanes {
            lanes *= 2;
        }
        if vectors % lanes != 0 || lanes > 32 {
            return Err(InferError::InvalidArgument(format!(
                "GateRV2 cannot normalize {} channels",
                args.channels
            )));
        }
        let null: *mut c_void = ptr::null_mut();
        let (scale_ptr, offset_ptr) = if args.out_norm.is_null() {
            (null, null)
        } else {
            let scale = args.scale.ok_or_else(|| {
                InferError::InvalidArgument("GateRV2 missing norm scale parameter".into())
            })?;
            let offset = args.offset.ok_or_else(|| {
                InferError::InvalidArgument("GateRV2 missing norm offset parameter".into())
            })?;
            (self.param(scale)?, self.param(offset)?)
        };
        let total = self.padded.n * args.pixels;
        let grid = [
            ((total as usize) * (lanes as usize))
                .div_ceil(THREADS)
                .max(1) as u32,
            1,
            1,
        ];
        let inverse_root = (1.0f64 / (args.channels as f64).sqrt()) as f32;
        self.push(
            args.name,
            grid,
            THREADS as u32,
            vec![
                args.out_x.into(),
                args.out_norm.into(),
                args.a.into(),
                args.b.into(),
                args.vec.into(),
                scale_ptr.into(),
                offset_ptr.into(),
                args.channels.into(),
                lanes.into(),
                args.pixels.into(),
                args.width.into(),
                inverse_root.into(),
                total.into(),
            ],
        )
    }

    fn meta(
        &mut self,
        m: Meta,
        x: *mut c_void,
        expanded: *mut c_void,
        h: i32,
        w: i32,
        next: Option<(usize, usize)>,
    ) -> Result<()> {
        let n = self.padded.n;
        let pixels = h * w;
        let rows = n * pixels;
        let dim = m.dim;
        let hidden = 3 * dim / 2;
        let full_tile = dim == 32 && h == 128 && w == 128;

        self.proj(Projection {
            out: expanded,
            input: self.norm,
            input_stride: dim,
            cin: dim,
            cout: 2 * dim,
            rows,
            weight_idx: m.expand_w,
            bias_idx: m.expand_b,
            fp32_output: false,
        })?;

        let grid = gate_grid(dim, h, w, n);
        let tiles = (grid.0 as i32)
            .checked_mul(grid.1 as i32)
            .ok_or_else(|| InferError::InvalidArgument("GateRV2 gate tile overflow".into()))?;
        let local_name = if full_tile {
            "local_gate32_128"
        } else {
            "local_gate"
        };
        let local_w = self.param(m.local_w)?;
        let local_b = self.param(m.local_b)?;
        self.push(
            local_name,
            [grid.0, grid.1, grid.2],
            THREADS as u32,
            vec![
                self.gated.into(),
                self.local_part.into(),
                expanded.into(),
                local_w.into(),
                local_b.into(),
                dim.into(),
                h.into(),
                w.into(),
            ],
        )?;
        let sca_w = self.param(m.sca_w)?;
        let sca_b = self.param(m.sca_b)?;
        let gamma0 = self.param(m.gamma0)?;
        self.push(
            "pool_project",
            [n as u32, ((dim + 7) / 8) as u32, 1],
            THREADS as u32,
            vec![
                self.multiplier.into(),
                self.local_part.into(),
                sca_w.into(),
                sca_b.into(),
                gamma0.into(),
                dim.into(),
                tiles.into(),
                pixels.into(),
            ],
        )?;
        let scaled_name = if full_tile {
            "pixel_norm_scaled32_128"
        } else {
            "pixel_norm_3"
        };
        self.pixel_norm(PixelNorm {
            name: scaled_name,
            out_x: x,
            out_norm: self.norm,
            a: self.gated,
            b: x,
            vec: self.multiplier,
            scale: Some(m.glob_scale),
            offset: Some(m.glob_offset),
            channels: dim,
            pixels,
            width: w,
        })?;

        self.proj(Projection {
            out: expanded,
            input: self.norm,
            input_stride: dim,
            cin: dim,
            cout: 2 * hidden,
            rows,
            weight_idx: m.fc1_w,
            bias_idx: m.fc1_b,
            fp32_output: false,
        })?;
        let sq_w = self.param(m.square_w)?;
        let sq_b = self.param(m.square_b)?;
        let rw_w = self.param(m.row_w)?;
        let rw_b = self.param(m.row_b)?;
        let cl_w = self.param(m.column_w)?;
        let cl_b = self.param(m.column_b)?;
        let gate_vectors = rows * (hidden / 8);
        if full_tile {
            self.elementwise(
                "inception_gate32_128",
                gate_vectors,
                vec![
                    self.gated.into(),
                    expanded.into(),
                    sq_w.into(),
                    sq_b.into(),
                    rw_w.into(),
                    rw_b.into(),
                    cl_w.into(),
                    cl_b.into(),
                ],
            )?;
        } else if dim % 64 == 0 {
            let branch_vectors = (rows as u64) * u64::from((dim / 64).cast_unsigned());
            let direct: i32 = narrow(
                (9 * branch_vectors).div_ceil(THREADS as u64),
                "GateRV2 inception grid",
            )?;
            let branch: i32 = narrow(
                branch_vectors.div_ceil(THREADS as u64),
                "GateRV2 inception grid",
            )?;
            self.push(
                "inception_gate_aligned",
                [(direct as u32) + 3 * (branch as u32), 1, 1],
                THREADS as u32,
                vec![
                    self.gated.into(),
                    expanded.into(),
                    sq_w.into(),
                    sq_b.into(),
                    rw_w.into(),
                    rw_b.into(),
                    cl_w.into(),
                    cl_b.into(),
                    dim.into(),
                    h.into(),
                    w.into(),
                    rows.into(),
                    direct.into(),
                    branch.into(),
                ],
            )?;
        } else {
            self.elementwise(
                "inception_gate",
                gate_vectors,
                vec![
                    self.gated.into(),
                    expanded.into(),
                    sq_w.into(),
                    sq_b.into(),
                    rw_w.into(),
                    rw_b.into(),
                    cl_w.into(),
                    cl_b.into(),
                    dim.into(),
                    h.into(),
                    w.into(),
                ],
            )?;
        }

        self.proj(Projection {
            out: expanded,
            input: self.gated,
            input_stride: hidden,
            cin: hidden,
            cout: dim,
            rows,
            weight_idx: m.fc2_w,
            bias_idx: m.fc2_b,
            fp32_output: false,
        })?;
        let gamma1 = self.param(m.gamma1)?;
        let null: *mut c_void = ptr::null_mut();
        let (out_norm, scale, offset) = match next {
            Some((scale, offset)) => (self.norm, Some(scale), Some(offset)),
            None => (null, None, None),
        };
        let finish_name = if full_tile {
            if next.is_some() {
                "pixel_norm_mish32_128"
            } else {
                "pixel_mish32_128"
            }
        } else {
            "pixel_norm_2"
        };
        self.pixel_norm(PixelNorm {
            name: finish_name,
            out_x: x,
            out_norm,
            a: expanded,
            b: x,
            vec: gamma1,
            scale,
            offset,
            channels: dim,
            pixels,
            width: w,
        })
    }

    fn run_blocks(
        &mut self,
        blocks: &[Meta],
        x: *mut c_void,
        expanded: *mut c_void,
        h: i32,
        w: i32,
        after: Option<(usize, usize)>,
    ) -> Result<()> {
        for i in 0..blocks.len() {
            let next = if i + 1 < blocks.len() {
                Some((blocks[i + 1].norm_scale, blocks[i + 1].norm_offset))
            } else {
                after
            };
            self.meta(blocks[i], x, expanded, h, w, next)?;
        }
        Ok(())
    }

    fn latent(&mut self, block: Latent, next: Option<(usize, usize)>) -> Result<()> {
        let expanded = self.projected[self.arch.levels];
        let n = self.padded.n;
        let dim = self.arch.latent_dim();
        let keys = self.arch.keys();
        let t = tokens(self.arch, self.padded);
        let rows = n * t;
        let hidden = 3 * dim / 2;
        let stride = 2 * keys + dim;

        self.proj(Projection {
            out: expanded,
            input: self.norm,
            input_stride: dim,
            cin: dim,
            cout: 2 * hidden,
            rows,
            weight_idx: block.fc1_w,
            bias_idx: block.fc1_b,
            fp32_output: false,
        })?;
        let shifted = expanded.wrapping_byte_add(((2 * hidden - dim) as usize) * 2);
        self.proj(Projection {
            out: self.qkv,
            input: shifted,
            input_stride: 2 * hidden,
            cin: dim,
            cout: stride,
            rows,
            weight_idx: block.qkv_w,
            bias_idx: block.qkv_b,
            fp32_output: true,
        })?;

        let parts = chunks(self.arch, self.padded);
        let slices = (dim + 63) / 64;
        let (ks, vs, mat, final_sums) = if parts == 1 {
            (self.key_sum, self.value_sum, self.matrix, 1i32)
        } else {
            (self.key_part, self.value_part, self.matrix_part, 0i32)
        };
        self.push(
            "attention_prepare",
            [parts as u32, n as u32, slices as u32],
            THREADS as u32,
            vec![
                self.qkv.into(),
                ks.into(),
                vs.into(),
                mat.into(),
                keys.into(),
                dim.into(),
                t.into(),
                self.arch.eps.into(),
                final_sums.into(),
            ],
        )?;
        if parts > 1 {
            self.push(
                "attention_reduce",
                [n as u32, 1, 1],
                THREADS as u32,
                vec![
                    self.key_sum.into(),
                    self.value_sum.into(),
                    self.matrix.into(),
                    self.key_part.into(),
                    self.value_part.into(),
                    self.matrix_part.into(),
                    keys.into(),
                    dim.into(),
                    parts.into(),
                    self.arch.eps.into(),
                ],
            )?;
        }
        let gate_total = rows * (hidden / 8);
        self.elementwise(
            "attention_gate",
            gate_total,
            vec![
                self.gated.into(),
                expanded.into(),
                self.qkv.into(),
                self.key_sum.into(),
                self.value_sum.into(),
                self.matrix.into(),
                keys.into(),
                dim.into(),
                t.into(),
            ],
        )?;
        self.proj(Projection {
            out: expanded,
            input: self.gated,
            input_stride: hidden,
            cin: hidden,
            cout: dim,
            rows,
            weight_idx: block.fc2_w,
            bias_idx: block.fc2_b,
            fp32_output: false,
        })?;
        let null: *mut c_void = ptr::null_mut();
        let (out_norm, scale, offset) = match next {
            Some((scale, offset)) => (self.norm, Some(scale), Some(offset)),
            None => (null, None, None),
        };
        self.pixel_norm(PixelNorm {
            name: "pixel_norm_2",
            out_x: self.latent_x,
            out_norm,
            a: expanded,
            b: null,
            vec: null,
            scale,
            offset,
            channels: dim,
            pixels: t,
            width: 1,
        })
    }

    fn first_norm(level: &Level) -> Option<(usize, usize)> {
        level.blocks.first().map(|m| (m.norm_scale, m.norm_offset))
    }

    fn forward(&mut self) -> Result<()> {
        let n = self.padded.n;
        let height = self.padded.h;
        let width = self.padded.w;
        let h0 = self.request.h;
        let w0 = self.request.w;
        let base = self.arch.base;
        let null: *mut c_void = ptr::null_mut();
        let level0 = Self::first_norm(&self.network.encoder[0]);
        let input_name = if self.fp16 {
            "input_conv_f16"
        } else {
            "input_conv_f32"
        };
        let in_w = self.param(self.network.in_w)?;
        let in_b = self.param(self.network.in_b)?;
        let (l0s, l0o) = match level0 {
            Some((scale, offset)) => (self.param(scale)?, self.param(offset)?),
            None => (null, null),
        };
        let inv_sqrt = (1.0f64 / (base as f64).sqrt()) as f32;
        self.elementwise(
            input_name,
            n * height * width,
            vec![
                self.skips[0].into(),
                if level0.is_some() {
                    self.norm.into()
                } else {
                    null.into()
                },
                self.input_rgb.into(),
                in_w.into(),
                in_b.into(),
                l0s.into(),
                l0o.into(),
                base.into(),
                h0.into(),
                w0.into(),
                height.into(),
                width.into(),
                inv_sqrt.into(),
            ],
        )?;

        let levels = self.arch.levels;
        for level in 0..levels {
            let item = self.network.encoder[level].clone();
            let h = height >> level;
            let w = width >> level;
            self.run_blocks(
                &item.blocks,
                self.skips[level],
                self.projected[level],
                h,
                w,
                None,
            )?;
            self.conv3(
                self.downsampled[level],
                self.skips[level],
                h,
                w,
                item.dim,
                item.dim / 2,
                item.scale_w,
            )?;
            let deepest = level + 1 == levels;
            let next = if deepest {
                Some((self.network.latent[0].scale, self.network.latent[0].offset))
            } else {
                Self::first_norm(&self.network.encoder[level + 1])
            };
            let out_x = if deepest {
                self.latent_x
            } else {
                self.skips[level + 1]
            };
            let (out_norm, scale, offset) = match next {
                Some((scale, offset)) => (self.norm, Some(scale), Some(offset)),
                None => (null, None, None),
            };
            self.pixel_norm(PixelNorm {
                name: "pixel_norm_1",
                out_x,
                out_norm,
                a: self.downsampled[level],
                b: null,
                vec: null,
                scale,
                offset,
                channels: 2 * item.dim,
                pixels: (h / 2) * (w / 2),
                width: w / 2,
            })?;
        }

        let latents = self.network.latent.clone();
        let num_latent = latents.len();
        for i in 0..num_latent {
            let next = if i + 1 < num_latent {
                Some((latents[i + 1].scale, latents[i + 1].offset))
            } else {
                None
            };
            self.latent(latents[i], next)?;
        }

        let low_h = height >> levels;
        let low_w = width >> levels;
        for i in 0..levels {
            let level = levels - 1 - i;
            let item = self.network.decoder[i].clone();
            let half = item.dim;
            let dim = 2 * half;
            let h = low_h << i;
            let w = low_w << i;
            let source = if i > 0 {
                self.skips[level + 1]
            } else {
                self.latent_x
            };
            let skip = self.skips[level];
            let up = self.upsampled[level];
            let concat = self.projected[level];
            self.conv3(up, source, h, w, dim, 2 * dim, item.scale_w)?;
            let pixels = 4 * h * w;
            self.elementwise(
                "shuffle_concat",
                n * pixels * (dim / 8),
                vec![
                    concat.into(),
                    up.into(),
                    skip.into(),
                    half.into(),
                    (2 * h).into(),
                    (2 * w).into(),
                ],
            )?;
            self.proj(Projection {
                out: skip,
                input: concat,
                input_stride: dim,
                cin: dim,
                cout: half,
                rows: n * pixels,
                weight_idx: item.shor_w,
                bias_idx: item.shor_b,
                fp32_output: false,
            })?;
            if let Some((scale, offset)) = Self::first_norm(&item) {
                self.pixel_norm(PixelNorm {
                    name: "pixel_norm_0",
                    out_x: null,
                    out_norm: self.norm,
                    a: skip,
                    b: null,
                    vec: null,
                    scale: Some(scale),
                    offset: Some(offset),
                    channels: half,
                    pixels,
                    width: 2 * w,
                })?;
            }
            self.run_blocks(&item.blocks, skip, concat, 2 * h, 2 * w, None)?;
        }

        let out_name = if self.fp16 {
            "output_conv_f16"
        } else {
            "output_conv_f32"
        };
        let out_w = self.param(self.network.out_w)?;
        let out_b = self.param(self.network.out_b)?;
        self.elementwise(
            out_name,
            n * h0 * w0,
            vec![
                self.output_rgb.into(),
                self.skips[0].into(),
                out_w.into(),
                out_b.into(),
                self.input_rgb.into(),
                base.into(),
                h0.into(),
                w0.into(),
                height.into(),
                width.into(),
            ],
        )
    }
}

struct Fp32Forward<'a, 'm> {
    list: Launches<'m>,
    arch: Architecture,
    network: &'a Network,
    offsets32: &'a [u64],
    weights32: *mut c_void,
    padded: GaterShape,
    request: GaterShape,
    norm: *mut c_void,
    gated: *mut c_void,
    skips: [*mut c_void; MAX_LEVELS],
    projected: [*mut c_void; MAX_LEVELS + 1],
    downsampled: [*mut c_void; MAX_LEVELS],
    upsampled: [*mut c_void; MAX_LEVELS],
    latent_x: *mut c_void,
    qkv: *mut c_void,
    key_sum: *mut c_void,
    value_sum: *mut c_void,
    matrix: *mut c_void,
    key_part: *mut c_void,
    value_part: *mut c_void,
    matrix_part: *mut c_void,
    local_part: *mut c_void,
    multiplier: *mut c_void,
    input_rgb: *mut c_void,
    output_rgb: *mut c_void,
}

impl<'a, 'm> Fp32Forward<'a, 'm> {
    fn param(&self, index: usize) -> Result<*mut c_void> {
        let off = self
            .offsets32
            .get(index)
            .copied()
            .filter(|&value| value != MISSING)
            .ok_or_else(|| {
                InferError::InvalidArgument("GateRV2 parameter has no FP32 copy".into())
            })?;
        Ok(self.weights32.wrapping_byte_add(off as usize))
    }

    fn push(&mut self, name: &str, grid: [u32; 3], threads: u32, args: Vec<Arg>) -> Result<()> {
        self.list.push(name, grid, threads, args)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_f32(
        &mut self,
        out: *mut c_void,
        out_stride: i32,
        input: *mut c_void,
        in_stride: i32,
        in_offset: i32,
        weight_idx: usize,
        bias_idx: usize,
        rows: i32,
        cin: i32,
        cout: i32,
        accumulate: bool,
    ) -> Result<()> {
        let weight = self.param(weight_idx)?;
        let bias = self.param(bias_idx)?;
        let grid = [
            ((rows as usize).div_ceil(64)).max(1) as u32,
            ((cout as usize).div_ceil(32)).max(1) as u32,
            1,
        ];
        self.push(
            "pgrt_f32_gemm",
            grid,
            256,
            vec![
                out.into(),
                input.into(),
                weight.into(),
                bias.into(),
                rows.into(),
                in_stride.into(),
                cin.into(),
                cout.into(),
                out_stride.into(),
                in_offset.into(),
                0i32.into(),
                i32::from(accumulate).into(),
                0i32.into(),
            ],
        )
    }

    fn conv3_f32(
        &mut self,
        out: *mut c_void,
        input: *mut c_void,
        h: i32,
        w: i32,
        cin: i32,
        cout: i32,
        weight_idx: usize,
    ) -> Result<()> {
        let weight = self.param(weight_idx)?;
        let batch = self.padded.n;
        let sites = batch as usize * h as usize * w as usize;
        let grid = [
            sites.div_ceil(64).max(1) as u32,
            (cout as usize).div_ceil(32).max(1) as u32,
            1,
        ];
        let null: *mut c_void = ptr::null_mut();
        self.push(
            "pgrt_f32_conv_nhwc",
            grid,
            256,
            vec![
                out.into(),
                input.into(),
                weight.into(),
                null.into(),
                batch.into(),
                h.into(),
                w.into(),
                cin.into(),
                cout.into(),
                3i32.into(),
                3i32.into(),
                1i32.into(),
                cin.into(),
                0i32.into(),
                cout.into(),
                0i32.into(),
                0i32.into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pixel_norm(
        &mut self,
        mode: i32,
        out_x: *mut c_void,
        out_norm: *mut c_void,
        a: *mut c_void,
        b: *mut c_void,
        vec: *mut c_void,
        scale: Option<usize>,
        offset: Option<usize>,
        channels: i32,
        pixels: i32,
        width: i32,
    ) -> Result<()> {
        if channels <= 0 || channels % 8 != 0 {
            return Err(InferError::InvalidArgument(format!(
                "GateRV2 cannot normalize {channels} channels"
            )));
        }
        let vectors = channels / 8;
        let mut lanes = 1i32;
        while vectors > 4 * lanes {
            lanes *= 2;
        }
        if vectors % lanes != 0 || lanes > 32 {
            return Err(InferError::InvalidArgument(format!(
                "GateRV2 cannot normalize {channels} channels"
            )));
        }
        let null: *mut c_void = ptr::null_mut();
        let (scale_ptr, offset_ptr) = if out_norm.is_null() {
            (null, null)
        } else {
            let scale = scale.ok_or_else(|| {
                InferError::InvalidArgument("GateRV2 missing norm scale parameter".into())
            })?;
            let offset = offset.ok_or_else(|| {
                InferError::InvalidArgument("GateRV2 missing norm offset parameter".into())
            })?;
            (self.param(scale)?, self.param(offset)?)
        };
        let total = self.padded.n * pixels;
        let grid = [
            ((total as usize) * (lanes as usize))
                .div_ceil(THREADS)
                .max(1) as u32,
            1,
            1,
        ];
        let inverse_root = (1.0f64 / (channels as f64).sqrt()) as f32;
        self.push(
            "gaterv2_f32_pixel_norm",
            grid,
            THREADS as u32,
            vec![
                out_x.into(),
                out_norm.into(),
                a.into(),
                b.into(),
                vec.into(),
                scale_ptr.into(),
                offset_ptr.into(),
                channels.into(),
                lanes.into(),
                pixels.into(),
                width.into(),
                inverse_root.into(),
                total.into(),
                mode.into(),
            ],
        )
    }

    fn meta(
        &mut self,
        m: Meta,
        x: *mut c_void,
        expanded: *mut c_void,
        h: i32,
        w: i32,
        next: Option<(usize, usize)>,
    ) -> Result<()> {
        let n = self.padded.n;
        let pixels = h * w;
        let rows = n * pixels;
        let dim = m.dim;
        let hidden = 3 * dim / 2;
        let null: *mut c_void = ptr::null_mut();

        self.gemm_f32(
            expanded,
            2 * dim,
            self.norm,
            dim,
            0,
            m.expand_w,
            m.expand_b,
            rows,
            dim,
            2 * dim,
            false,
        )?;
        let grid = gate_grid(dim, h, w, n);
        let tiles = (grid.0 as i32)
            .checked_mul(grid.1 as i32)
            .ok_or_else(|| InferError::InvalidArgument("GateRV2 gate tile overflow".into()))?;
        let local_w = self.param(m.local_w)?;
        let local_b = self.param(m.local_b)?;
        self.push(
            "gaterv2_f32_local_gate",
            [grid.0, grid.1, grid.2],
            THREADS as u32,
            vec![
                self.gated.into(),
                self.local_part.into(),
                expanded.into(),
                local_w.into(),
                local_b.into(),
                dim.into(),
                h.into(),
                w.into(),
            ],
        )?;
        let sca_w = self.param(m.sca_w)?;
        let sca_b = self.param(m.sca_b)?;
        let gamma0 = self.param(m.gamma0)?;
        self.push(
            "pool_project",
            [n as u32, ((dim + 7) / 8) as u32, 1],
            THREADS as u32,
            vec![
                self.multiplier.into(),
                self.local_part.into(),
                sca_w.into(),
                sca_b.into(),
                gamma0.into(),
                dim.into(),
                tiles.into(),
                pixels.into(),
            ],
        )?;
        self.pixel_norm(
            3,
            x,
            self.norm,
            self.gated,
            x,
            self.multiplier,
            Some(m.glob_scale),
            Some(m.glob_offset),
            dim,
            pixels,
            w,
        )?;
        self.gemm_f32(
            expanded,
            2 * hidden,
            self.norm,
            dim,
            0,
            m.fc1_w,
            m.fc1_b,
            rows,
            dim,
            2 * hidden,
            false,
        )?;
        let sq_w = self.param(m.square_w)?;
        let sq_b = self.param(m.square_b)?;
        let rw_w = self.param(m.row_w)?;
        let rw_b = self.param(m.row_b)?;
        let cl_w = self.param(m.column_w)?;
        let cl_b = self.param(m.column_b)?;
        let vectors = hidden / 8;
        let gate_total = rows * vectors;
        self.push(
            "gaterv2_f32_inception_gate",
            [
                ((gate_total as usize).div_ceil(THREADS)).max(1) as u32,
                1,
                1,
            ],
            THREADS as u32,
            vec![
                self.gated.into(),
                expanded.into(),
                sq_w.into(),
                sq_b.into(),
                rw_w.into(),
                rw_b.into(),
                cl_w.into(),
                cl_b.into(),
                dim.into(),
                h.into(),
                w.into(),
                gate_total.into(),
            ],
        )?;
        self.gemm_f32(
            expanded, dim, self.gated, hidden, 0, m.fc2_w, m.fc2_b, rows, hidden, dim, false,
        )?;
        let gamma1 = self.param(m.gamma1)?;
        let (out_norm, scale, offset) = match next {
            Some((scale, offset)) => (self.norm, Some(scale), Some(offset)),
            None => (null, None, None),
        };
        self.pixel_norm(
            2, x, out_norm, expanded, x, gamma1, scale, offset, dim, pixels, w,
        )
    }

    fn run_blocks(
        &mut self,
        blocks: &[Meta],
        x: *mut c_void,
        expanded: *mut c_void,
        h: i32,
        w: i32,
        after: Option<(usize, usize)>,
    ) -> Result<()> {
        for i in 0..blocks.len() {
            let next = if i + 1 < blocks.len() {
                Some((blocks[i + 1].norm_scale, blocks[i + 1].norm_offset))
            } else {
                after
            };
            self.meta(blocks[i], x, expanded, h, w, next)?;
        }
        Ok(())
    }

    fn latent(&mut self, block: Latent, next: Option<(usize, usize)>) -> Result<()> {
        let expanded = self.projected[self.arch.levels];
        let n = self.padded.n;
        let dim = self.arch.latent_dim();
        let keys = self.arch.keys();
        let t = tokens(self.arch, self.padded);
        let rows = n * t;
        let hidden = 3 * dim / 2;
        let stride = 2 * keys + dim;
        let null: *mut c_void = ptr::null_mut();

        self.gemm_f32(
            expanded,
            2 * hidden,
            self.norm,
            dim,
            0,
            block.fc1_w,
            block.fc1_b,
            rows,
            dim,
            2 * hidden,
            false,
        )?;
        self.gemm_f32(
            self.qkv,
            stride,
            expanded,
            2 * hidden,
            2 * hidden - dim,
            block.qkv_w,
            block.qkv_b,
            rows,
            dim,
            stride,
            false,
        )?;
        let parts = chunks(self.arch, self.padded);
        let slices = (dim + 63) / 64;
        let (ks, vs, mat, final_sums) = if parts == 1 {
            (self.key_sum, self.value_sum, self.matrix, 1i32)
        } else {
            (self.key_part, self.value_part, self.matrix_part, 0i32)
        };
        self.push(
            "attention_prepare",
            [parts as u32, n as u32, slices as u32],
            THREADS as u32,
            vec![
                self.qkv.into(),
                ks.into(),
                vs.into(),
                mat.into(),
                keys.into(),
                dim.into(),
                t.into(),
                self.arch.eps.into(),
                final_sums.into(),
            ],
        )?;
        if parts > 1 {
            self.push(
                "attention_reduce",
                [n as u32, 1, 1],
                THREADS as u32,
                vec![
                    self.key_sum.into(),
                    self.value_sum.into(),
                    self.matrix.into(),
                    self.key_part.into(),
                    self.value_part.into(),
                    self.matrix_part.into(),
                    keys.into(),
                    dim.into(),
                    parts.into(),
                    self.arch.eps.into(),
                ],
            )?;
        }
        let vectors = hidden / 8;
        let gate_total = rows * vectors;
        self.push(
            "gaterv2_f32_attention_gate",
            [
                ((gate_total as usize).div_ceil(THREADS)).max(1) as u32,
                1,
                1,
            ],
            THREADS as u32,
            vec![
                self.gated.into(),
                expanded.into(),
                self.qkv.into(),
                self.key_sum.into(),
                self.value_sum.into(),
                self.matrix.into(),
                keys.into(),
                dim.into(),
                t.into(),
                gate_total.into(),
            ],
        )?;
        self.gemm_f32(
            expanded,
            dim,
            self.gated,
            hidden,
            0,
            block.fc2_w,
            block.fc2_b,
            rows,
            hidden,
            dim,
            false,
        )?;
        let (out_norm, scale, offset) = match next {
            Some((scale, offset)) => (self.norm, Some(scale), Some(offset)),
            None => (null, None, None),
        };
        self.pixel_norm(
            2,
            self.latent_x,
            out_norm,
            expanded,
            null,
            null,
            scale,
            offset,
            dim,
            t,
            1,
        )
    }

    fn first_norm(level: &Level) -> Option<(usize, usize)> {
        level.blocks.first().map(|m| (m.norm_scale, m.norm_offset))
    }

    fn forward(&mut self) -> Result<()> {
        let n = self.padded.n;
        let height = self.padded.h;
        let width = self.padded.w;
        let h0 = self.request.h;
        let w0 = self.request.w;
        let base = self.arch.base;
        let null: *mut c_void = ptr::null_mut();
        let level0 = Self::first_norm(&self.network.encoder[0]);
        let in_w = self.param(self.network.in_w)?;
        let in_b = self.param(self.network.in_b)?;
        let (l0s, l0o) = match level0 {
            Some((scale, offset)) => (self.param(scale)?, self.param(offset)?),
            None => (null, null),
        };
        let inv_sqrt = (1.0f64 / (base as f64).sqrt()) as f32;
        let input_total = n * height * width;
        self.push(
            "gaterv2_f32_input_conv",
            [
                ((input_total as usize).div_ceil(THREADS)).max(1) as u32,
                1,
                1,
            ],
            THREADS as u32,
            vec![
                self.skips[0].into(),
                if level0.is_some() {
                    self.norm.into()
                } else {
                    null.into()
                },
                self.input_rgb.into(),
                in_w.into(),
                in_b.into(),
                l0s.into(),
                l0o.into(),
                base.into(),
                h0.into(),
                w0.into(),
                height.into(),
                width.into(),
                inv_sqrt.into(),
                input_total.into(),
            ],
        )?;

        let levels = self.arch.levels;
        for level in 0..levels {
            let item = self.network.encoder[level].clone();
            let h = height >> level;
            let w = width >> level;
            self.run_blocks(
                &item.blocks,
                self.skips[level],
                self.projected[level],
                h,
                w,
                None,
            )?;
            self.conv3_f32(
                self.downsampled[level],
                self.skips[level],
                h,
                w,
                item.dim,
                item.dim / 2,
                item.scale_w,
            )?;
            let deepest = level + 1 == levels;
            let next = if deepest {
                Some((self.network.latent[0].scale, self.network.latent[0].offset))
            } else {
                Self::first_norm(&self.network.encoder[level + 1])
            };
            let out_x = if deepest {
                self.latent_x
            } else {
                self.skips[level + 1]
            };
            let (out_norm, scale, offset) = match next {
                Some((scale, offset)) => (self.norm, Some(scale), Some(offset)),
                None => (null, None, None),
            };
            self.pixel_norm(
                1,
                out_x,
                out_norm,
                self.downsampled[level],
                null,
                null,
                scale,
                offset,
                2 * item.dim,
                (h / 2) * (w / 2),
                w / 2,
            )?;
        }

        let latents = self.network.latent.clone();
        let num_latent = latents.len();
        for i in 0..num_latent {
            let next = if i + 1 < num_latent {
                Some((latents[i + 1].scale, latents[i + 1].offset))
            } else {
                None
            };
            self.latent(latents[i], next)?;
        }

        let low_h = height >> levels;
        let low_w = width >> levels;
        for i in 0..levels {
            let level = levels - 1 - i;
            let item = self.network.decoder[i].clone();
            let half = item.dim;
            let dim = 2 * half;
            let h = low_h << i;
            let w = low_w << i;
            let source = if i > 0 {
                self.skips[level + 1]
            } else {
                self.latent_x
            };
            let skip = self.skips[level];
            let up = self.upsampled[level];
            let concat = self.projected[level];
            self.conv3_f32(up, source, h, w, dim, 2 * dim, item.scale_w)?;
            let pixels = 4 * h * w;
            let total = n * pixels * (dim / 8);
            self.push(
                "gaterv2_f32_shuffle_concat",
                [((total as usize).div_ceil(THREADS)).max(1) as u32, 1, 1],
                THREADS as u32,
                vec![
                    concat.into(),
                    up.into(),
                    skip.into(),
                    half.into(),
                    (2 * h).into(),
                    (2 * w).into(),
                    total.into(),
                ],
            )?;
            self.gemm_f32(
                skip,
                half,
                concat,
                dim,
                0,
                item.shor_w,
                item.shor_b,
                n * pixels,
                dim,
                half,
                false,
            )?;
            if let Some((scale, offset)) = Self::first_norm(&item) {
                self.pixel_norm(
                    0,
                    null,
                    self.norm,
                    skip,
                    null,
                    null,
                    Some(scale),
                    Some(offset),
                    half,
                    pixels,
                    2 * w,
                )?;
            }
            self.run_blocks(&item.blocks, skip, concat, 2 * h, 2 * w, None)?;
        }

        let out_w = self.param(self.network.out_w)?;
        let out_b = self.param(self.network.out_b)?;
        let output_total = n * h0 * w0;
        self.push(
            "gaterv2_f32_output_conv",
            [
                ((output_total as usize).div_ceil(THREADS)).max(1) as u32,
                1,
                1,
            ],
            THREADS as u32,
            vec![
                self.output_rgb.into(),
                self.skips[0].into(),
                out_w.into(),
                out_b.into(),
                self.input_rgb.into(),
                base.into(),
                h0.into(),
                w0.into(),
                height.into(),
                width.into(),
                output_total.into(),
            ],
        )
    }
}

struct HipPlan {
    graph: GraphExec,
    input: DeviceBuffer,
    output: DeviceBuffer,
    host_input: PinnedBuffer,
    host_output: PinnedBuffer,
    device: Device,
}

impl HipPlan {
    fn input_ptr(&self) -> *mut c_void {
        self.input.as_ptr()
    }

    fn output_ptr(&self) -> *mut c_void {
        self.output.as_ptr()
    }

    unsafe fn enqueue(&mut self, stream: &Stream) -> pemulih_gambar_hip::Result<()> {
        // SAFETY: The caller guarantees the captured allocations stay live.
        unsafe { self.graph.launch(stream) }
    }

    fn capture(session: &mut Gaterv2HipSession, requested: GaterShape) -> Result<Self> {
        let device = session.device;
        let fp16 = session.fp16;
        let raw_bytes = io_bytes_for(requested, fp16) as usize;
        let input = DeviceBuffer::new(device, raw_bytes).map_err(hip_error)?;
        let output = DeviceBuffer::new(device, raw_bytes).map_err(hip_error)?;
        let host_input = PinnedBuffer::new(device, raw_bytes).map_err(hip_error)?;
        let host_output = PinnedBuffer::new(device, raw_bytes).map_err(hip_error)?;
        let arch = session.arch;
        let padded = padded_shape(arch, requested);
        let layout = layout_for(arch, padded, session.fp32)?;
        let arena = session.arena.as_ref().expect("prepared GateRV2 HIP arena");
        let local_part = session
            .local_part
            .as_ref()
            .expect("prepared GateRV2 HIP local part")
            .as_ptr();
        let multiplier = session
            .multiplier
            .as_ref()
            .expect("prepared GateRV2 HIP multiplier")
            .as_ptr();

        let mut skips = [ptr::null_mut(); MAX_LEVELS];
        for (level, slot) in skips.iter_mut().enumerate().take(arch.levels) {
            *slot = arena.at(layout.skips[level]);
        }
        let mut projected = [ptr::null_mut(); MAX_LEVELS + 1];
        for (level, slot) in projected.iter_mut().enumerate().take(arch.levels + 1) {
            *slot = arena.at(layout.projected[level]);
        }
        let mut downsampled = [ptr::null_mut(); MAX_LEVELS];
        let mut upsampled = [ptr::null_mut(); MAX_LEVELS];
        for level in 0..arch.levels {
            downsampled[level] = arena.at(layout.downsampled[level]);
            upsampled[level] = arena.at(layout.upsampled[level]);
        }
        let null: *mut c_void = ptr::null_mut();
        let network = session.network.clone();
        let offsets32 = session.offsets32.clone();
        let offsets16 = session.offsets16.clone();
        let weights32 = session.weights32.as_ptr();
        let weights16 = session.weights16.as_ptr();
        let graph = if session.fp32 {
            let mut fwd = Fp32Forward {
                list: Launches::new(&session.module),
                arch,
                network: &network,
                offsets32: &offsets32,
                weights32,
                padded,
                request: requested,
                norm: arena.at(layout.norm),
                gated: arena.at(layout.gated),
                skips,
                projected,
                downsampled,
                upsampled,
                latent_x: arena.at(layout.latent_x),
                qkv: arena.at(layout.qkv),
                key_sum: arena.at(layout.key_sum),
                value_sum: arena.at(layout.value_sum),
                matrix: arena.at(layout.matrix),
                key_part: if chunks(arch, padded) > 1 {
                    arena.at(layout.key_part)
                } else {
                    null
                },
                value_part: if chunks(arch, padded) > 1 {
                    arena.at(layout.value_part)
                } else {
                    null
                },
                matrix_part: if chunks(arch, padded) > 1 {
                    arena.at(layout.matrix_part)
                } else {
                    null
                },
                local_part,
                multiplier,
                input_rgb: input.as_ptr(),
                output_rgb: output.as_ptr(),
            };
            fwd.forward()?;
            session
                .stream
                .capture(|stream| fwd.list.enqueue(stream))
                .map_err(hip_error)?
        } else {
            let mut fwd = Forward {
                list: Launches::new(&session.module),
                arch,
                network: &network,
                offsets32: &offsets32,
                offsets16: &offsets16,
                weights32,
                weights16,
                no_matmul: session.module.no_matmul(),
                fp16,
                padded,
                request: requested,
                norm: arena.at(layout.norm),
                gated: arena.at(layout.gated),
                skips,
                projected,
                downsampled,
                upsampled,
                latent_x: arena.at(layout.latent_x),
                qkv: arena.at(layout.qkv),
                key_sum: arena.at(layout.key_sum),
                value_sum: arena.at(layout.value_sum),
                matrix: arena.at(layout.matrix),
                key_part: if chunks(arch, padded) > 1 {
                    arena.at(layout.key_part)
                } else {
                    null
                },
                value_part: if chunks(arch, padded) > 1 {
                    arena.at(layout.value_part)
                } else {
                    null
                },
                matrix_part: if chunks(arch, padded) > 1 {
                    arena.at(layout.matrix_part)
                } else {
                    null
                },
                local_part,
                multiplier,
                input_rgb: input.as_ptr(),
                output_rgb: output.as_ptr(),
            };
            fwd.forward()?;
            session
                .stream
                .capture(|stream| fwd.list.enqueue(stream))
                .map_err(hip_error)?
        };
        Ok(Self {
            graph,
            input,
            output,
            host_input,
            host_output,
            device,
        })
    }

    fn run(&mut self, stream: &Stream, input: &[u8], output: &mut [u8]) -> Result<()> {
        self.device.select().map_err(hip_error)?;
        // SAFETY: The graph and copies are on one stream. The caller drained the
        // stream, and the buffers and module outlive the submitted work.
        unsafe {
            self.host_input.write(input);
            let status = stream
                .upload(&mut self.input, &self.host_input)
                .and_then(|()| self.graph.launch(stream))
                .and_then(|()| stream.download(&mut self.host_output, &self.output));
            let synchronized = stream.synchronize();
            status.map_err(hip_error)?;
            synchronized.map_err(hip_error)?;
            self.host_output.read(output);
        }
        Ok(())
    }
}

struct Gaterv2HipSession {
    // Graphs retain the arena, leaf buffers, weights, and module addresses,
    // so the plans must be released before any of them.
    plans: VecDeque<(Shape, GaterShape, HipPlan, [u64; 4])>,
    arena: Option<DeviceBuffer>,
    local_part: Option<DeviceBuffer>,
    multiplier: Option<DeviceBuffer>,
    page_memory: PageMemory,
    stream: Stream,
    weights32: DeviceBuffer,
    weights16: DeviceBuffer,
    offsets32: Vec<u64>,
    offsets16: Vec<u64>,
    weight32_bytes: usize,
    weight16_bytes: usize,
    module: Module,
    device: Device,
    arch: Architecture,
    network: Network,
    fp16: bool,
    fp32: bool,
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    if !matches!(
        options.precision,
        Precision::Fp16 | Precision::Mixed | Precision::Fp32
    ) {
        return Err(InferError::InvalidArgument(
            "Unsupported GateRV2 session precision".into(),
        ));
    }
    if package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported GateRV2 model payload version".into(),
        ));
    }
    if let Some(name) = options.kernel_options.keys().next() {
        return Err(InferError::InvalidArgument(format!(
            "Invalid GateRV2 kernel option: {name}"
        )));
    }
    let arch = parse_architecture(package.section(1))?;
    let network = Network::build(arch);
    let package_offsets = super::parameter_offsets(package, &network)?;
    let data = package.section(3);
    let fp32 = options.precision == Precision::Fp32;
    let packed = pack_weights(&network, &package_offsets, data, fp32)?;
    let device = Device::open(options.device_id).map_err(hip_error)?;
    let module = Module::gaterv2(device).map_err(hip_error)?;
    let mut weights32 =
        DeviceBuffer::new(device, packed.bytes32.len().max(256)).map_err(hip_error)?;
    weights32.upload(&packed.bytes32).map_err(hip_error)?;
    let mut weights16 =
        DeviceBuffer::new(device, packed.bytes16.len().max(256)).map_err(hip_error)?;
    weights16.upload(&packed.bytes16).map_err(hip_error)?;
    let stream = Stream::new(device).map_err(hip_error)?;
    Ok(Box::new(Gaterv2HipSession {
        plans: VecDeque::new(),
        arena: None,
        local_part: None,
        multiplier: None,
        page_memory: PageMemory::default(),
        stream,
        weights32,
        weights16,
        offsets32: packed.offsets32,
        offsets16: packed.offsets16,
        weight32_bytes: packed.bytes32.len(),
        weight16_bytes: packed.bytes16.len(),
        module,
        device,
        arch,
        network,
        fp16: options.precision == Precision::Fp16,
        fp32,
    }))
}

impl Gaterv2HipSession {
    fn prepare(&mut self, shape: Shape) -> Result<GaterShape> {
        let requested = checked_shape(self.arch, shape)?;
        if let Some(index) = self.plans.iter().position(|entry| entry.0 == shape) {
            let entry = self.plans.remove(index).expect("cached plan index");
            self.plans.push_front(entry);
            return Ok(requested);
        }
        let padded = padded_shape(self.arch, requested);
        total_elements(self.arch, padded)?;
        let layout = layout_for(self.arch, padded, self.fp32)?;
        let arena_bytes = layout.arena_bytes.max(256);
        let local_bytes = layout.local_part_bytes.max(256);
        let multiplier_bytes = layout.multiplier_bytes.max(256);
        self.stream.synchronize().map_err(hip_error)?;
        let recreate = self
            .arena
            .as_ref()
            .is_none_or(|buf| buf.capacity() < arena_bytes)
            || self
                .local_part
                .as_ref()
                .is_none_or(|buf| buf.capacity() < local_bytes)
            || self
                .multiplier
                .as_ref()
                .is_none_or(|buf| buf.capacity() < multiplier_bytes);
        if recreate {
            self.plans.clear();
            if self
                .arena
                .as_ref()
                .is_none_or(|buf| buf.capacity() < arena_bytes)
            {
                self.arena = None;
                self.arena = Some(DeviceBuffer::new(self.device, arena_bytes).map_err(hip_error)?);
            }
            if self
                .local_part
                .as_ref()
                .is_none_or(|buf| buf.capacity() < local_bytes)
            {
                self.local_part = None;
                self.local_part =
                    Some(DeviceBuffer::new(self.device, local_bytes).map_err(hip_error)?);
            }
            if self
                .multiplier
                .as_ref()
                .is_none_or(|buf| buf.capacity() < multiplier_bytes)
            {
                self.multiplier = None;
                self.multiplier =
                    Some(DeviceBuffer::new(self.device, multiplier_bytes).map_err(hip_error)?);
            }
        }
        if self.plans.len() == 2 {
            self.plans.pop_back();
        }
        let plan = HipPlan::capture(self, requested)?;
        let io = io_bytes_for(requested, self.fp16) * 2;
        let activation = layout.arena_bytes + layout.local_part_bytes + layout.multiplier_bytes;
        let buffers = [
            (self.weight32_bytes + self.weight16_bytes) as u64,
            activation as u64,
            0,
            io,
        ];
        self.plans.push_front((shape, requested, plan, buffers));
        Ok(requested)
    }
}

impl Drop for Gaterv2HipSession {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

impl HipTilerSession for Gaterv2HipSession {
    fn page_device(&self) -> Device {
        self.device
    }

    fn page_stream(&self) -> &Stream {
        &self.stream
    }

    fn page_prepared(&self, shape: Shape) -> bool {
        self.plans.iter().any(|entry| entry.0 == shape)
    }

    fn page_prepare(&mut self, shape: Shape) -> Result<()> {
        self.prepare(shape).map(|_| ())
    }

    fn page_sync(&mut self) -> Result<()> {
        self.stream.synchronize().map_err(hip_error)
    }

    fn page_model_ptrs(&mut self) -> (*mut c_void, *mut c_void) {
        let plan = &mut self.plans.front_mut().expect("prepared GateRV2 HIP plan").2;
        (plan.input_ptr(), plan.output_ptr())
    }

    fn page_enqueue(&mut self) -> Result<()> {
        let stream = &self.stream;
        let plan = &mut self.plans.front_mut().expect("prepared GateRV2 HIP plan").2;
        // SAFETY: The plan and its captured allocations remain live on the stream.
        unsafe { plan.enqueue(stream) }.map_err(hip_error)
    }

    fn page_launch(
        &self,
        name: &std::ffi::CStr,
        grid: [u32; 3],
        args: &mut [*mut c_void],
    ) -> Result<()> {
        let kernel = self.module.kernel(name).map_err(hip_error)?;
        // SAFETY: Tiling dispatches match the shared kernel signatures.
        unsafe { self.stream.launch(kernel, grid, [256, 1, 1], args) }.map_err(hip_error)
    }

    fn take_page_arena(&mut self, bytes: usize) -> Result<DeviceBuffer> {
        if let Some(arena) = self.page_memory.arena.take()
            && arena.capacity() >= bytes
        {
            return Ok(arena);
        }
        DeviceBuffer::new(self.device, bytes).map_err(hip_error)
    }

    fn take_page_host(&mut self, bytes: usize) -> Result<PinnedBuffer> {
        if let Some(host) = self.page_memory.host.take()
            && host.capacity() >= bytes
        {
            return Ok(host);
        }
        PinnedBuffer::new(self.device, bytes).map_err(hip_error)
    }

    fn restore_page_memory(&mut self, memory: PageMemory) {
        self.page_memory = memory;
    }
}

impl KernelSession for Gaterv2HipSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "gaterv2",
            scale: 1,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: self.arch.alignment,
            minimum: self.arch.alignment / 2 + 1,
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

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        let concrete = checked_shape(self.arch, shape)?;
        let padded = padded_shape(self.arch, concrete);
        total_elements(self.arch, padded)?;
        let mut io = self.tensors();
        io.input.shape = shape;
        io.output.shape = shape;
        let bytes = io_bytes_for(concrete, self.fp16);
        io.input.bytes = bytes;
        io.output.bytes = bytes;
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let concrete = checked_shape(self.arch, shape)?;
        let padded = padded_shape(self.arch, concrete);
        total_elements(self.arch, padded)?;
        let layout = layout_for(self.arch, padded, self.fp32)?;
        let (free, total) = self.device.memory().map_err(hip_error)?;
        let io = if self.plans.front().is_some_and(|entry| entry.0 == shape) {
            io_bytes_for(concrete, self.fp16) * 2
        } else {
            0
        };
        Ok(MemoryInfo {
            buffer_bytes: [
                (self.weight32_bytes + self.weight16_bytes) as u64,
                (layout.arena_bytes.max(256)
                    + layout.local_part_bytes.max(256)
                    + layout.multiplier_bytes.max(256)) as u64,
                0,
                io,
            ],
            device_free: free as u64,
            device_total: total as u64,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        self.prepare(shape).map(|_| ())
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let requested = self.prepare(shape)?;
        let bytes = io_bytes_for(requested, self.fp16) as usize;
        let entry = self.plans.front_mut().expect("prepared GateRV2 HIP plan");
        entry
            .2
            .run(&self.stream, &input[..bytes], &mut output[..bytes])
    }

    fn enqueue_device(&mut self, _: Shape, _: u64, _: u64, _: CUstream) -> Result<()> {
        Err(InferError::Unimplemented("CUDA stream enqueue on HIP"))
    }

    fn session_info(&self) -> SessionInfo {
        let mut info = SessionInfo {
            cache_status: CacheStatus::Disabled,
            buffer_bytes: [(self.weight32_bytes + self.weight16_bytes) as u64, 0, 0, 0],
            ..Default::default()
        };
        if let Some((shape, _, _, buffers)) = self.plans.front() {
            info.prepared_input = Some(*shape);
            info.buffer_bytes = *buffers;
        }
        info
    }

    fn kernel_message(&self) -> String {
        if self.fp32 {
            "GateRV2 FP32 (HIP)".into()
        } else if self.fp16 {
            "GateRV2 FP16 with FP32 attention (HIP)".into()
        } else {
            "GateRV2 mixed precision with FP32 attention (HIP)".into()
        }
    }

    fn run_tiled_native(
        &mut self,
        page: PageBuffers<'_>,
        options: TilingOptions,
        variable: bool,
    ) -> Result<()> {
        let plan = plan_page(
            self,
            page.height,
            page.width,
            page.input.len(),
            page.output.len(),
            options,
            variable,
        )?;
        hip_page::run(self, page, &plan)
    }
}

enum Arg {
    Address(*mut c_void),
    Int(i32),
    Float(f32),
}

impl From<*mut c_void> for Arg {
    fn from(value: *mut c_void) -> Self {
        Self::Address(value)
    }
}
impl From<i32> for Arg {
    fn from(value: i32) -> Self {
        Self::Int(value)
    }
}
impl From<f32> for Arg {
    fn from(value: f32) -> Self {
        Self::Float(value)
    }
}
impl Arg {
    fn as_param(&mut self) -> *mut c_void {
        match self {
            Self::Address(value) => ptr::from_mut(value).cast(),
            Self::Int(value) => ptr::from_mut(value).cast(),
            Self::Float(value) => ptr::from_mut(value).cast(),
        }
    }
}

struct Launch<'module> {
    kernel: Kernel<'module>,
    grid: [u32; 3],
    threads: u32,
    args: Vec<Arg>,
}

struct Launches<'module> {
    module: &'module Module,
    kernels: std::collections::HashMap<String, Kernel<'module>>,
    dispatches: Vec<Launch<'module>>,
}

impl<'module> Launches<'module> {
    fn new(module: &'module Module) -> Self {
        Self {
            module,
            kernels: std::collections::HashMap::new(),
            dispatches: Vec::new(),
        }
    }

    fn push(&mut self, name: &str, grid: [u32; 3], threads: u32, args: Vec<Arg>) -> Result<()> {
        if grid.iter().any(|v| *v == 0) {
            return Err(InferError::InvalidArgument(
                "zero GateRV2 launch grid".into(),
            ));
        }
        let kernel = if let Some(&kernel) = self.kernels.get(name) {
            kernel
        } else {
            let symbol = CString::new(name).expect("GateRV2 kernel symbol");
            let kernel = self.module.kernel(&symbol).map_err(hip_error)?;
            self.kernels.insert(name.into(), kernel);
            kernel
        };
        self.dispatches.push(Launch {
            kernel,
            grid,
            threads,
            args,
        });
        Ok(())
    }

    fn enqueue(&mut self, stream: &Stream) -> pemulih_gambar_hip::Result<()> {
        let mut params = Vec::new();
        for launch in &mut self.dispatches {
            params.clear();
            params.extend(launch.args.iter_mut().map(Arg::as_param));
            // SAFETY: Every launch matches its declared kernel signature and the
            // captured allocations stay live for the lifetime of the graph.
            unsafe {
                stream.launch(
                    launch.kernel,
                    launch.grid,
                    [launch.threads, 1, 1],
                    &mut params,
                )
            }?;
        }
        Ok(())
    }
}
