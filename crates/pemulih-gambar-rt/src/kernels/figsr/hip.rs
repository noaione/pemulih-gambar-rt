//! FiGSR HIP adapter for the half-storage NHWC path with FP32 linear attention/FFT math.

use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::ptr;

use pemulih_gambar_common::binary::BinaryReader;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelInfo, ModelPackage, Precision, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_hip::fft::{C2R, FftPlan, R2C};
use pemulih_gambar_hip::{Device, DeviceBuffer, GraphExec, Kernel, Module, PinnedBuffer, Stream};

use super::memory::{FigsrShape, checked_shape};
use super::network::{Filter, Network};
use super::{CONFIGURATION, FEATURES, FOURIER, GROUP_BLOCKS, HIDDEN, SCALE};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::hip_page::{self, HipTilerSession, PageMemory};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

const HIDDEN4: usize = HIDDEN as usize - 4 * FOURIER as usize;

fn hip_error(error: pemulih_gambar_hip::Error) -> InferError {
    if error.is_out_of_memory() {
        InferError::OutOfMemory(error.to_string())
    } else {
        InferError::InvalidArgument(error.to_string())
    }
}

fn rgb_bytes(shape: FigsrShape, fp16: bool) -> usize {
    shape.pixels() * 3 * if fp16 { 2 } else { 4 }
}

fn activation_sizes(padded: FigsrShape, fp32: bool) -> [usize; 10] {
    let freq = FigsrShape {
        n: padded.n,
        h: padded.h,
        w: padded.w / 2 + 1,
    };
    let elem = if fp32 { 4 } else { 2 };
    let image = padded.pixels() * elem;
    let spectrum = freq.pixels() * elem;
    [
        FEATURES as usize * image,
        FEATURES as usize * image,
        FEATURES as usize * image,
        FEATURES as usize * image,
        2 * HIDDEN as usize * image,
        HIDDEN as usize * image,
        padded.pixels() * FOURIER as usize * 4,
        freq.pixels() * FOURIER as usize * 8,
        2 * FOURIER as usize * spectrum,
        2 * FOURIER as usize * spectrum,
    ]
}

struct Layout {
    offsets: [usize; 10],
    bytes: usize,
}

fn layout(padded: FigsrShape, fp32: bool) -> Layout {
    let sizes = activation_sizes(padded, fp32);
    let mut offsets = [0usize; 10];
    let mut bytes = 0usize;
    for (i, size) in sizes.into_iter().enumerate() {
        let offset = bytes.next_multiple_of(256);
        offsets[i] = offset;
        bytes = offset + size;
    }
    Layout {
        offsets,
        bytes: bytes.max(256),
    }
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

struct Forward<'a, 'm> {
    list: Launches<'m>,
    net: &'a Network,
    weights: *mut c_void,
    fp16: bool,
    fp32: bool,
    shape: FigsrShape,
    padded: FigsrShape,
    buffers: [*mut c_void; 10],
    input_rgb: *mut c_void,
    output_rgb: *mut c_void,
}

impl<'a, 'm> Forward<'a, 'm> {
    fn weight(&self, offset: usize) -> *mut c_void {
        self.weights.wrapping_byte_add(offset)
    }

    fn push(&mut self, name: &str, grid: [u32; 3], threads: u32, args: Vec<Arg>) -> Result<()> {
        self.list.push_kernel(name, grid, threads, args)
    }

    fn elementwise(&mut self, name: &str, count: usize, args: Vec<Arg>) -> Result<()> {
        let grid = [(count.div_ceil(256)).max(1) as u32, 1, 1];
        self.push(name, grid, 256, args)
    }

    fn conv(
        &mut self,
        out: *mut c_void,
        input: *mut c_void,
        filter: Filter,
        grid_shape: FigsrShape,
    ) -> Result<()> {
        let weight = self.weight(filter.weight);
        let sites = grid_shape.pixels();
        if filter.groups == 2 * FOURIER {
            let blocks = sites.div_ceil(256).max(1) as u32;
            return self.push(
                "depthwise_fpe",
                [blocks, 1, 1],
                256,
                vec![
                    out.into(),
                    input.into(),
                    weight.into(),
                    grid_shape.h.into(),
                    grid_shape.w.into(),
                    grid_shape.n.into(),
                ],
            );
        }
        let sites32 = i32::try_from(sites)
            .map_err(|_| InferError::InvalidArgument("FiGSR conv size overflow".into()))?;
        let rows = sites32;
        let tiles = pick_tiles(filter.cout);
        if self.list.no_matmul {
            let ry = filter.kh / 2;
            let rx = filter.kw / 2;
            let fits_spatial = filter.cin == 8
                && filter.cout == 8
                && filter.groups == 1
                && (32 + 2 * rx) * (16 + 2 * ry) <= 44 * 28
                && filter.kh * filter.kw <= 169;
            let fits_halo = filter.kh <= 3 && filter.kw <= 3;
            let (name, grid, threads) = if fits_spatial {
                let tx = (grid_shape.w as usize).div_ceil(32);
                let ty = (grid_shape.h as usize).div_ceil(16);
                (
                    "figsr_conv_spatial",
                    [(tx * ty).max(1) as u32, 1, grid_shape.n as u32],
                    256,
                )
            } else if fits_halo
                && filter.kh == 3
                && filter.kw == 3
                && filter.cout > 64
                && filter.cout % 32 == 0
            {
                let tx = (grid_shape.w as usize).div_ceil(16);
                let ty = (grid_shape.h as usize).div_ceil(8);
                let full = filter.cout as usize;
                let cin = filter.cin as usize;
                let tiles = (tx * ty).max(1) as u32;
                let mut offset = 0usize;
                while offset < full {
                    let local = (full - offset).min(64);
                    let (name, blocks) = if local == 64 {
                        ("figsr_conv_h_w64", 1u32)
                    } else {
                        ("figsr_conv_h_off", (local as u32).div_ceil(32).max(1))
                    };
                    self.push(
                        name,
                        [tiles, blocks, grid_shape.n as u32],
                        256,
                        vec![
                            out.into(),
                            input.into(),
                            weight.wrapping_byte_add(offset * 9 * cin * 2).into(),
                            grid_shape.h.into(),
                            grid_shape.w.into(),
                            filter.cin.into(),
                            filter.cin.into(),
                            (local as i32).into(),
                            (full as i32).into(),
                            (offset as i32).into(),
                            grid_shape.n.into(),
                        ],
                    )?;
                    offset += local;
                }
                return Ok(());
            } else if fits_halo {
                let tx = (grid_shape.w as usize).div_ceil(16);
                let ty = (grid_shape.h as usize).div_ceil(8);
                (
                    "figsr_conv_h",
                    [
                        (tx * ty).max(1) as u32,
                        ((filter.cout as usize).div_ceil(32)).max(1) as u32,
                        grid_shape.n as u32,
                    ],
                    256,
                )
            } else {
                (
                    "figsr_conv_h_generic",
                    [
                        sites.div_ceil(64).max(1) as u32,
                        ((filter.cout as usize).div_ceil(32)).max(1) as u32,
                        1,
                    ],
                    128,
                )
            };
            return self.push(
                name,
                grid,
                threads,
                vec![
                    out.into(),
                    input.into(),
                    weight.into(),
                    grid_shape.h.into(),
                    grid_shape.w.into(),
                    filter.kh.into(),
                    filter.kw.into(),
                    filter.cin.into(),
                    filter.cin.into(),
                    filter.cout.into(),
                    grid_shape.n.into(),
                ],
            );
        }
        if filter.cin == 8
            && filter.cout == 8
            && filter.groups == 1
            && (filter.kh > 3 || filter.kw > 3)
        {
            let grid = [
                (grid_shape.w as usize).div_ceil(16).max(1) as u32,
                (grid_shape.h as usize).div_ceil(64).max(1) as u32,
                grid_shape.n as u32,
            ];
            return self.push(
                "figsr_conv8_halo_h",
                grid,
                512,
                vec![
                    out.into(),
                    input.into(),
                    weight.into(),
                    grid_shape.h.into(),
                    grid_shape.w.into(),
                    filter.kh.into(),
                    filter.kw.into(),
                    grid_shape.n.into(),
                ],
            );
        }
        if filter.kh == 1 && filter.kw == 1 {
            let name = format!("figsr_proj_lds_h_{tiles}");
            let grid = [
                sites.div_ceil(64).max(1) as u32,
                (filter.cout as usize)
                    .div_ceil((16 * tiles) as usize)
                    .max(1) as u32,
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
                    rows.into(),
                    filter.cin.into(),
                    filter.cin.into(),
                    filter.cout.into(),
                ],
            )
        } else if filter.kh == 3 && filter.kw == 3 && filter.cin % 16 == 0 {
            let name = format!("figsr_conv3_lds_h_{tiles}");
            let out_blocks = (filter.cout as usize)
                .div_ceil((16 * tiles) as usize)
                .max(1);
            let grid = [
                (grid_shape.w as usize).div_ceil(16).max(1) as u32,
                (grid_shape.h as usize).div_ceil(16).max(1) as u32,
                (grid_shape.n as usize * out_blocks) as u32,
            ];
            self.push(
                &name,
                grid,
                512,
                vec![
                    out.into(),
                    input.into(),
                    weight.into(),
                    grid_shape.h.into(),
                    grid_shape.w.into(),
                    filter.cin.into(),
                    filter.cin.into(),
                    filter.cout.into(),
                    grid_shape.n.into(),
                ],
            )
        } else {
            let name = format!("figsr_conv_direct_h_{tiles}");
            let grid = [
                sites.div_ceil(64).max(1) as u32,
                (filter.cout as usize)
                    .div_ceil((16 * tiles) as usize)
                    .max(1) as u32,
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
                    grid_shape.h.into(),
                    grid_shape.w.into(),
                    filter.kh.into(),
                    filter.kw.into(),
                    filter.cin.into(),
                    filter.cin.into(),
                    filter.cout.into(),
                    grid_shape.n.into(),
                ],
            )
        }
    }

    fn conv_f32(
        &mut self,
        out: *mut c_void,
        input: *mut c_void,
        filter: Filter,
        grid_shape: FigsrShape,
    ) -> Result<()> {
        let weight = self.weight(filter.weight);
        let bias = self.weight(filter.bias);
        let sites = grid_shape.pixels();
        if filter.groups == filter.cin && filter.cin == filter.cout {
            let vec_count = (filter.cout as usize).div_ceil(4);
            let total = sites * vec_count;
            self.push(
                "pgrt_f32_depthwise",
                [total.div_ceil(256).max(1) as u32, 1, 1],
                256,
                vec![
                    out.into(),
                    input.into(),
                    weight.into(),
                    bias.into(),
                    grid_shape.n.into(),
                    grid_shape.h.into(),
                    grid_shape.w.into(),
                    filter.cout.into(),
                    filter.kh.into(),
                    filter.kw.into(),
                    filter.cin.into(),
                    0i32.into(),
                    filter.cout.into(),
                    0i32.into(),
                    0i32.into(),
                ],
            )
        } else {
            let cout_g = filter.cout / filter.groups;
            let gy = filter.groups * ((cout_g + 31) / 32).max(1);
            self.push(
                "pgrt_f32_conv_nhwc",
                [sites.div_ceil(64).max(1) as u32, gy as u32, 1],
                256,
                vec![
                    out.into(),
                    input.into(),
                    weight.into(),
                    bias.into(),
                    grid_shape.n.into(),
                    grid_shape.h.into(),
                    grid_shape.w.into(),
                    filter.cin.into(),
                    filter.cout.into(),
                    filter.kh.into(),
                    filter.kw.into(),
                    filter.groups.into(),
                    filter.cin.into(),
                    0i32.into(),
                    filter.cout.into(),
                    0i32.into(),
                    0i32.into(),
                ],
            )
        }
    }

    fn forward_fp32(&mut self) -> Result<()> {
        let spatial = self.padded;
        let freq = FigsrShape {
            n: spatial.n,
            h: spatial.h,
            w: spatial.w / 2 + 1,
        };
        let area = spatial.area();
        let pixels = spatial.pixels();
        let bins = freq.area();
        let freq_pixels = freq.pixels();
        let ortho = 1.0f32 / (area as f32).sqrt();
        let [
            state,
            norm,
            stem,
            middle,
            expanded,
            values,
            fourier_buf,
            complex,
            spectral,
            spectral_work,
        ] = self.buffers;
        let rgb_stats = self.weight(self.net.rgb);
        let pack_count = spatial.pixels() * 8;
        self.elementwise(
            "figsr_f32_pack_rgb",
            pack_count,
            vec![
                spectral.into(),
                self.input_rgb.into(),
                rgb_stats.into(),
                self.shape.h.into(),
                self.shape.w.into(),
                spatial.h.into(),
                spatial.w.into(),
                (pack_count as i32).into(),
            ],
        )?;
        self.conv_f32(state, spectral, self.net.head, spatial)?;
        let feature_count = spatial.pixels() * FEATURES as usize;
        self.elementwise(
            "figsr_f32_copy",
            feature_count,
            vec![stem.into(), state.into(), (feature_count as i32).into()],
        )?;
        self.elementwise(
            "figsr_f32_rms_norm",
            feature_count,
            vec![
                norm.into(),
                state.into(),
                self.weight(self.net.blocks[0].norm).into(),
                (pixels as i32).into(),
            ],
        )?;
        let block_count = self.net.blocks.len();
        for i in 0..block_count {
            let block = self.net.blocks[i];
            self.conv_f32(expanded, norm, block.expand, spatial)?;
            let plain_count = spatial.pixels() * HIDDEN4;
            self.elementwise(
                "figsr_f32_gate_identity",
                plain_count,
                vec![values.into(), expanded.into(), (pixels as i32).into()],
            )?;
            self.elementwise(
                "figsr_f32_extract_fourier",
                spatial.pixels(),
                vec![
                    fourier_buf.into(),
                    expanded.into(),
                    area.into(),
                    (pixels as i32).into(),
                ],
            )?;
            self.list.push_r2c(fourier_buf, complex)?;
            self.elementwise(
                "figsr_f32_spectrum_norm",
                freq.pixels(),
                vec![
                    spectral.into(),
                    complex.into(),
                    self.weight(block.spectral_norm).into(),
                    bins.into(),
                    (freq_pixels as i32).into(),
                    ortho.into(),
                ],
            )?;
            self.conv_f32(spectral_work, spectral, block.fpe, freq)?;
            let spec_elems = freq_pixels * 2 * FOURIER as usize;
            self.elementwise(
                "figsr_f32_add_inplace",
                spec_elems,
                vec![
                    spectral_work.into(),
                    spectral.into(),
                    (spec_elems as i32).into(),
                ],
            )?;
            self.conv_f32(spectral, spectral_work, block.fdc, freq)?;
            let gelu_count = freq_pixels * FOURIER as usize;
            self.elementwise(
                "figsr_f32_spectrum_gelu",
                gelu_count,
                vec![
                    complex.into(),
                    spectral.into(),
                    bins.into(),
                    (freq_pixels as i32).into(),
                ],
            )?;
            self.list.push_c2r(complex, fourier_buf)?;
            self.elementwise(
                "figsr_f32_inverse_norm",
                spatial.pixels(),
                vec![
                    values.into(),
                    fourier_buf.into(),
                    self.weight(block.inverse_norm).into(),
                    expanded.into(),
                    area.into(),
                    (pixels as i32).into(),
                    ortho.into(),
                ],
            )?;
            let fourier_count = spatial.pixels() * FOURIER as usize;
            let mut offset = (HIDDEN as usize - 3 * FOURIER as usize) as i32;
            for filter in [block.square, block.row, block.column] {
                self.elementwise(
                    "figsr_f32_split_spatial",
                    fourier_count,
                    vec![
                        spectral.into(),
                        expanded.into(),
                        offset.into(),
                        (pixels as i32).into(),
                    ],
                )?;
                self.conv_f32(fourier_buf, spectral, filter, spatial)?;
                self.elementwise(
                    "figsr_f32_gate_spatial",
                    fourier_count,
                    vec![
                        values.into(),
                        fourier_buf.into(),
                        expanded.into(),
                        offset.into(),
                        (pixels as i32).into(),
                    ],
                )?;
                offset += FOURIER;
            }
            self.conv_f32(norm, values, block.project, spatial)?;
            if i + 1 < block_count {
                self.elementwise(
                    "figsr_f32_residual_norm",
                    feature_count,
                    vec![
                        state.into(),
                        norm.into(),
                        self.weight(self.net.blocks[i + 1].norm).into(),
                        (pixels as i32).into(),
                    ],
                )?;
            } else {
                self.elementwise(
                    "figsr_f32_add_residual",
                    feature_count,
                    vec![state.into(), norm.into(), (feature_count as i32).into()],
                )?;
            }
            if i + 1 == GROUP_BLOCKS as usize {
                self.elementwise(
                    "figsr_f32_copy",
                    feature_count,
                    vec![middle.into(), state.into(), (feature_count as i32).into()],
                )?;
            }
        }
        self.conv_f32(norm, state, self.net.end, spatial)?;
        let tail_count = spatial.pixels() * 96;
        self.elementwise(
            "figsr_f32_concat_tail",
            tail_count,
            vec![
                expanded.into(),
                norm.into(),
                stem.into(),
                middle.into(),
                (pixels as i32).into(),
            ],
        )?;
        self.conv_f32(state, expanded, self.net.combine, spatial)?;
        self.conv_f32(norm, state, self.net.tail, spatial)?;
        let shuffle_count = self.shape.pixels() * 3 * (SCALE as usize) * (SCALE as usize);
        self.elementwise(
            "figsr_f32_shuffle_rgb",
            shuffle_count,
            vec![
                self.output_rgb.into(),
                norm.into(),
                rgb_stats.into(),
                self.shape.h.into(),
                self.shape.w.into(),
                spatial.h.into(),
                spatial.w.into(),
                (shuffle_count as i32).into(),
            ],
        )
    }

    fn forward(&mut self) -> Result<()> {
        if self.fp32 {
            return self.forward_fp32();
        }
        let spatial = self.padded;
        let freq = FigsrShape {
            n: spatial.n,
            h: spatial.h,
            w: spatial.w / 2 + 1,
        };
        let area = spatial.area() as i32;
        let pixels = spatial.pixels() as i32;
        let bins = freq.area() as i32;
        let freq_pixels = freq.pixels() as i32;
        let ortho = 1.0f32 / (area as f32).sqrt();
        let fp16 = self.fp16 as i32;
        let [
            state,
            norm,
            stem,
            middle,
            expanded,
            values,
            fourier_buf,
            complex,
            spectral,
            spectral_work,
        ] = self.buffers;
        let null: *mut c_void = ptr::null_mut();
        let rgb_stats = self.weight(self.net.rgb);

        // Pack RGB into the padded 8-lane NHWC buffer (`spectral` is large enough).
        let pack_count = spatial.pixels() * 8;
        self.elementwise(
            "pack_rgb",
            pack_count,
            vec![
                spectral.into(),
                self.input_rgb.into(),
                rgb_stats.into(),
                self.shape.h.into(),
                self.shape.w.into(),
                spatial.h.into(),
                spatial.w.into(),
                (pack_count as i32).into(),
                fp16.into(),
            ],
        )?;

        // Stem conv + bias.
        self.conv(state, spectral, self.net.head, spatial)?;
        let head_count = spatial.pixels() * self.net.head.cout as usize;
        self.elementwise(
            "bias_residual",
            head_count,
            vec![
                state.into(),
                state.into(),
                self.weight(self.net.head.bias).into(),
                null.into(),
                self.net.head.cout.into(),
                (head_count as i32).into(),
                fp16.into(),
            ],
        )?;
        let feature_count = spatial.pixels() * FEATURES as usize;
        self.elementwise(
            "copy_channels",
            feature_count,
            vec![
                stem.into(),
                state.into(),
                (FEATURES as i32).into(),
                (FEATURES as i32).into(),
                0i32.into(),
                0i32.into(),
                FEATURES.into(),
                (feature_count as i32).into(),
            ],
        )?;

        let norm0 = self.net.blocks[0].norm;
        self.elementwise(
            "rms_norm",
            feature_count,
            vec![
                norm.into(),
                state.into(),
                self.weight(norm0).into(),
                pixels.into(),
                fp16.into(),
            ],
        )?;

        let block_count = self.net.blocks.len();
        for i in 0..block_count {
            let block = self.net.blocks[i];
            let expand_bias = self.weight(block.expand.bias);
            self.conv(expanded, norm, block.expand, spatial)?;
            let plain = spatial.pixels() * HIDDEN4;
            let identity_grid = [(spatial.pixels() * 6).div_ceil(256).max(1) as u32, 1, 1];
            self.push(
                "gate_identity",
                identity_grid,
                256,
                vec![
                    values.into(),
                    expanded.into(),
                    expand_bias.into(),
                    (plain as i32).into(),
                    fp16.into(),
                ],
            )?;
            self.push(
                "extract_fourier_half",
                [spatial.pixels().div_ceil(256).max(1) as u32, 1, 1],
                256,
                vec![
                    fourier_buf.into(),
                    expanded.into(),
                    expand_bias.into(),
                    area.into(),
                    pixels.into(),
                    fp16.into(),
                ],
            )?;
            self.list.push_r2c(fourier_buf, complex)?;

            let spec_count = 2 * FOURIER as usize * freq.pixels();
            self.elementwise(
                "spectrum_norm",
                spec_count,
                vec![
                    spectral.into(),
                    complex.into(),
                    self.weight(block.spectral_norm).into(),
                    bins.into(),
                    freq_pixels.into(),
                    ortho.into(),
                    fp16.into(),
                ],
            )?;
            self.conv(spectral_work, spectral, block.fpe, freq)?;
            let spec_elems = freq.pixels() * 2 * FOURIER as usize;
            self.elementwise(
                "bias_residual",
                spec_elems,
                vec![
                    spectral_work.into(),
                    spectral_work.into(),
                    self.weight(block.fpe.bias).into(),
                    spectral.into(),
                    (2 * FOURIER).into(),
                    (spec_elems as i32).into(),
                    fp16.into(),
                ],
            )?;
            self.conv(spectral, spectral_work, block.fdc, freq)?;
            let gelu_count = freq.pixels() * FOURIER as usize;
            self.elementwise(
                "spectrum_gelu",
                gelu_count,
                vec![
                    complex.into(),
                    spectral.into(),
                    self.weight(block.fdc.bias).into(),
                    bins.into(),
                    (gelu_count as i32).into(),
                    fp16.into(),
                ],
            )?;
            self.list.push_c2r(complex, fourier_buf)?;
            let fourier_count = spatial.pixels() * FOURIER as usize;
            self.elementwise(
                "inverse_norm",
                fourier_count,
                vec![
                    values.into(),
                    fourier_buf.into(),
                    self.weight(block.inverse_norm).into(),
                    expanded.into(),
                    expand_bias.into(),
                    area.into(),
                    pixels.into(),
                    ortho.into(),
                    fp16.into(),
                ],
            )?;

            let mut offset = (HIDDEN as usize - 3 * FOURIER as usize) as i32;
            for filter in [block.square, block.row, block.column] {
                let ry = filter.kh / 2;
                let rx = filter.kw / 2;
                let fits_spatial = filter.cin == 8
                    && filter.cout == 8
                    && filter.groups == 1
                    && (32 + 2 * rx) * (16 + 2 * ry) <= 44 * 28
                    && filter.kh * filter.kw <= 169;
                if self.list.no_matmul && fits_spatial {
                    let tx = (spatial.w as usize).div_ceil(32);
                    let ty = (spatial.h as usize).div_ceil(16);
                    self.push(
                        "figsr_conv_spatial_fused",
                        [(tx * ty).max(1) as u32, 1, spatial.n as u32],
                        256,
                        vec![
                            values.into(),
                            expanded.into(),
                            self.weight(filter.weight).into(),
                            self.weight(filter.bias).into(),
                            expand_bias.into(),
                            spatial.h.into(),
                            spatial.w.into(),
                            filter.kh.into(),
                            filter.kw.into(),
                            offset.into(),
                            fp16.into(),
                            spatial.n.into(),
                        ],
                    )?;
                    offset += FOURIER;
                    continue;
                }
                if !self.list.no_matmul && fits_spatial && filter.cin == 8 && filter.cout == 8 {
                    let grid = [
                        (spatial.w as usize).div_ceil(16).max(1) as u32,
                        (spatial.h as usize).div_ceil(64).max(1) as u32,
                        spatial.n as u32,
                    ];
                    self.push(
                        "figsr_conv8_fused_h",
                        grid,
                        512,
                        vec![
                            values.into(),
                            expanded.into(),
                            self.weight(filter.weight).into(),
                            self.weight(filter.bias).into(),
                            expand_bias.into(),
                            offset.into(),
                            spatial.h.into(),
                            spatial.w.into(),
                            filter.kh.into(),
                            filter.kw.into(),
                            spatial.n.into(),
                            fp16.into(),
                        ],
                    )?;
                } else {
                    self.elementwise(
                        "split_spatial",
                        fourier_count,
                        vec![
                            spectral.into(),
                            expanded.into(),
                            expand_bias.into(),
                            offset.into(),
                            (fourier_count as i32).into(),
                            fp16.into(),
                        ],
                    )?;
                    self.conv(fourier_buf, spectral, filter, spatial)?;
                    self.push(
                        "gate_spatial",
                        [(fourier_count / 4).div_ceil(256).max(1) as u32, 1, 1],
                        256,
                        vec![
                            values.into(),
                            fourier_buf.into(),
                            self.weight(filter.bias).into(),
                            expanded.into(),
                            expand_bias.into(),
                            offset.into(),
                            (fourier_count as i32).into(),
                            fp16.into(),
                        ],
                    )?;
                }
                offset += FOURIER;
            }

            self.conv(norm, values, block.project, spatial)?;
            let project_bias = self.weight(block.project.bias);
            if i + 1 < block_count {
                let next_norm = self.weight(self.net.blocks[i + 1].norm);
                self.elementwise(
                    "residual_norm",
                    feature_count,
                    vec![
                        state.into(),
                        norm.into(),
                        project_bias.into(),
                        next_norm.into(),
                        pixels.into(),
                        fp16.into(),
                    ],
                )?;
            } else {
                self.elementwise(
                    "bias_residual",
                    feature_count,
                    vec![
                        state.into(),
                        norm.into(),
                        project_bias.into(),
                        state.into(),
                        FEATURES.into(),
                        (feature_count as i32).into(),
                        fp16.into(),
                    ],
                )?;
            }
            if i + 1 == GROUP_BLOCKS as usize {
                self.elementwise(
                    "copy_channels",
                    feature_count,
                    vec![
                        middle.into(),
                        state.into(),
                        (FEATURES as i32).into(),
                        (FEATURES as i32).into(),
                        0i32.into(),
                        0i32.into(),
                        FEATURES.into(),
                        (feature_count as i32).into(),
                    ],
                )?;
            }
        }

        // Tail: end conv, concatenate normalized/stem/middle, combine and RGB head.
        self.conv(norm, state, self.net.end, spatial)?;
        self.elementwise(
            "bias_residual",
            feature_count,
            vec![
                norm.into(),
                norm.into(),
                self.weight(self.net.end.bias).into(),
                null.into(),
                self.net.end.cout.into(),
                (feature_count as i32).into(),
                fp16.into(),
            ],
        )?;
        let wide = 3 * FEATURES as usize;
        for (out_off, src) in [
            (0i32, norm),
            (FEATURES as i32, stem),
            (2 * FEATURES as i32, middle),
        ] {
            self.elementwise(
                "copy_channels",
                feature_count,
                vec![
                    expanded.into(),
                    src.into(),
                    (wide as i32).into(),
                    FEATURES.into(),
                    out_off.into(),
                    0i32.into(),
                    FEATURES.into(),
                    (feature_count as i32).into(),
                ],
            )?;
        }
        self.conv(state, expanded, self.net.combine, spatial)?;
        self.elementwise(
            "bias_residual",
            feature_count,
            vec![
                state.into(),
                state.into(),
                self.weight(self.net.combine.bias).into(),
                null.into(),
                self.net.combine.cout.into(),
                (feature_count as i32).into(),
                fp16.into(),
            ],
        )?;
        self.conv(norm, state, self.net.tail, spatial)?;
        let shuffle_count = self.shape.pixels() * 3 * (SCALE as usize) * (SCALE as usize);
        self.elementwise(
            "shuffle_rgb",
            shuffle_count,
            vec![
                self.output_rgb.into(),
                norm.into(),
                self.weight(self.net.tail.bias).into(),
                rgb_stats.into(),
                self.shape.h.into(),
                self.shape.w.into(),
                spatial.h.into(),
                spatial.w.into(),
                (shuffle_count as i32).into(),
                fp16.into(),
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
    #[allow(dead_code)]
    arena: DeviceBuffer,
    #[allow(dead_code)]
    fft: [FftPlan; 2],
    #[allow(dead_code)]
    fft_workspace: Option<DeviceBuffer>,
    device: Device,
    fft_bytes: usize,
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

    fn capture(session: &mut FigsrHipSession, shape: FigsrShape) -> Result<Self> {
        let device = session.device;
        let fp16 = session.fp16;
        let raw_bytes = rgb_bytes(shape, fp16);
        let input = DeviceBuffer::new(device, raw_bytes).map_err(hip_error)?;
        let output = DeviceBuffer::new(device, raw_bytes * (SCALE as usize) * (SCALE as usize))
            .map_err(hip_error)?;
        let host_input = PinnedBuffer::new(device, raw_bytes).map_err(hip_error)?;
        let host_output =
            PinnedBuffer::new(device, raw_bytes * (SCALE as usize) * (SCALE as usize))
                .map_err(hip_error)?;
        let padded = shape.padded();
        let layout = layout(padded, session.fp32);
        let arena = DeviceBuffer::new(device, layout.bytes).map_err(hip_error)?;
        let mut buffers = [ptr::null_mut(); 10];
        for (i, slot) in buffers.iter_mut().enumerate() {
            *slot = arena.at(layout.offsets[i]);
        }
        let (r2c, r2c_bytes) =
            FftPlan::make_2d([padded.h, padded.w], R2C, padded.n * FOURIER).map_err(hip_error)?;
        let (c2r, c2r_bytes) =
            FftPlan::make_2d([padded.h, padded.w], C2R, padded.n * FOURIER).map_err(hip_error)?;
        let fft_bytes = r2c_bytes.max(c2r_bytes);
        let fft_workspace = if fft_bytes > 0 {
            let buffer = DeviceBuffer::new(device, fft_bytes).map_err(hip_error)?;
            r2c.set_work_area(buffer.as_ptr()).map_err(hip_error)?;
            c2r.set_work_area(buffer.as_ptr()).map_err(hip_error)?;
            Some(buffer)
        } else {
            None
        };
        r2c.set_stream(&session.stream).map_err(hip_error)?;
        c2r.set_stream(&session.stream).map_err(hip_error)?;

        let network = session.network.clone();
        let weights = session.weights.as_ptr();
        let mut fwd = Forward {
            list: Launches::new(&session.module),
            net: &network,
            weights,
            fp16,
            fp32: session.fp32,
            shape,
            padded,
            buffers,
            input_rgb: input.as_ptr(),
            output_rgb: output.as_ptr(),
        };
        fwd.forward()?;
        let graph = session
            .stream
            .capture(|stream| fwd.list.enqueue(stream, [&r2c, &c2r]))
            .map_err(hip_error)?;
        Ok(Self {
            graph,
            input,
            output,
            host_input,
            host_output,
            arena,
            fft: [r2c, c2r],
            fft_workspace,
            device,
            fft_bytes,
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

struct FigsrHipSession {
    plans: VecDeque<(Shape, FigsrShape, HipPlan, [u64; 4])>,
    page_memory: PageMemory,
    stream: Stream,
    weights: DeviceBuffer,
    network: Network,
    module: Module,
    device: Device,
    fp16: bool,
    fp32: bool,
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    if package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported FiGSR model payload version".into(),
        ));
    }
    if !matches!(
        options.precision,
        Precision::Fp16 | Precision::Mixed | Precision::Fp32
    ) {
        return Err(InferError::InvalidArgument(
            "FiGSR HIP requires FP16, mixed, or FP32 precision".into(),
        ));
    }
    if let Some(name) = options.kernel_options.keys().next() {
        return Err(InferError::InvalidArgument(format!(
            "Invalid FiGSR kernel option: {name}"
        )));
    }
    let source_net = Network::new(4);
    let mut arch = BinaryReader::new(package.section(1));
    for expected in CONFIGURATION {
        if arch.read_u32()? != expected {
            return Err(InferError::InvalidArgument(
                "Unsupported FiGSR architecture".into(),
            ));
        }
    }
    let data = package.section(3);
    if !arch.is_empty()
        || !package.section(2).is_empty()
        || package.section(4).len() != 32
        || data.len() != source_net.bytes
    {
        return Err(InferError::InvalidArgument(
            "Invalid FiGSR metadata or weights".into(),
        ));
    }
    let fp32 = options.precision == Precision::Fp32;
    let (network, packed) = if fp32 {
        let network = source_net.clone();
        let packed = data.to_vec();
        (network, packed)
    } else {
        let network = Network::new(2);
        let packed = network.half_weights(&source_net, data)?;
        (network, packed)
    };
    let device = Device::open(options.device_id).map_err(hip_error)?;
    let module = Module::figsr(device).map_err(hip_error)?;
    let mut weights = DeviceBuffer::new(device, packed.len()).map_err(hip_error)?;
    weights.upload(&packed).map_err(hip_error)?;
    let stream = Stream::new(device).map_err(hip_error)?;
    Ok(Box::new(FigsrHipSession {
        plans: VecDeque::new(),
        page_memory: PageMemory::default(),
        stream,
        weights,
        network,
        module,
        device,
        fp16: options.precision == Precision::Fp16,
        fp32,
    }))
}

impl FigsrHipSession {
    fn prepare(&mut self, shape: Shape) -> Result<FigsrShape> {
        let requested = checked_shape(shape)?;
        if let Some(index) = self.plans.iter().position(|entry| entry.0 == shape) {
            let entry = self.plans.remove(index).expect("cached plan index");
            self.plans.push_front(entry);
            return Ok(requested);
        }
        self.stream.synchronize().map_err(hip_error)?;
        if self.plans.len() == 2 {
            self.plans.pop_back();
        }
        let plan = HipPlan::capture(self, requested)?;
        let io =
            (rgb_bytes(requested, self.fp16) * (1 + (SCALE as usize) * (SCALE as usize))) as u64;
        let padded = requested.padded();
        let activation_bytes: usize = activation_sizes(padded, self.fp32).into_iter().sum();
        let buffers = [
            self.network.bytes as u64,
            activation_bytes as u64,
            plan.fft_bytes as u64,
            io,
        ];
        self.plans.push_front((shape, requested, plan, buffers));
        Ok(requested)
    }
}

impl Drop for FigsrHipSession {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

impl HipTilerSession for FigsrHipSession {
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
        let plan = &mut self.plans.front_mut().expect("prepared FiGSR HIP plan").2;
        (plan.input_ptr(), plan.output_ptr())
    }

    fn page_enqueue(&mut self) -> Result<()> {
        let stream = &self.stream;
        let plan = &mut self.plans.front_mut().expect("prepared FiGSR HIP plan").2;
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

impl KernelSession for FigsrHipSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "figsr",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 2,
            minimum: 6,
            internal_border: 8,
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
                shape: Shape::nchw(0, 3, 0, 0),
                dtype,
                bytes: 0,
            },
            output: TensorDesc {
                name: "output",
                shape: Shape::nchw(0, 3, 0, 0),
                dtype,
                bytes: 0,
            },
        }
    }

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        let input = checked_shape(shape)?;
        let mut io = self.tensors();
        io.input.shape = shape;
        io.input.bytes = rgb_bytes(input, self.fp16) as u64;
        let [n, _, h, w] = shape.dimensions;
        io.output.shape = Shape::nchw(n, 3, h * SCALE as u32, w * SCALE as u32);
        io.output.bytes = io.input.bytes * (SCALE as u64) * (SCALE as u64);
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let input = checked_shape(shape)?;
        let padded = input.padded();
        let activation: usize = activation_sizes(padded, self.fp32).into_iter().sum();
        let (free, total) = self.device.memory().map_err(hip_error)?;
        let io = if self.plans.front().is_some_and(|entry| entry.0 == shape) {
            (rgb_bytes(input, self.fp16) * (1 + (SCALE as usize) * (SCALE as usize))) as u64
        } else {
            0
        };
        let workspace = self
            .plans
            .front()
            .map_or(0, |entry| entry.2.fft_bytes as u64);
        Ok(MemoryInfo {
            buffer_bytes: [self.network.bytes as u64, activation as u64, workspace, io],
            device_free: free as u64,
            device_total: total as u64,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        self.prepare(shape).map(|_| ())
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let requested = self.prepare(shape)?;
        let in_bytes = rgb_bytes(requested, self.fp16);
        let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
        let entry = self.plans.front_mut().expect("prepared FiGSR HIP plan");
        entry
            .2
            .run(&self.stream, &input[..in_bytes], &mut output[..out_bytes])
    }

    fn enqueue_device(&mut self, _: Shape, _: u64, _: u64, _: CUstream) -> Result<()> {
        Err(InferError::Unimplemented("CUDA stream enqueue on HIP"))
    }

    fn session_info(&self) -> SessionInfo {
        let mut info = SessionInfo {
            cache_status: CacheStatus::Disabled,
            buffer_bytes: [self.network.bytes as u64, 0, 0, 0],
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
            "FiGSR NHWC FP32 (HIP)".into()
        } else if self.fp16 {
            "FiGSR NHWC FP16 (HIP)".into()
        } else {
            "FiGSR NHWC mixed precision (HIP)".into()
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

enum Op<'m> {
    Kernel {
        kernel: Kernel<'m>,
        grid: [u32; 3],
        threads: u32,
        args: Vec<Arg>,
    },
    R2C {
        input: *mut c_void,
        output: *mut c_void,
    },
    C2R {
        input: *mut c_void,
        output: *mut c_void,
    },
}

struct Launches<'m> {
    module: &'m Module,
    kernels: std::collections::HashMap<String, Kernel<'m>>,
    ops: Vec<Op<'m>>,
    no_matmul: bool,
}

impl<'m> Launches<'m> {
    fn new(module: &'m Module) -> Self {
        Self {
            module,
            kernels: std::collections::HashMap::new(),
            ops: Vec::new(),
            no_matmul: module.no_matmul(),
        }
    }

    fn push_kernel(
        &mut self,
        name: &str,
        grid: [u32; 3],
        threads: u32,
        args: Vec<Arg>,
    ) -> Result<()> {
        if grid.iter().any(|v| *v == 0) {
            return Err(InferError::InvalidArgument("zero FiGSR launch grid".into()));
        }
        let kernel = if let Some(&kernel) = self.kernels.get(name) {
            kernel
        } else {
            let symbol = CString::new(name).expect("FiGSR kernel symbol");
            let kernel = self.module.kernel(&symbol).map_err(hip_error)?;
            self.kernels.insert(name.into(), kernel);
            kernel
        };
        self.ops.push(Op::Kernel {
            kernel,
            grid,
            threads,
            args,
        });
        Ok(())
    }

    fn push_r2c(&mut self, input: *mut c_void, output: *mut c_void) -> Result<()> {
        self.ops.push(Op::R2C { input, output });
        Ok(())
    }

    fn push_c2r(&mut self, input: *mut c_void, output: *mut c_void) -> Result<()> {
        self.ops.push(Op::C2R { input, output });
        Ok(())
    }

    fn enqueue(&mut self, stream: &Stream, fft: [&FftPlan; 2]) -> pemulih_gambar_hip::Result<()> {
        let mut params = Vec::new();
        for op in &mut self.ops {
            match op {
                Op::Kernel {
                    kernel,
                    grid,
                    threads,
                    args,
                } => {
                    params.clear();
                    params.extend(args.iter_mut().map(Arg::as_param));
                    // SAFETY: Every launch matches its declared kernel signature and the
                    // captured allocations stay live for the lifetime of the graph.
                    unsafe { stream.launch(*kernel, *grid, [*threads, 1, 1], &mut params) }?;
                }
                Op::R2C { input, output } => fft[0].exec_r2c(*input, *output)?,
                Op::C2R { input, output } => fft[1].exec_c2r(*input, *output)?,
            }
        }
        Ok(())
    }
}
