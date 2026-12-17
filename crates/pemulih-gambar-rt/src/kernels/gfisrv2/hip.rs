//! GFISRv2 HIP adapter for the NHWC FP16/mixed half-storage path.

use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::ptr;

use pemulih_gambar_common::binary::BinaryReader;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelFamily, ModelInfo, ModelPackage, Precision, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_cuda::float_to_half;
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_hip::fft::{C2R, FftPlan, R2C};
use pemulih_gambar_hip::{Device, DeviceBuffer, GraphExec, Kernel, Module, PinnedBuffer, Stream};

use super::memory::{Gfisrv2Shape, checked_shape};
use super::network::{Filter, Network};
use super::weights::block_canon;
use super::{BAND, BLOCKS, CHANNELS, CONFIGURATION, FOURIER, FREQ_LANES, HIDDEN, RGB_LANES, SCALE};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::hip_page::{self, HipTilerSession, PageMemory};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

fn hip_error(error: pemulih_gambar_hip::Error) -> InferError {
    if error.is_out_of_memory() {
        InferError::OutOfMemory(error.to_string())
    } else {
        InferError::InvalidArgument(error.to_string())
    }
}

fn cdiv(a: usize, b: usize) -> u32 {
    (a.div_ceil(b).max(1)) as u32
}

fn grid_x(a: usize, threads: usize) -> [u32; 3] {
    [cdiv(a, threads), 1, 1]
}

fn conv_tiles(cout: i32) -> usize {
    if cout % 128 == 0 {
        8
    } else if cout % 96 == 0 {
        6
    } else if cout % 48 == 0 {
        3
    } else {
        4
    }
}

#[derive(Clone, Copy)]
struct FilterOffsets {
    weight: usize,
    bias: usize,
}

#[derive(Clone, Copy)]
struct BlockOffsets {
    norm_scale: usize,
    norm_offset: usize,
    expand_w: usize,
    expand_b: usize,
    pre_scale: usize,
    pre_offset: usize,
    position_w: usize,
    position_b: usize,
    project_freq_w: usize,
    project_freq_b: usize,
    post_scale: usize,
    post_offset: usize,
    bands_w: [usize; 3],
    bands_b: [usize; 3],
    project_w: usize,
    project_b: usize,
    gamma: usize,
}

struct WeightLayout {
    first_w: usize,
    first_b: usize,
    blocks: Vec<BlockOffsets>,
    tail_expand_w: usize,
    tail_expand_b: usize,
    tail_project_w: usize,
    tail_project_b: usize,
    last_w: usize,
    last_b: usize,
}

struct Blob {
    bytes: Vec<u8>,
}

impl Blob {
    fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    fn align(&mut self, alignment: usize) -> usize {
        let start = self.bytes.len().div_ceil(alignment) * alignment;
        self.bytes.resize(start, 0);
        start
    }

    fn push_f32s(&mut self, values: &[f32]) -> usize {
        let start = self.align(16);
        for &v in values {
            self.bytes.extend_from_slice(&v.to_le_bytes());
        }
        start
    }

    fn push_halves(&mut self, values: &[f32], what: &str) -> Result<usize> {
        let start = self.align(16);
        for &v in values {
            let h = float_to_half(v);
            if v.is_finite() && (h & 0x7fff) >= 0x7c00 {
                return Err(InferError::InvalidArgument(format!(
                    "GFISRv2 {what} exceed the finite FP16 range"
                )));
            }
            self.bytes.extend_from_slice(&h.to_le_bytes());
        }
        Ok(start)
    }
}

fn read_f32s(raw: &[u8], byte_offset: usize, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let start = byte_offset + i * 4;
            f32::from_le_bytes(std::array::from_fn(|k| raw[start + k]))
        })
        .collect()
}

fn expand_channel(index: usize, canon: &[usize; HIDDEN]) -> usize {
    if index < HIDDEN {
        canon[index]
    } else {
        128 + canon[index - HIDDEN]
    }
}

/// Packs an OIHW 3x3 convolution as half OHWC with output/input channel maps.
fn pack_conv(
    blob: &mut Blob,
    raw: &[u8],
    f: Filter,
    cin: usize,
    cout: usize,
    cin_dst: usize,
    out_map: impl Fn(usize) -> usize,
    in_map: impl Fn(usize) -> usize,
    what: &str,
    float_weights: bool,
) -> Result<FilterOffsets> {
    let src_w = read_f32s(raw, f.weight, cout * cin * 9);
    let src_b = read_f32s(raw, f.bias, cout);
    let mut w = vec![0.0f32; cout * 9 * cin_dst];
    let mut b = vec![0.0f32; cout];
    for o in 0..cout {
        b[out_map(o)] = src_b[o];
        for i in 0..cin {
            for tap in 0..9 {
                w[(out_map(o) * 9 + tap) * cin_dst + in_map(i)] = src_w[(o * cin + i) * 9 + tap];
            }
        }
    }
    let weight = if float_weights {
        blob.push_f32s(&w)
    } else {
        blob.push_halves(&w, what)?
    };
    let bias = blob.push_f32s(&b);
    Ok(FilterOffsets { weight, bias })
}

fn pack_weights(
    net: &Network,
    raw: &[u8],
    fp16: bool,
    fp32: bool,
) -> Result<(Vec<u8>, WeightLayout)> {
    let mut blob = Blob::new();
    let id = |c: usize| c;
    let first = pack_conv(
        &mut blob, raw, net.first, 3, CHANNELS, RGB_LANES, id, id, "weights", fp32,
    )?;
    let mut blocks = Vec::with_capacity(BLOCKS);
    for (index, source) in net.body.iter().enumerate() {
        let canon = block_canon(index);
        let norm_scale = blob.push_f32s(&read_f32s(raw, source.norm.scale, CHANNELS));
        let norm_offset = blob.push_f32s(&read_f32s(raw, source.norm.offset, CHANNELS));
        let expand = pack_conv(
            &mut blob,
            raw,
            source.expand,
            CHANNELS,
            2 * HIDDEN,
            CHANNELS,
            |o| expand_channel(o, &canon),
            id,
            "weights",
            fp32,
        )?;
        let pre_scale = blob.push_f32s(&read_f32s(raw, source.fft.pre.scale, 2 * FOURIER));
        let pre_offset = blob.push_f32s(&read_f32s(raw, source.fft.pre.offset, 2 * FOURIER));
        let position_w =
            blob.push_f32s(&read_f32s(raw, source.fft.position.weight, 2 * FOURIER * 9));
        let position_b = blob.push_f32s(&read_f32s(raw, source.fft.position.bias, 2 * FOURIER));
        let freq = 2 * FOURIER;
        let src_w = read_f32s(raw, source.fft.project.weight, freq * freq);
        let src_b = read_f32s(raw, source.fft.project.bias, freq);
        let mut freq_w = vec![0.0f32; FREQ_LANES * FREQ_LANES];
        let mut freq_b = vec![0.0f32; FREQ_LANES];
        for oc in 0..freq {
            freq_b[oc] = src_b[oc];
            for ic in 0..freq {
                freq_w[oc * FREQ_LANES + ic] = src_w[oc * freq + ic];
            }
        }
        let (project_freq_w, project_freq_b) = if fp16 {
            let w = blob.push_halves(&freq_w, "weights")?;
            let b = blob.push_f32s(&freq_b);
            (w, b)
        } else {
            let w = blob.push_f32s(&freq_w);
            let b = blob.push_f32s(&freq_b);
            (w, b)
        };
        let post_scale = blob.push_f32s(&read_f32s(raw, source.fft.post.scale, FOURIER));
        let post_offset = blob.push_f32s(&read_f32s(raw, source.fft.post.offset, FOURIER));
        let mut bands_w = [0usize; 3];
        let mut bands_b = [0usize; 3];
        for kind in 0..3 {
            let taps = if kind == 0 { 9 } else { 11 };
            bands_w[kind] = blob.push_f32s(&read_f32s(raw, source.bands[kind].weight, BAND * taps));
            bands_b[kind] = blob.push_f32s(&read_f32s(raw, source.bands[kind].bias, BAND));
        }
        let project = pack_conv(
            &mut blob,
            raw,
            source.project,
            HIDDEN,
            CHANNELS,
            HIDDEN,
            id,
            |i| canon[i],
            "weights",
            fp32,
        )?;
        let gamma = blob.push_f32s(&read_f32s(raw, source.gamma, CHANNELS));
        blocks.push(BlockOffsets {
            norm_scale,
            norm_offset,
            expand_w: expand.weight,
            expand_b: expand.bias,
            pre_scale,
            pre_offset,
            position_w,
            position_b,
            project_freq_w,
            project_freq_b,
            post_scale,
            post_offset,
            bands_w,
            bands_b,
            project_w: project.weight,
            project_b: project.bias,
            gamma,
        });
    }
    let tail_expand = pack_conv(
        &mut blob,
        raw,
        net.tail_expand,
        CHANNELS,
        2 * CHANNELS,
        CHANNELS,
        id,
        id,
        "weights",
        fp32,
    )?;
    let tail_project = pack_conv(
        &mut blob,
        raw,
        net.tail_project,
        2 * CHANNELS,
        CHANNELS,
        2 * CHANNELS,
        id,
        id,
        "weights",
        fp32,
    )?;
    let last = pack_conv(
        &mut blob,
        raw,
        net.last,
        CHANNELS,
        3 * (SCALE as usize) * (SCALE as usize),
        CHANNELS,
        id,
        id,
        "weights",
        fp32,
    )?;
    let layout = WeightLayout {
        first_w: first.weight,
        first_b: first.bias,
        blocks,
        tail_expand_w: tail_expand.weight,
        tail_expand_b: tail_expand.bias,
        tail_project_w: tail_project.weight,
        tail_project_b: tail_project.bias,
        last_w: last.weight,
        last_b: last.bias,
    };
    Ok((blob.bytes, layout))
}

#[derive(Clone, Copy, Default)]
struct ArenaLayout {
    initial: usize,
    state: usize,
    norm: usize,
    projected: usize,
    gated: usize,
    branch_val: usize,
    spectrum: usize,
    fft_buf: usize,
    freq_stride: usize,
    bytes: usize,
}

fn arena_layout(shape: Gfisrv2Shape, fp16: bool, fused: bool, fp32: bool) -> ArenaLayout {
    let n = shape.batch();
    let h = shape.height();
    let w = shape.width();
    let pixels = n * h * w;
    let bins = h * (w / 2 + 1);
    let elem = if fp32 {
        4
    } else if fp16 {
        2
    } else {
        4
    };
    let state_elem = if fp32 { 4 } else { elem };
    let fft_bytes = pixels * FOURIER * 4;
    let freq_elem = if fp16 && !fp32 { 2 } else { 4 };
    let freq_bytes = n * bins * FREQ_LANES * freq_elem;
    let freq_stride = freq_bytes.div_ceil(256) * 256;
    let mut end = 0usize;
    let mut take = |size: usize| -> usize {
        let offset = end.next_multiple_of(256);
        end = offset + size;
        offset
    };
    let initial = take(pixels * CHANNELS * state_elem);
    let state = take(pixels * CHANNELS * state_elem);
    let norm = if fp32 {
        take(pixels * CHANNELS * 4)
    } else {
        take(pixels * CHANNELS * 2)
    };
    let projected = if fused {
        0
    } else if fp32 {
        take(pixels * 2 * HIDDEN * 4)
    } else {
        take(pixels * 2 * HIDDEN * 2)
    };
    let gated = if fp32 {
        take(pixels * HIDDEN * 4)
    } else {
        take(pixels * HIDDEN * 2)
    };
    let branch_val = if fp32 {
        take(pixels * 3 * 8 * 4)
    } else {
        take(pixels * 3 * 8 * 2)
    };
    let spectrum = take(n * bins * 2 * FOURIER * 4);
    let fft_buf = take(fft_bytes.max(freq_stride + freq_bytes));
    ArenaLayout {
        initial,
        state,
        norm,
        projected,
        gated,
        branch_val,
        spectrum,
        fft_buf,
        freq_stride,
        bytes: end.max(256),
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
            return Err(InferError::InvalidArgument(
                "zero GFISRv2 launch grid".into(),
            ));
        }
        let kernel = if let Some(&kernel) = self.kernels.get(name) {
            kernel
        } else {
            let symbol = CString::new(name).expect("GFISRv2 kernel symbol");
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

    fn push_r2c(&mut self, input: *mut c_void, output: *mut c_void) {
        self.ops.push(Op::R2C { input, output });
    }

    fn push_c2r(&mut self, input: *mut c_void, output: *mut c_void) {
        self.ops.push(Op::C2R { input, output });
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

fn push_conv<'m>(
    list: &mut Launches<'m>,
    weights: *mut c_void,
    out: *mut c_void,
    input: *mut c_void,
    weight_offset: usize,
    shape: Gfisrv2Shape,
    cin: i32,
    cout: i32,
) -> Result<()> {
    let sites = shape.batch() * shape.pixels();
    let weight = weights.wrapping_byte_add(weight_offset);
    if list.no_matmul {
        let tx = (shape.w as usize).div_ceil(16);
        let use_w64 = cout % 64 == 0;
        let use_n16 = !use_w64 && cout % 32 != 0 && cout % 16 == 0;
        let ty = (shape.h as usize).div_ceil(if use_n16 { 16 } else { 8 });
        let name = if use_w64 {
            "gfisrv2_conv3_w"
        } else if use_n16 {
            "gfisrv2_conv3_n16"
        } else {
            "gfisrv2_conv3"
        };
        let blocks = if use_w64 {
            cdiv(cout as usize, 64)
        } else if use_n16 {
            cdiv(cout as usize, 16)
        } else {
            cdiv(cout as usize, 32)
        };
        list.push_kernel(
            name,
            [(tx * ty) as u32, blocks, shape.n as u32],
            256,
            vec![
                out.into(),
                input.into(),
                weight.into(),
                shape.h.into(),
                shape.w.into(),
                cin.into(),
                cout.into(),
                shape.n.into(),
            ],
        )
    } else {
        let tiles = conv_tiles(cout);
        let name = format!("gfisrv2_conv3_h_{tiles}");
        list.push_kernel(
            &name,
            [cdiv(sites, 64), cdiv(cout as usize, 16 * tiles), 1],
            128,
            vec![
                out.into(),
                input.into(),
                weight.into(),
                shape.h.into(),
                shape.w.into(),
                cin.into(),
                cout.into(),
                shape.n.into(),
            ],
        )
    }
}

fn push_conv_f32<'m>(
    list: &mut Launches<'m>,
    weights: *mut c_void,
    out: *mut c_void,
    out_stride: i32,
    input: *mut c_void,
    in_stride: i32,
    weight_offset: usize,
    bias_offset: usize,
    shape: Gfisrv2Shape,
    cin: i32,
    cout: i32,
) -> Result<()> {
    let sites = shape.batch() * shape.pixels();
    list.push_kernel(
        "pgrt_f32_conv_nhwc",
        [cdiv(sites, 64), ((cout + 31) / 32).max(1) as u32, 1],
        256,
        vec![
            out.into(),
            input.into(),
            weights.wrapping_byte_add(weight_offset).into(),
            weights.wrapping_byte_add(bias_offset).into(),
            shape.n.into(),
            shape.h.into(),
            shape.w.into(),
            cin.into(),
            cout.into(),
            3i32.into(),
            3i32.into(),
            1i32.into(),
            in_stride.into(),
            0i32.into(),
            out_stride.into(),
            0i32.into(),
            0i32.into(),
        ],
    )
}

fn build_launches_fp32<'m>(
    module: &'m Module,
    packed: &WeightLayout,
    weights: *mut c_void,
    arena: &DeviceBuffer,
    layout: &ArenaLayout,
    input: *mut c_void,
    output: *mut c_void,
    shape: Gfisrv2Shape,
) -> Result<Launches<'m>> {
    let mut list = Launches::new(module);
    let h = shape.h;
    let w = shape.w;
    let pixels_per_image = shape.pixels_i32();
    let total_pixels = shape.area_i32();
    let w_freq = w / 2 + 1;
    let bins = h * w_freq;
    let batch = shape.batch();
    let fft_scale = (1.0f64 / (shape.pixels() as f64).sqrt()) as f32;
    let bin_tiles_32 = (bins + 31) / 32;
    let bin_tiles_64 = (bins + 63) / 64;
    let wptr = |offset: usize| -> *mut c_void { weights.wrapping_byte_add(offset) };
    let ap = |offset: usize| -> *mut c_void { arena.at(offset) };
    let initial = ap(layout.initial);
    let state = ap(layout.state);
    let norm = ap(layout.norm);
    let projected = ap(layout.projected);
    let gated = ap(layout.gated);
    let branch_val = ap(layout.branch_val);
    let spectrum = ap(layout.spectrum);
    let fft_buf = ap(layout.fft_buf);
    let freq_a = fft_buf;
    let freq_b = fft_buf.wrapping_byte_add(layout.freq_stride);

    list.push_kernel(
        "gfisrv2_f32_pack_rgb",
        grid_x(total_pixels as usize, 256),
        256,
        vec![
            gated.into(),
            input.into(),
            h.into(),
            w.into(),
            total_pixels.into(),
        ],
    )?;
    push_conv_f32(
        &mut list,
        weights,
        norm,
        CHANNELS as i32,
        gated,
        RGB_LANES as i32,
        packed.first_w,
        packed.first_b,
        shape,
        RGB_LANES as i32,
        CHANNELS as i32,
    )?;
    let b0 = packed.blocks[0];
    list.push_kernel(
        "gfisrv2_f32_input_bias_rms",
        grid_x(total_pixels as usize, 256),
        256,
        vec![
            state.into(),
            initial.into(),
            norm.into(),
            wptr(b0.norm_scale).into(),
            wptr(b0.norm_offset).into(),
            total_pixels.into(),
        ],
    )?;
    for i in 0..BLOCKS {
        let block = packed.blocks[i];
        push_conv_f32(
            &mut list,
            weights,
            projected,
            (2 * HIDDEN) as i32,
            norm,
            CHANNELS as i32,
            block.expand_w,
            block.expand_b,
            shape,
            CHANNELS as i32,
            (2 * HIDDEN) as i32,
        )?;
        list.push_kernel(
            "gfisrv2_f32_expand_split",
            grid_x(total_pixels as usize, 256),
            256,
            vec![
                gated.into(),
                fft_buf.into(),
                branch_val.into(),
                projected.into(),
                pixels_per_image.into(),
                total_pixels.into(),
            ],
        )?;
        list.push_kernel(
            "gfisrv2_f32_branch_dw",
            grid_x(total_pixels as usize, 256),
            256,
            vec![
                gated.into(),
                branch_val.into(),
                wptr(block.bands_w[0]).into(),
                wptr(block.bands_b[0]).into(),
                wptr(block.bands_w[1]).into(),
                wptr(block.bands_b[1]).into(),
                wptr(block.bands_w[2]).into(),
                wptr(block.bands_b[2]).into(),
                h.into(),
                w.into(),
                total_pixels.into(),
            ],
        )?;
        list.push_r2c(fft_buf, spectrum);
        list.push_kernel(
            "gfisrv2_pack_rms_fft_f32",
            [(batch * bin_tiles_32 as usize) as u32, 1, 1],
            256,
            vec![
                freq_a.into(),
                spectrum.into(),
                wptr(block.pre_scale).into(),
                wptr(block.pre_offset).into(),
                bins.into(),
                bin_tiles_32.into(),
                fft_scale.into(),
            ],
        )?;
        let dw_tx = (w_freq as usize).div_ceil(8);
        let dw_ty = (h as usize).div_ceil(8);
        list.push_kernel(
            "gfisrv2_spectral_dw_f32",
            [(batch * dw_tx * dw_ty) as u32, 1, 1],
            256,
            vec![
                freq_b.into(),
                freq_a.into(),
                wptr(block.position_w).into(),
                wptr(block.position_b).into(),
                h.into(),
                w_freq.into(),
                (dw_tx as i32).into(),
                (dw_ty as i32).into(),
            ],
        )?;
        list.push_kernel(
            "gfisrv2_spectral_proj_unpack_f32",
            [(batch * bin_tiles_64 as usize) as u32, 1, 1],
            128,
            vec![
                spectrum.into(),
                freq_b.into(),
                wptr(block.project_freq_w).into(),
                wptr(block.project_freq_b).into(),
                bins.into(),
                bin_tiles_64.into(),
            ],
        )?;
        list.push_c2r(spectrum, fft_buf);
        list.push_kernel(
            "gfisrv2_f32_scale_post_rms_gate",
            grid_x(total_pixels as usize, 256),
            256,
            vec![
                gated.into(),
                fft_buf.into(),
                wptr(block.post_scale).into(),
                wptr(block.post_offset).into(),
                pixels_per_image.into(),
                total_pixels.into(),
                fft_scale.into(),
            ],
        )?;
        push_conv_f32(
            &mut list,
            weights,
            projected,
            CHANNELS as i32,
            gated,
            HIDDEN as i32,
            block.project_w,
            block.project_b,
            shape,
            HIDDEN as i32,
            CHANNELS as i32,
        )?;
        let (next_scale, next_offset, do_norm) = if i + 1 < BLOCKS {
            let next = packed.blocks[i + 1];
            (wptr(next.norm_scale), wptr(next.norm_offset), 1i32)
        } else {
            (ptr::null_mut(), ptr::null_mut(), 0i32)
        };
        list.push_kernel(
            "gfisrv2_f32_residual_rms",
            grid_x(total_pixels as usize, 256),
            256,
            vec![
                state.into(),
                norm.into(),
                projected.into(),
                wptr(block.gamma).into(),
                next_scale.into(),
                next_offset.into(),
                total_pixels.into(),
                do_norm.into(),
            ],
        )?;
    }
    push_conv_f32(
        &mut list,
        weights,
        gated,
        (2 * CHANNELS) as i32,
        state,
        CHANNELS as i32,
        packed.tail_expand_w,
        packed.tail_expand_b,
        shape,
        CHANNELS as i32,
        (2 * CHANNELS) as i32,
    )?;
    let tail_vec = total_pixels as usize * 96;
    list.push_kernel(
        "gfisrv2_f32_silu_inplace",
        grid_x(tail_vec, 256),
        256,
        vec![gated.into(), (tail_vec as i32).into()],
    )?;
    push_conv_f32(
        &mut list,
        weights,
        norm,
        CHANNELS as i32,
        gated,
        (2 * CHANNELS) as i32,
        packed.tail_project_w,
        packed.tail_project_b,
        shape,
        (2 * CHANNELS) as i32,
        CHANNELS as i32,
    )?;
    let tail_add_count = total_pixels as usize * CHANNELS;
    list.push_kernel(
        "gfisrv2_f32_tail_add",
        grid_x(tail_add_count, 256),
        256,
        vec![
            gated.into(),
            norm.into(),
            initial.into(),
            (tail_add_count as i32).into(),
        ],
    )?;
    push_conv_f32(
        &mut list,
        weights,
        norm,
        CHANNELS as i32,
        gated,
        CHANNELS as i32,
        packed.last_w,
        packed.last_b,
        shape,
        CHANNELS as i32,
        (3 * SCALE as usize * SCALE as usize) as i32,
    )?;
    let total_out = batch * 3 * (SCALE as usize) * (SCALE as usize) * shape.pixels();
    list.push_kernel(
        "gfisrv2_f32_shuffle_rgb",
        grid_x(total_out, 256),
        256,
        vec![
            output.into(),
            norm.into(),
            h.into(),
            w.into(),
            (total_out as i32).into(),
        ],
    )?;
    Ok(list)
}

#[allow(clippy::too_many_arguments)]
fn build_launches<'m>(
    module: &'m Module,
    packed: &WeightLayout,
    weights: *mut c_void,
    arena: &DeviceBuffer,
    layout: &ArenaLayout,
    input: *mut c_void,
    output: *mut c_void,
    shape: Gfisrv2Shape,
    fp16: bool,
    fp32: bool,
) -> Result<Launches<'m>> {
    if fp32 {
        return build_launches_fp32(module, packed, weights, arena, layout, input, output, shape);
    }
    let mut list = Launches::new(module);
    let n = shape.n;
    let h = shape.h;
    let w = shape.w;
    let pixels_per_image = shape.pixels_i32();
    let total_pixels = shape.area_i32();
    let w_freq = w / 2 + 1;
    let bins = h * w_freq;
    let batch = shape.batch();
    let fp16i = i32::from(fp16);
    let fft_scale = (1.0f64 / (shape.pixels() as f64).sqrt()) as f32;
    let bin_tiles_32 = (bins + 31) / 32;
    let bin_tiles_64 = (bins + 63) / 64;
    let pix_tiles = (pixels_per_image + 31) / 32;
    let tile16_x = (w + 15) / 16;
    let tile16_y = (h + 15) / 16;

    let wptr = |offset: usize| -> *mut c_void { weights.wrapping_byte_add(offset) };
    let ap = |offset: usize| -> *mut c_void { arena.at(offset) };
    let initial = ap(layout.initial);
    let state = ap(layout.state);
    let norm = ap(layout.norm);
    let projected = ap(layout.projected);
    let gated = ap(layout.gated);
    let branch_val = ap(layout.branch_val);
    let spectrum = ap(layout.spectrum);
    let fft_buf = ap(layout.fft_buf);
    let freq_a = fft_buf;
    let freq_b = fft_buf.wrapping_byte_add(layout.freq_stride);

    list.push_kernel(
        "gfisrv2_pack_rgb",
        grid_x(total_pixels as usize, 256),
        256,
        vec![
            gated.into(),
            input.into(),
            h.into(),
            w.into(),
            total_pixels.into(),
            fp16i.into(),
        ],
    )?;

    push_conv(
        &mut list,
        weights,
        norm,
        gated,
        packed.first_w,
        shape,
        RGB_LANES as i32,
        CHANNELS as i32,
    )?;
    let b0 = packed.blocks[0];
    list.push_kernel(
        "gfisrv2_input_bias_rms",
        grid_x(total_pixels as usize * 8, 256),
        256,
        vec![
            state.into(),
            initial.into(),
            norm.into(),
            norm.into(),
            wptr(packed.first_b).into(),
            wptr(b0.norm_scale).into(),
            wptr(b0.norm_offset).into(),
            total_pixels.into(),
            fp16i.into(),
        ],
    )?;

    for i in 0..BLOCKS {
        let block = packed.blocks[i];
        if list.no_matmul {
            push_conv(
                &mut list,
                weights,
                projected,
                norm,
                block.expand_w,
                shape,
                CHANNELS as i32,
                (2 * HIDDEN) as i32,
            )?;
            list.push_kernel(
                "gfisrv2_expand_split",
                grid_x(total_pixels as usize * 16, 256),
                256,
                vec![
                    gated.into(),
                    fft_buf.into(),
                    branch_val.into(),
                    projected.into(),
                    wptr(block.expand_b).into(),
                    pixels_per_image.into(),
                    total_pixels.into(),
                ],
            )?;
        } else {
            list.push_kernel(
                "gfisrv2_expand3_h",
                [cdiv(batch * shape.pixels(), 64), 2, 1],
                128,
                vec![
                    gated.into(),
                    fft_buf.into(),
                    branch_val.into(),
                    norm.into(),
                    wptr(block.expand_w).into(),
                    wptr(block.expand_b).into(),
                    h.into(),
                    w.into(),
                    pixels_per_image.into(),
                    total_pixels.into(),
                ],
            )?;
        }
        list.push_kernel(
            "gfisrv2_branch_dw",
            [cdiv(batch * tile16_x as usize * tile16_y as usize, 1), 1, 1],
            256,
            vec![
                gated.into(),
                branch_val.into(),
                wptr(block.bands_w[0]).into(),
                wptr(block.bands_b[0]).into(),
                wptr(block.bands_w[1]).into(),
                wptr(block.bands_b[1]).into(),
                wptr(block.bands_w[2]).into(),
                wptr(block.bands_b[2]).into(),
                h.into(),
                w.into(),
                total_pixels.into(),
                tile16_x.into(),
                tile16_y.into(),
            ],
        )?;
        list.push_r2c(fft_buf, spectrum);
        list.push_kernel(
            if fp16 {
                "gfisrv2_pack_rms_fft_f16"
            } else {
                "gfisrv2_pack_rms_fft_f32"
            },
            [cdiv(batch * bin_tiles_32 as usize, 1), 1, 1],
            256,
            vec![
                freq_a.into(),
                spectrum.into(),
                wptr(block.pre_scale).into(),
                wptr(block.pre_offset).into(),
                bins.into(),
                bin_tiles_32.into(),
                fft_scale.into(),
            ],
        )?;
        let dw_tx = (w_freq as usize).div_ceil(8);
        let dw_ty = (h as usize).div_ceil(8);
        list.push_kernel(
            if fp16 {
                "gfisrv2_spectral_dw_f16"
            } else {
                "gfisrv2_spectral_dw_f32"
            },
            [(batch * dw_tx * dw_ty) as u32, 1, 1],
            256,
            vec![
                freq_b.into(),
                freq_a.into(),
                wptr(block.position_w).into(),
                wptr(block.position_b).into(),
                h.into(),
                w_freq.into(),
                (dw_tx as i32).into(),
                (dw_ty as i32).into(),
            ],
        )?;
        if fp16 {
            let grid = if list.no_matmul {
                grid_x(batch * bins as usize * FOURIER, 256)
            } else {
                [cdiv(batch * bin_tiles_64 as usize, 1), 1, 1]
            };
            let threads = if list.no_matmul { 256 } else { 128 };
            list.push_kernel(
                "gfisrv2_spectral_proj_unpack_f16",
                grid,
                threads,
                vec![
                    spectrum.into(),
                    freq_b.into(),
                    wptr(block.project_freq_w).into(),
                    wptr(block.project_freq_b).into(),
                    bins.into(),
                    bin_tiles_64.into(),
                    n.into(),
                ],
            )?;
        } else {
            list.push_kernel(
                "gfisrv2_spectral_proj_unpack_f32",
                [cdiv(batch * bin_tiles_64 as usize, 1), 1, 1],
                128,
                vec![
                    spectrum.into(),
                    freq_b.into(),
                    wptr(block.project_freq_w).into(),
                    wptr(block.project_freq_b).into(),
                    bins.into(),
                    bin_tiles_64.into(),
                ],
            )?;
        }
        list.push_c2r(spectrum, fft_buf);
        list.push_kernel(
            "gfisrv2_scale_post_rms_gate",
            [cdiv(batch * pix_tiles as usize, 1), 1, 1],
            256,
            vec![
                gated.into(),
                fft_buf.into(),
                wptr(block.post_scale).into(),
                wptr(block.post_offset).into(),
                pixels_per_image.into(),
                pix_tiles.into(),
                fft_scale.into(),
            ],
        )?;
        let (next_scale, next_offset, do_norm, write_half) = if i + 1 < BLOCKS {
            let next = packed.blocks[i + 1];
            (wptr(next.norm_scale), wptr(next.norm_offset), 1i32, 0i32)
        } else {
            (ptr::null_mut(), ptr::null_mut(), 0i32, i32::from(!fp16))
        };
        if list.no_matmul {
            push_conv(
                &mut list,
                weights,
                projected,
                gated,
                block.project_w,
                shape,
                HIDDEN as i32,
                CHANNELS as i32,
            )?;
            list.push_kernel(
                "gfisrv2_residual_rms",
                grid_x(total_pixels as usize * 8, 256),
                256,
                vec![
                    state.into(),
                    norm.into(),
                    projected.into(),
                    wptr(block.project_b).into(),
                    wptr(block.gamma).into(),
                    next_scale.into(),
                    next_offset.into(),
                    total_pixels.into(),
                    fp16i.into(),
                    do_norm.into(),
                    write_half.into(),
                ],
            )?;
        } else {
            list.push_kernel(
                "gfisrv2_project3_h",
                [cdiv(total_pixels as usize, 64), 1, 1],
                128,
                vec![
                    state.into(),
                    norm.into(),
                    gated.into(),
                    wptr(block.project_w).into(),
                    wptr(block.project_b).into(),
                    wptr(block.gamma).into(),
                    next_scale.into(),
                    next_offset.into(),
                    h.into(),
                    w.into(),
                    n.into(),
                    fp16i.into(),
                    do_norm.into(),
                    write_half.into(),
                ],
            )?;
        }
    }

    let tail_input = if fp16 { state } else { norm };
    push_conv(
        &mut list,
        weights,
        gated,
        tail_input,
        packed.tail_expand_w,
        shape,
        CHANNELS as i32,
        (2 * CHANNELS) as i32,
    )?;
    list.push_kernel(
        "gfisrv2_bias_silu_96",
        grid_x(total_pixels as usize * 12, 256),
        256,
        vec![
            gated.into(),
            wptr(packed.tail_expand_b).into(),
            (total_pixels * 12).into(),
        ],
    )?;
    push_conv(
        &mut list,
        weights,
        norm,
        gated,
        packed.tail_project_w,
        shape,
        (2 * CHANNELS) as i32,
        CHANNELS as i32,
    )?;
    list.push_kernel(
        "gfisrv2_tail_add",
        grid_x(total_pixels as usize * 6, 256),
        256,
        vec![
            gated.into(),
            norm.into(),
            wptr(packed.tail_project_b).into(),
            initial.into(),
            (total_pixels * 6).into(),
            fp16i.into(),
        ],
    )?;
    push_conv(
        &mut list,
        weights,
        norm,
        gated,
        packed.last_w,
        shape,
        CHANNELS as i32,
        (3 * SCALE as usize * SCALE as usize) as i32,
    )?;
    let total_out = batch * 3 * (SCALE as usize) * (SCALE as usize) * shape.pixels();
    list.push_kernel(
        "gfisrv2_bias_shuffle_rgb",
        grid_x(total_out, 256),
        256,
        vec![
            output.into(),
            norm.into(),
            wptr(packed.last_b).into(),
            h.into(),
            w.into(),
            (total_out as i32).into(),
            fp16i.into(),
        ],
    )?;
    Ok(list)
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

    fn capture(session: &mut Gfisrv2HipSession, shape: Gfisrv2Shape) -> Result<Self> {
        let device = session.device;
        let fp16 = session.fp16;
        let elem = if fp16 { 2 } else { 4 };
        let pixels = shape.batch() * shape.pixels();
        let in_bytes = pixels * 3 * elem;
        let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
        let input = DeviceBuffer::new(device, in_bytes.max(1)).map_err(hip_error)?;
        let output = DeviceBuffer::new(device, out_bytes.max(1)).map_err(hip_error)?;
        let host_input = PinnedBuffer::new(device, in_bytes.max(1)).map_err(hip_error)?;
        let host_output = PinnedBuffer::new(device, out_bytes.max(1)).map_err(hip_error)?;
        let layout = arena_layout(
            shape,
            fp16,
            !session.module.no_matmul() && !session.fp32,
            session.fp32,
        );
        let arena = DeviceBuffer::new(device, layout.bytes).map_err(hip_error)?;
        let batch = shape.n * FOURIER as i32;
        let (r2c, r2c_bytes) =
            FftPlan::make_2d([shape.h, shape.w], R2C, batch).map_err(hip_error)?;
        let (c2r, c2r_bytes) =
            FftPlan::make_2d([shape.h, shape.w], C2R, batch).map_err(hip_error)?;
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
        let input_ptr = input.as_ptr();
        let output_ptr = output.as_ptr();
        let weights_ptr = session.weights.as_ptr();
        let mut list = build_launches(
            &session.module,
            &session.packed,
            weights_ptr,
            &arena,
            &layout,
            input_ptr,
            output_ptr,
            shape,
            fp16,
            session.fp32,
        )?;
        let graph = session
            .stream
            .capture(|stream| list.enqueue(stream, [&r2c, &c2r]))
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

struct Gfisrv2HipSession {
    plans: VecDeque<(Shape, Gfisrv2Shape, HipPlan, [u64; 4])>,
    page_memory: PageMemory,
    stream: Stream,
    weights: DeviceBuffer,
    weight_bytes: usize,
    packed: WeightLayout,
    module: Module,
    device: Device,
    fp16: bool,
    fp32: bool,
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    if package.family != ModelFamily::GFISRv2 || package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported GFISRv2 model payload version".into(),
        ));
    }
    if !matches!(
        options.precision,
        Precision::Fp16 | Precision::Mixed | Precision::Fp32
    ) {
        return Err(InferError::InvalidArgument(
            "GFISRv2 HIP requires FP16, mixed, or FP32 precision".into(),
        ));
    }
    if let Some(name) = options.kernel_options.keys().next() {
        return Err(InferError::InvalidArgument(format!(
            "Invalid GFISRv2 HIP kernel option: {name}"
        )));
    }
    let mut arch = BinaryReader::new(package.section(1));
    for expected in CONFIGURATION {
        if arch.read_u32()? != expected {
            return Err(InferError::InvalidArgument(
                "Unsupported GFISRv2 architecture".into(),
            ));
        }
    }
    let net = Network::host();
    if !arch.is_empty()
        || !package.section(2).is_empty()
        || package.section(4).len() != 32
        || package.section(3).len() != net.bytes
    {
        return Err(InferError::InvalidArgument(
            "Invalid GFISRv2 metadata or weights".into(),
        ));
    }
    let fp16 = options.precision == Precision::Fp16;
    let fp32 = options.precision == Precision::Fp32;
    let (blob, packed) = pack_weights(&net, package.section(3), fp16, fp32)?;
    let weight_bytes = blob.len();
    let device = Device::open(options.device_id).map_err(hip_error)?;
    let module = Module::gfisrv2(device).map_err(hip_error)?;
    let mut weights = DeviceBuffer::new(device, weight_bytes.max(1)).map_err(hip_error)?;
    weights.upload(&blob).map_err(hip_error)?;
    let stream = Stream::new(device).map_err(hip_error)?;
    Ok(Box::new(Gfisrv2HipSession {
        plans: VecDeque::new(),
        page_memory: PageMemory::default(),
        stream,
        weights,
        weight_bytes,
        packed,
        module,
        device,
        fp16,
        fp32,
    }))
}

impl Gfisrv2HipSession {
    fn prepare(&mut self, shape: Shape) -> Result<Gfisrv2Shape> {
        let requested = checked_shape(shape)?;
        if let Some(index) = self.plans.iter().position(|entry| entry.0 == shape) {
            let entry = self.plans.remove(index).expect("cached plan index");
            self.plans.push_front(entry);
            return Ok(requested);
        }
        self.stream.synchronize().map_err(hip_error)?;
        if self.plans.len() == 4 {
            self.plans.pop_back();
        }
        let plan = HipPlan::capture(self, requested)?;
        let elem = if self.fp16 { 2 } else { 4 };
        let pixels = requested.batch() * requested.pixels();
        let io = (pixels * 3 * elem * (1 + (SCALE as usize) * (SCALE as usize))) as u64;
        let layout = arena_layout(
            requested,
            self.fp16,
            !self.module.no_matmul() && !self.fp32,
            self.fp32,
        );
        let buffers = [
            self.weight_bytes as u64,
            layout.bytes as u64,
            plan.fft_bytes as u64,
            io,
        ];
        self.plans.push_front((shape, requested, plan, buffers));
        Ok(requested)
    }
}

impl Drop for Gfisrv2HipSession {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

impl HipTilerSession for Gfisrv2HipSession {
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
        let plan = &mut self.plans.front_mut().expect("prepared GFISRv2 HIP plan").2;
        (plan.input_ptr(), plan.output_ptr())
    }

    fn page_enqueue(&mut self) -> Result<()> {
        let stream = &self.stream;
        let plan = &mut self.plans.front_mut().expect("prepared GFISRv2 HIP plan").2;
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
        DeviceBuffer::new(self.device, bytes.max(1)).map_err(hip_error)
    }

    fn take_page_host(&mut self, bytes: usize) -> Result<PinnedBuffer> {
        if let Some(host) = self.page_memory.host.take()
            && host.capacity() >= bytes
        {
            return Ok(host);
        }
        PinnedBuffer::new(self.device, bytes.max(1)).map_err(hip_error)
    }

    fn restore_page_memory(&mut self, memory: PageMemory) {
        self.page_memory = memory;
    }
}

impl KernelSession for Gfisrv2HipSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "gfisrv2",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints::default()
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
        let concrete = checked_shape(shape)?;
        let elem = if self.fp16 { 2 } else { 4 };
        let mut io = self.tensors();
        io.input.shape = shape;
        io.input.bytes = concrete.rgb_bytes(elem);
        io.output.shape = Shape::nchw(
            concrete.n.unsigned_abs(),
            3,
            concrete.h.unsigned_abs() * SCALE as u32,
            concrete.w.unsigned_abs() * SCALE as u32,
        );
        io.output.bytes = io.input.bytes * (SCALE as u64) * (SCALE as u64);
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let requested = checked_shape(shape)?;
        let layout = arena_layout(
            requested,
            self.fp16,
            !self.module.no_matmul() && !self.fp32,
            self.fp32,
        );
        let (free, total) = self.device.memory().map_err(hip_error)?;
        let elem = if self.fp16 { 2 } else { 4 };
        let io = if self.plans.front().is_some_and(|entry| entry.0 == shape) {
            (requested.batch()
                * requested.pixels()
                * 3
                * elem
                * (1 + (SCALE as usize) * (SCALE as usize))) as u64
        } else {
            0
        };
        let workspace = self
            .plans
            .front()
            .map_or(0, |entry| entry.2.fft_bytes as u64);
        Ok(MemoryInfo {
            buffer_bytes: [self.weight_bytes as u64, layout.bytes as u64, workspace, io],
            device_free: free as u64,
            device_total: total as u64,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        self.prepare(shape).map(|_| ())
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let requested = self.prepare(shape)?;
        let elem = if self.fp16 { 2 } else { 4 };
        let pixels = requested.batch() * requested.pixels();
        let in_bytes = pixels * 3 * elem;
        let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
        let entry = self.plans.front_mut().expect("prepared GFISRv2 HIP plan");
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
            buffer_bytes: [self.weight_bytes as u64, 0, 0, 0],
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
            "GFISRv2 NHWC FP32 (HIP)".into()
        } else if self.fp16 {
            "GFISRv2 NHWC FP16 (HIP)".into()
        } else {
            "GFISRv2 NHWC mixed precision (HIP)".into()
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
