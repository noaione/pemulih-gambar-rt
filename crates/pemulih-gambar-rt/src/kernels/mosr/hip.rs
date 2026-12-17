//! MoSR HIP adapter for the NHWC FP16/mixed non-fused path.

use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::ptr;

use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelInfo, ModelPackage, Precision, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_hip::{Device, DeviceBuffer, GraphExec, Kernel, Module, PinnedBuffer, Stream};

use super::network::{Architecture, Filter, MosrShape, Network, UpsamplerKind, parse_architecture};
use super::weights::{pack_f32_weights, pack_half_weights};
use crate::error::{InferError, Result, narrow};
use crate::kernel::KernelSession;
use crate::kernels::hip_page::{self, HipTilerSession, PageMemory};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

const RGB_LANES: usize = 8;

const fn lanes(count: usize) -> usize {
    (count + 7) & !7
}

fn hip_error(error: pemulih_gambar_hip::Error) -> InferError {
    if error.is_out_of_memory() {
        InferError::OutOfMemory(error.to_string())
    } else {
        InferError::InvalidArgument(error.to_string())
    }
}

struct Layout {
    state: usize,
    norm_out: usize,
    projected: usize,
    gated: usize,
    rgb: usize,
    upsample: usize,
    dys_off: usize,
    dys_scp: usize,
    dys_smp: usize,
    dys_end: usize,
    bytes: usize,
}

fn arena_layout(arch: Architecture, shape: MosrShape, fp32: bool) -> Layout {
    let px = shape.pixels();
    let d = arch.d();
    let hd = arch.hd();
    let s = arch.s();
    if fp32 {
        let state = 0usize;
        let norm_out = d;
        let projected = norm_out + d;
        let gated = projected + 2 * hd;
        let rgb = gated + hd;
        let body_ch = rgb + 3;
        let mut total_ch = body_ch;
        let mut upsample = 0usize;
        let mut dys_off = 0usize;
        let mut dys_scp = 0usize;
        let mut dys_smp = 0usize;
        let mut dys_end = 0usize;
        if arch.upsampler == UpsamplerKind::Dys as u32 {
            let off_ch = arch.offset_ch();
            dys_off = body_ch;
            dys_scp = dys_off + off_ch;
            dys_smp = dys_scp + off_ch;
            dys_end = dys_smp + d * s * s;
            total_ch = dys_end + 3 * s * s;
        } else {
            let up_stride = 3 * s * s * arch.gps_ensemble();
            upsample = body_ch;
            total_ch = body_ch + up_stride;
        }
        return Layout {
            state: state * px * 4,
            norm_out: norm_out * px * 4,
            projected: projected * px * 4,
            gated: gated * px * 4,
            rgb: rgb * px * 4,
            upsample: upsample * px * 4,
            dys_off: dys_off * px * 4,
            dys_scp: dys_scp * px * 4,
            dys_smp: dys_smp * px * 4,
            dys_end: dys_end * px * 4,
            bytes: (total_ch * px * 4).max(16),
        };
    }
    let proj_ch = lanes(2 * hd);
    let gated_ch = lanes(hd);
    let state_ch = d;
    let norm_out = state_ch;
    let projected = norm_out + d;
    let gated = projected + proj_ch;
    let rgb = gated + gated_ch;
    let body_ch = rgb + RGB_LANES;
    let mut total_ch = body_ch;
    let mut upsample = 0usize;
    let mut dys_off = 0usize;
    let mut dys_scp = 0usize;
    let mut dys_smp = 0usize;
    let mut dys_end = 0usize;
    if arch.upsampler == UpsamplerKind::Dys as u32 {
        let off_ch = lanes(arch.offset_ch());
        let end_ch = RGB_LANES * s * s;
        let off_region = (2 * off_ch).max(end_ch);
        dys_off = d;
        dys_scp = d + off_ch;
        dys_smp = d + off_region;
        dys_end = d;
        total_ch = total_ch.max(d + off_region + d * s * s);
    } else {
        let ens = arch.gps_ensemble();
        let up_stride = lanes(3 * s * s * ens);
        upsample = d;
        total_ch = total_ch.max(d + up_stride);
    }
    Layout {
        state: 0,
        norm_out: norm_out * px * 2,
        projected: projected * px * 2,
        gated: gated * px * 2,
        rgb: rgb * px * 2,
        upsample: upsample * px * 2,
        dys_off: dys_off * px * 2,
        dys_scp: dys_scp * px * 2,
        dys_smp: dys_smp * px * 2,
        dys_end: dys_end * px * 2,
        bytes: (total_ch * px * 2).max(16),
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

    fn capture(session: &mut MosrHipSession, requested: MosrShape) -> Result<Self> {
        let device = session.device;
        let arch = session.arch;
        let in_bytes = requested.rgb_bytes(session.fp16);
        let out_bytes = in_bytes * arch.s() * arch.s();
        let input = DeviceBuffer::new(device, in_bytes).map_err(hip_error)?;
        let output = DeviceBuffer::new(device, out_bytes).map_err(hip_error)?;
        let host_input = PinnedBuffer::new(device, in_bytes).map_err(hip_error)?;
        let host_output = PinnedBuffer::new(device, out_bytes).map_err(hip_error)?;
        let layout = arena_layout(arch, requested, session.fp32);
        let arena = session.arena.as_ref().expect("prepared MoSR HIP arena");
        let state = arena.at(layout.state);
        let norm_out = arena.at(layout.norm_out);
        let projected = arena.at(layout.projected);
        let gated = arena.at(layout.gated);
        let rgb_buf = arena.at(layout.rgb);
        let upsample_buf = arena.at(layout.upsample);
        let dys_off_buf = arena.at(layout.dys_off);
        let dys_scp_buf = arena.at(layout.dys_scp);
        let dys_smp_buf = arena.at(layout.dys_smp);
        let dys_end_buf = arena.at(layout.dys_end);
        let net = session.net.clone();
        let weights = session.weights.as_ptr();
        let no_matmul = session.module.no_matmul();
        let h = requested.h;
        let w = requested.w;
        let n = requested.n;
        let d = arch.dim;
        let hd = arch.hidden;
        let s = arch.scale;
        let k = arch.kernel_size;
        let groups = arch.dysample_groups;
        let proj_ch = lanes(2 * arch.hd()) as i32;
        let gated_ch = lanes(arch.hd()) as i32;
        let plain = (hd - d) as usize;
        let mut list = Launches::new(&session.module);

        if session.fp32 {
            let pixels = requested.pixels();
            let up_stride = 3 * s * s * arch.gps_ensemble() as i32;
            let push_conv_f32 = |list: &mut Launches,
                                 out: *mut c_void,
                                 out_stride: i32,
                                 from: *mut c_void,
                                 in_stride: i32,
                                 filter: Filter,
                                 conv_h: i32,
                                 conv_w: i32|
             -> Result<()> {
                let sites = n as usize * conv_h as usize * conv_w as usize;
                let grid = [
                    sites.div_ceil(64).max(1) as u32,
                    (filter.cout as usize).div_ceil(32).max(1) as u32,
                    1,
                ];
                let bias = if filter.bias != 0 {
                    weights.wrapping_byte_add(filter.bias)
                } else {
                    ptr::null_mut()
                };
                list.push(
                    "pgrt_f32_conv_nhwc",
                    grid,
                    256,
                    vec![
                        out.into(),
                        from.into(),
                        weights.wrapping_byte_add(filter.weight).into(),
                        bias.into(),
                        n.into(),
                        conv_h.into(),
                        conv_w.into(),
                        (filter.cin as i32).into(),
                        (filter.cout as i32).into(),
                        (filter.k as i32).into(),
                        (filter.k as i32).into(),
                        1i32.into(),
                        in_stride.into(),
                        0i32.into(),
                        out_stride.into(),
                        0i32.into(),
                        0i32.into(),
                    ],
                )
            };
            let push_elem = |list: &mut Launches,
                             name: &str,
                             count: usize,
                             grid_count: usize,
                             args: Vec<Arg>|
             -> Result<()> {
                let grid = [(grid_count.div_ceil(256)).max(1) as u32, 1, 1];
                list.push(name, grid, 256, args)
            };
            push_elem(
                &mut list,
                "mosr_pack_rgb_f32",
                pixels * 3,
                pixels * 3,
                vec![
                    rgb_buf.into(),
                    input.as_ptr().into(),
                    h.into(),
                    w.into(),
                    ((pixels * 3) as i32).into(),
                ],
            )?;
            push_conv_f32(&mut list, state, d, rgb_buf, 3, net.stem, h, w)?;
            let blocks = &net.blocks;
            if !blocks.is_empty() {
                let b0 = blocks[0];
                let nw = weights.wrapping_byte_add(b0.norm_weight);
                let nb = weights.wrapping_byte_add(b0.norm_bias);
                push_elem(
                    &mut list,
                    "mosr_bias_norm_f32",
                    pixels,
                    pixels * 32,
                    vec![
                        state.into(),
                        norm_out.into(),
                        nw.into(),
                        nb.into(),
                        d.into(),
                        (pixels as i32).into(),
                    ],
                )?;
            }
            for (idx, blk) in blocks.iter().enumerate() {
                push_conv_f32(&mut list, projected, 2 * hd, norm_out, d, blk.fc1, h, w)?;
                let dw_weight = weights.wrapping_byte_add(blk.dw.weight);
                let dw_bias = weights.wrapping_byte_add(blk.dw.bias);
                push_elem(
                    &mut list,
                    "mosr_gate_f32",
                    pixels * hd as usize,
                    pixels * hd as usize,
                    vec![
                        gated.into(),
                        projected.into(),
                        dw_weight.into(),
                        dw_bias.into(),
                        d.into(),
                        hd.into(),
                        k.into(),
                        h.into(),
                        w.into(),
                        (pixels as i32).into(),
                    ],
                )?;
                push_conv_f32(&mut list, norm_out, d, gated, hd, blk.fc2, h, w)?;
                if idx + 1 < blocks.len() {
                    let next = blocks[idx + 1];
                    let nw = weights.wrapping_byte_add(next.norm_weight);
                    let nb = weights.wrapping_byte_add(next.norm_bias);
                    push_elem(
                        &mut list,
                        "mosr_mish_residual_norm_f32",
                        pixels,
                        pixels * 32,
                        vec![
                            state.into(),
                            norm_out.into(),
                            norm_out.into(),
                            nw.into(),
                            nb.into(),
                            d.into(),
                            (pixels as i32).into(),
                        ],
                    )?;
                } else {
                    let total = pixels * d as usize;
                    push_elem(
                        &mut list,
                        "mosr_mish_residual_f32",
                        total,
                        total,
                        vec![state.into(), norm_out.into(), (total as i32).into()],
                    )?;
                }
            }
            push_conv_f32(&mut list, projected, 2 * d, state, d, net.tail0, h, w)?;
            {
                let total = pixels * (2 * d) as usize;
                push_elem(
                    &mut list,
                    "mosr_mish_inplace_f32",
                    total,
                    total,
                    vec![projected.into(), (total as i32).into()],
                )?;
            }
            push_conv_f32(&mut list, gated, d, projected, 2 * d, net.tail1, h, w)?;
            {
                let total = pixels * d as usize;
                push_elem(
                    &mut list,
                    "mosr_mish_inplace_f32",
                    total,
                    total,
                    vec![gated.into(), (total as i32).into()],
                )?;
            }
            push_conv_f32(&mut list, state, d, gated, d, net.tail2, h, w)?;
            push_conv_f32(&mut list, norm_out, d, rgb_buf, 3, net.sc0, h, w)?;
            {
                let total = pixels * d as usize;
                push_elem(
                    &mut list,
                    "mosr_mish_inplace_f32",
                    total,
                    total,
                    vec![norm_out.into(), (total as i32).into()],
                )?;
            }
            push_conv_f32(&mut list, gated, d, norm_out, d, net.sc1, h, w)?;
            {
                let total = pixels * d as usize;
                push_elem(
                    &mut list,
                    "mosr_mish_inplace_f32",
                    total,
                    total,
                    vec![gated.into(), (total as i32).into()],
                )?;
            }
            push_conv_f32(&mut list, projected, d, rgb_buf, 3, net.sc11, h, w)?;
            {
                let total = pixels * d as usize;
                push_elem(
                    &mut list,
                    "mosr_combine_f32",
                    total,
                    total,
                    vec![
                        state.into(),
                        gated.into(),
                        projected.into(),
                        (total as i32).into(),
                    ],
                )?;
            }
            if arch.upsampler == UpsamplerKind::Dys as u32 {
                let off_ch = arch.offset_ch() as i32;
                push_conv_f32(
                    &mut list,
                    dys_off_buf,
                    off_ch,
                    state,
                    d,
                    net.dys_offset,
                    h,
                    w,
                )?;
                push_conv_f32(
                    &mut list,
                    dys_scp_buf,
                    off_ch,
                    state,
                    d,
                    net.dys_scope,
                    h,
                    w,
                )?;
                let total = pixels * arch.s() as usize * arch.s() as usize * arch.groups() as usize;
                push_elem(
                    &mut list,
                    "mosr_dysample_f32",
                    total,
                    total,
                    vec![
                        dys_smp_buf.into(),
                        state.into(),
                        dys_off_buf.into(),
                        dys_scp_buf.into(),
                        d.into(),
                        groups.into(),
                        s.into(),
                        h.into(),
                        w.into(),
                        (total as i32).into(),
                    ],
                )?;
                let dh = h * s;
                let dw = w * s;
                push_conv_f32(
                    &mut list,
                    dys_end_buf,
                    3,
                    dys_smp_buf,
                    d,
                    net.dys_end,
                    dh,
                    dw,
                )?;
                let area = pixels * arch.s() as usize * arch.s() as usize / requested.n as usize;
                let total = pixels * arch.s() as usize * arch.s() as usize;
                push_elem(
                    &mut list,
                    "mosr_unpack_rgb_f32",
                    total,
                    total,
                    vec![
                        output.as_ptr().into(),
                        dys_end_buf.into(),
                        n.into(),
                        (area as i32).into(),
                        3i32.into(),
                    ],
                )?;
            } else {
                push_conv_f32(
                    &mut list,
                    upsample_buf,
                    up_stride,
                    state,
                    d,
                    net.upsample_conv,
                    h,
                    w,
                )?;
                let ens = arch.gps_ensemble();
                let total = pixels * 3 * arch.s() as usize * arch.s() as usize;
                push_elem(
                    &mut list,
                    "mosr_gps_shuffle_f32",
                    total,
                    total,
                    vec![
                        output.as_ptr().into(),
                        upsample_buf.into(),
                        s.into(),
                        h.into(),
                        w.into(),
                        (ens as i32).into(),
                        up_stride.into(),
                        (total as i32).into(),
                    ],
                )?;
            }
            let graph = session
                .stream
                .capture(|stream| list.enqueue(stream))
                .map_err(hip_error)?;
            return Ok(Self {
                graph,
                input,
                output,
                host_input,
                host_output,
                device,
            });
        }

        let push_conv = |list: &mut Launches,
                         out: *mut c_void,
                         from: *mut c_void,
                         filter: Filter,
                         conv_h: i32,
                         conv_w: i32|
         -> Result<()> {
            let ksize = filter.k;
            let taps = ksize * ksize;
            let cout = filter.cout as i32;
            let cin = filter.cin as i32;
            if no_matmul {
                let tx = (conv_w as u32).div_ceil(16);
                let ty = (conv_h as u32).div_ceil(8);
                let use_w64 = cout > 32;
                let (name, blocks) = if use_w64 {
                    ("mosr_conv_w_1", (cout as u32).div_ceil(64))
                } else {
                    ("mosr_conv_1", (cout as u32).div_ceil(32))
                };
                list.push(
                    name,
                    [tx * ty, blocks, n as u32],
                    256,
                    vec![
                        out.into(),
                        from.into(),
                        weights.wrapping_byte_add(filter.weight).into(),
                        conv_h.into(),
                        conv_w.into(),
                        n.into(),
                        cin.into(),
                        cin.into(),
                        cout.into(),
                        cout.into(),
                        0i32.into(),
                        (ksize as i32).into(),
                    ],
                )?;
                return Ok(());
            }
            let mut offset = 0usize;
            while offset < filter.cout {
                let local = (filter.cout - offset).min(64);
                let out_tiles = local.div_ceil(16);
                let use_w64 = no_matmul && local == 64;
                let name = if use_w64 {
                    format!("mosr_conv_w_{out_tiles}")
                } else {
                    format!("mosr_conv_{out_tiles}")
                };
                let weight =
                    weights.wrapping_byte_add(filter.weight + offset * taps * filter.cin * 2);
                let (grid, threads) = if no_matmul {
                    let tx = (conv_w as u32).div_ceil(16);
                    let ty = (conv_h as u32).div_ceil(8);
                    let blocks = if use_w64 {
                        1
                    } else {
                        (local as u32).div_ceil(32)
                    };
                    ([tx * ty, blocks, n as u32], 256)
                } else {
                    (
                        [
                            (conv_w as u32).div_ceil(32),
                            (conv_h as u32).div_ceil(16),
                            n as u32,
                        ],
                        512,
                    )
                };
                list.push(
                    &name,
                    grid,
                    threads,
                    vec![
                        out.into(),
                        from.into(),
                        weight.into(),
                        conv_h.into(),
                        conv_w.into(),
                        n.into(),
                        cin.into(),
                        cin.into(),
                        (local as i32).into(),
                        cout.into(),
                        (offset as i32).into(),
                        (ksize as i32).into(),
                    ],
                )?;
                offset += local;
            }
            Ok(())
        };
        let push_elem = |list: &mut Launches,
                         name: &str,
                         _count: usize,
                         grid_count: usize,
                         threads: u32,
                         args: Vec<Arg>|
         -> Result<()> {
            let grid = [(grid_count.div_ceil(threads as usize)).max(1) as u32, 1, 1];
            list.push(name, grid, threads, args)
        };

        let pack = if session.fp16 {
            "pack_rgb_nhwc_f16"
        } else {
            "pack_rgb_nhwc_f32"
        };
        let pack_count = requested.pixels() * RGB_LANES;
        push_elem(
            &mut list,
            pack,
            pack_count,
            pack_count,
            256,
            vec![
                rgb_buf.into(),
                input.as_ptr().into(),
                h.into(),
                w.into(),
                (pack_count as i32).into(),
            ],
        )?;
        push_conv(&mut list, state, rgb_buf, net.stem, h, w)?;
        let blocks = &net.blocks;
        if blocks.is_empty() {
            let pairs = (requested.pixels() * arch.d() / 2) as i32;
            let stem_bias = weights.wrapping_byte_add(net.stem.bias);
            push_elem(
                &mut list,
                "add_bias_nhwc",
                pairs as usize,
                pairs as usize,
                256,
                vec![state.into(), stem_bias.into(), d.into(), pairs.into()],
            )?;
        } else {
            let b0 = blocks[0];
            let pixels = requested.pixels() as i32;
            let stem_bias = weights.wrapping_byte_add(net.stem.bias);
            let nw = weights.wrapping_byte_add(b0.norm_weight);
            let nb = weights.wrapping_byte_add(b0.norm_bias);
            push_elem(
                &mut list,
                "bias_norm_nhwc",
                requested.pixels(),
                requested.pixels() * 32,
                256,
                vec![
                    state.into(),
                    norm_out.into(),
                    stem_bias.into(),
                    nw.into(),
                    nb.into(),
                    d.into(),
                    pixels.into(),
                ],
            )?;
        }
        let tiles_x = (w + 15) / 16;
        let tiles_y = (h + 15) / 16;
        for (idx, blk) in blocks.iter().enumerate() {
            push_conv(&mut list, projected, norm_out, blk.fc1, h, w)?;
            let fc1_bias = weights.wrapping_byte_add(blk.fc1.bias);
            if plain > 0 {
                let use_vec8 =
                    plain % 8 == 0 && proj_ch % 8 == 0 && gated_ch % 8 == 0 && gated_ch == hd;
                let (name, count) = if use_vec8 {
                    ("plain_gate_nhwc_vec8", requested.pixels() * (plain / 8))
                } else {
                    ("plain_gate_nhwc", requested.pixels() * plain)
                };
                push_elem(
                    &mut list,
                    name,
                    count,
                    count,
                    256,
                    vec![
                        gated.into(),
                        projected.into(),
                        fc1_bias.into(),
                        d.into(),
                        hd.into(),
                        proj_ch.into(),
                        gated_ch.into(),
                        (count as i32).into(),
                    ],
                )?;
            }
            let dw_weight = weights.wrapping_byte_add(blk.dw.weight);
            let dw_bias = weights.wrapping_byte_add(blk.dw.bias);
            let use_dw_8ch = arch.d() % 8 == 0
                && (2 * arch.hd() - arch.d()) % 8 == 0
                && (arch.hd() - arch.d()) % 8 == 0
                && proj_ch % 8 == 0
                && gated_ch % 8 == 0
                && (k == 7 || k == 17);
            if use_dw_8ch {
                let (name, grid, threads) = if k == 7 {
                    let ty = (h + 7) / 8;
                    (
                        "dw_gate_nhwc_8ch_k7",
                        [
                            (tiles_x as u32) * (ty as u32),
                            (arch.d() as u32).div_ceil(32),
                            n as u32,
                        ],
                        256,
                    )
                } else {
                    (
                        "dw_gate_nhwc_8ch_k17",
                        [
                            (tiles_x as u32) * (tiles_y as u32),
                            (arch.d() as u32).div_ceil(16),
                            n as u32,
                        ],
                        256,
                    )
                };
                list.push(
                    name,
                    grid,
                    threads,
                    vec![
                        gated.into(),
                        projected.into(),
                        fc1_bias.into(),
                        dw_weight.into(),
                        dw_bias.into(),
                        d.into(),
                        hd.into(),
                        proj_ch.into(),
                        gated_ch.into(),
                        h.into(),
                        w.into(),
                        tiles_x.into(),
                    ],
                )?;
            } else {
                list.push(
                    "dw_gate_nhwc",
                    [
                        (tiles_x as u32) * (tiles_y as u32),
                        (arch.d() / 4) as u32,
                        n as u32,
                    ],
                    256,
                    vec![
                        gated.into(),
                        projected.into(),
                        fc1_bias.into(),
                        dw_weight.into(),
                        dw_bias.into(),
                        d.into(),
                        hd.into(),
                        proj_ch.into(),
                        gated_ch.into(),
                        k.into(),
                        h.into(),
                        w.into(),
                        tiles_x.into(),
                    ],
                )?;
            }
            push_conv(&mut list, norm_out, gated, blk.fc2, h, w)?;
            let fc2_bias = weights.wrapping_byte_add(blk.fc2.bias);
            let pairs = (requested.pixels() * arch.d() / 2) as i32;
            if idx + 1 < blocks.len() {
                let next = blocks[idx + 1];
                let nw = weights.wrapping_byte_add(next.norm_weight);
                let nb = weights.wrapping_byte_add(next.norm_bias);
                push_elem(
                    &mut list,
                    "mish_residual_norm_nhwc",
                    requested.pixels(),
                    requested.pixels() * 32,
                    256,
                    vec![
                        state.into(),
                        norm_out.into(),
                        norm_out.into(),
                        fc2_bias.into(),
                        nw.into(),
                        nb.into(),
                        d.into(),
                        (requested.pixels() as i32).into(),
                    ],
                )?;
            } else {
                push_elem(
                    &mut list,
                    "mish_bias_residual_nhwc",
                    pairs as usize,
                    pairs as usize,
                    256,
                    vec![
                        state.into(),
                        norm_out.into(),
                        fc2_bias.into(),
                        d.into(),
                        pairs.into(),
                    ],
                )?;
            }
        }
        // Tail and global shortcut.
        push_conv(&mut list, projected, state, net.tail0, h, w)?;
        {
            let pairs = (requested.pixels() * arch.d()) as i32;
            let bias = weights.wrapping_byte_add(net.tail0.bias);
            push_elem(
                &mut list,
                "mish_bias_inplace_nhwc",
                pairs as usize,
                pairs as usize,
                256,
                vec![projected.into(), bias.into(), (2 * d).into(), pairs.into()],
            )?;
        }
        push_conv(&mut list, gated, projected, net.tail1, h, w)?;
        {
            let pairs = (requested.pixels() * arch.d() / 2) as i32;
            let bias = weights.wrapping_byte_add(net.tail1.bias);
            push_elem(
                &mut list,
                "mish_bias_inplace_nhwc",
                pairs as usize,
                pairs as usize,
                256,
                vec![gated.into(), bias.into(), d.into(), pairs.into()],
            )?;
        }
        push_conv(&mut list, state, gated, net.tail2, h, w)?;
        push_conv(&mut list, norm_out, rgb_buf, net.sc0, h, w)?;
        {
            let pairs = (requested.pixels() * arch.d() / 2) as i32;
            let bias = weights.wrapping_byte_add(net.sc0.bias);
            push_elem(
                &mut list,
                "mish_bias_inplace_nhwc",
                pairs as usize,
                pairs as usize,
                256,
                vec![norm_out.into(), bias.into(), d.into(), pairs.into()],
            )?;
        }
        push_conv(&mut list, gated, norm_out, net.sc1, h, w)?;
        {
            let pairs = (requested.pixels() * arch.d() / 2) as i32;
            let bias = weights.wrapping_byte_add(net.sc1.bias);
            push_elem(
                &mut list,
                "mish_bias_inplace_nhwc",
                pairs as usize,
                pairs as usize,
                256,
                vec![gated.into(), bias.into(), d.into(), pairs.into()],
            )?;
        }
        push_conv(&mut list, projected, rgb_buf, net.sc11, h, w)?;
        {
            let pairs = (requested.pixels() * arch.d() / 2) as i32;
            let t2b = weights.wrapping_byte_add(net.tail2.bias);
            let sc11b = weights.wrapping_byte_add(net.sc11.bias);
            push_elem(
                &mut list,
                "combine_body_shortcut_nhwc",
                pairs as usize,
                pairs as usize,
                256,
                vec![
                    state.into(),
                    t2b.into(),
                    gated.into(),
                    projected.into(),
                    sc11b.into(),
                    d.into(),
                    pairs.into(),
                ],
            )?;
        }
        if arch.upsampler == UpsamplerKind::Dys as u32 {
            push_conv(&mut list, dys_off_buf, state, net.dys_offset, h, w)?;
            push_conv(&mut list, dys_scp_buf, state, net.dys_scope, h, w)?;
            let off_ch = lanes(arch.offset_ch()) as i32;
            let total = requested.pixels() * arch.s() * arch.s() * arch.groups();
            let ob = weights.wrapping_byte_add(net.dys_offset.bias);
            push_elem(
                &mut list,
                "dysample_nhwc",
                total,
                total,
                256,
                vec![
                    dys_smp_buf.into(),
                    state.into(),
                    dys_off_buf.into(),
                    ob.into(),
                    dys_scp_buf.into(),
                    off_ch.into(),
                    d.into(),
                    groups.into(),
                    s.into(),
                    h.into(),
                    w.into(),
                    (total as i32).into(),
                ],
            )?;
            let dh = h * s;
            let dw = w * s;
            push_conv(&mut list, dys_end_buf, dys_smp_buf, net.dys_end, dh, dw)?;
            let unpack = if session.fp16 {
                "unpack_rgb_nhwc_f16"
            } else {
                "unpack_rgb_nhwc_f32"
            };
            let total = requested.pixels() * 3 * arch.s() * arch.s();
            let eb = weights.wrapping_byte_add(net.dys_end.bias);
            push_elem(
                &mut list,
                unpack,
                total,
                total,
                256,
                vec![
                    output.as_ptr().into(),
                    dys_end_buf.into(),
                    eb.into(),
                    3i32.into(),
                    (RGB_LANES as i32).into(),
                    dh.into(),
                    dw.into(),
                    (total as i32).into(),
                ],
            )?;
        } else {
            let up = net.upsample_conv;
            push_conv(&mut list, upsample_buf, state, up, h, w)?;
            let ens = arch.gps_ensemble();
            let up_stride = lanes(3 * arch.s() * arch.s() * ens) as i32;
            let shuffle = if session.fp16 {
                "gps_shuffle_nhwc_f16"
            } else {
                "gps_shuffle_nhwc_f32"
            };
            let total = requested.pixels() * 3 * arch.s() * arch.s();
            let ub = weights.wrapping_byte_add(up.bias);
            push_elem(
                &mut list,
                shuffle,
                total,
                total,
                256,
                vec![
                    output.as_ptr().into(),
                    upsample_buf.into(),
                    ub.into(),
                    3i32.into(),
                    s.into(),
                    h.into(),
                    w.into(),
                    (ens as i32).into(),
                    up_stride.into(),
                    (total as i32).into(),
                ],
            )?;
        }

        let graph = session
            .stream
            .capture(|stream| list.enqueue(stream))
            .map_err(hip_error)?;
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

struct MosrHipSession {
    plans: VecDeque<(Shape, MosrShape, HipPlan, [u64; 4])>,
    arena: Option<DeviceBuffer>,
    page_memory: PageMemory,
    stream: Stream,
    net: Network,
    weights: DeviceBuffer,
    module: Module,
    device: Device,
    arch: Architecture,
    fp16: bool,
    fp32: bool,
}

fn checked_shape(arch: Architecture, request: Shape) -> Result<MosrShape> {
    let d = request.dimensions;
    let (n, h, w) = (d[0], d[2], d[3]);
    if request.rank != 4
        || d[1] != 3
        || n == 0
        || h == 0
        || w == 0
        || n > 4096
        || h > 65536
        || w > 65536
    {
        return Err(InferError::InvalidArgument(
            "MoSR requires positive RGB NCHW dimensions within native indexing limits".into(),
        ));
    }
    let max_ch = (2 * arch.hd())
        .max(3 * arch.s() * arch.s() * arch.gps_ensemble())
        .max(arch.d() * arch.s() * arch.s());
    let total = u64::from(n) * u64::from(h) * u64::from(w) * (max_ch as u64);
    if total > (i32::MAX as u64) - 256 {
        return Err(InferError::InvalidArgument(
            "Requested MoSR shape exceeds native tensor indexing limits".into(),
        ));
    }
    Ok(MosrShape {
        n: narrow(n, "MoSR batch size")?,
        h: narrow(h, "MoSR height")?,
        w: narrow(w, "MoSR width")?,
    })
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
            "MoSR HIP requires FP16, mixed, or FP32 precision".into(),
        ));
    }
    if package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported MoSR model payload version".into(),
        ));
    }
    let arch = parse_architecture(package.section(1))?;
    if package.section(4).len() != 32 {
        return Err(InferError::InvalidArgument("Invalid MoSR metadata".into()));
    }
    if let Some(name) = options.kernel_options.keys().next() {
        return Err(InferError::InvalidArgument(format!(
            "Invalid MoSR kernel option: {name}"
        )));
    }
    let source = Network::build(arch, false, false, false);
    let data = package.section(3);
    if !package.section(2).is_empty() || data.len() != source.bytes {
        return Err(InferError::InvalidArgument(
            "Invalid MoSR weight layout".into(),
        ));
    }
    let fp32 = options.precision == Precision::Fp32;
    let (net, packed) = if fp32 {
        (source.clone(), pack_f32_weights(&source, data))
    } else {
        let net = Network::build(arch, true, false, false);
        let packed = pack_half_weights(&source, &net, data, false, false, arch.d(), arch.hd())?;
        (net, packed)
    };
    let device = Device::open(options.device_id).map_err(hip_error)?;
    let module = Module::mosr(device).map_err(hip_error)?;
    let mut weights = DeviceBuffer::new(device, packed.len()).map_err(hip_error)?;
    weights.upload(&packed).map_err(hip_error)?;
    let stream = Stream::new(device).map_err(hip_error)?;
    Ok(Box::new(MosrHipSession {
        plans: VecDeque::new(),
        arena: None,
        page_memory: PageMemory::default(),
        stream,
        net,
        weights,
        module,
        device,
        arch,
        fp16: options.precision == Precision::Fp16,
        fp32,
    }))
}

impl MosrHipSession {
    fn prepare(&mut self, shape: Shape) -> Result<MosrShape> {
        let requested = checked_shape(self.arch, shape)?;
        if let Some(index) = self.plans.iter().position(|entry| entry.0 == shape) {
            let entry = self.plans.remove(index).expect("cached plan index");
            self.plans.push_front(entry);
            return Ok(requested);
        }
        self.stream.synchronize().map_err(hip_error)?;
        let layout = arena_layout(self.arch, requested, self.fp32);
        if self
            .arena
            .as_ref()
            .is_none_or(|arena| arena.capacity() < layout.bytes)
        {
            self.plans.clear();
            self.arena = None;
            self.arena = Some(DeviceBuffer::new(self.device, layout.bytes).map_err(hip_error)?);
        }
        if self.plans.len() == 2 {
            self.plans.pop_back();
        }
        let plan = HipPlan::capture(self, requested)?;
        let scale = self.arch.s();
        let io = (requested.rgb_bytes(self.fp16) * (1 + scale * scale)) as u64;
        let buffers = [self.net.bytes as u64, layout.bytes as u64, 0, io];
        self.plans.push_front((shape, requested, plan, buffers));
        Ok(requested)
    }
}

impl Drop for MosrHipSession {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

impl HipTilerSession for MosrHipSession {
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
        let plan = &mut self.plans.front_mut().expect("prepared MoSR HIP plan").2;
        (plan.input_ptr(), plan.output_ptr())
    }
    fn page_enqueue(&mut self) -> Result<()> {
        let stream = &self.stream;
        let plan = &mut self.plans.front_mut().expect("prepared MoSR HIP plan").2;
        // SAFETY: The plan and captured allocations remain live on the stream.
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

impl KernelSession for MosrHipSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "mosr",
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
        let input = checked_shape(self.arch, shape)?;
        let mut io = self.tensors();
        io.input.shape = shape;
        io.input.bytes = input.rgb_bytes(self.fp16) as u64;
        let s = self.arch.scale_u32();
        let [n, _, h, w] = shape.dimensions;
        io.output.shape = Shape::nchw(n, 3, s * h, s * w);
        io.output.bytes = io.input.bytes * u64::from(s * s);
        Ok(io)
    }
    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let input = checked_shape(self.arch, shape)?;
        let layout = arena_layout(self.arch, input, self.fp32);
        let (free, total) = self.device.memory().map_err(hip_error)?;
        let io = if self.plans.front().is_some_and(|entry| entry.0 == shape) {
            (input.rgb_bytes(self.fp16) * (1 + self.arch.s() * self.arch.s())) as u64
        } else {
            0
        };
        Ok(MemoryInfo {
            buffer_bytes: [self.net.bytes as u64, layout.bytes as u64, 0, io],
            device_free: free as u64,
            device_total: total as u64,
        })
    }
    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        self.prepare(shape).map(|_| ())
    }
    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let requested = self.prepare(shape)?;
        let in_bytes = requested.rgb_bytes(self.fp16);
        let out_bytes = in_bytes * self.arch.s() * self.arch.s();
        let entry = self.plans.front_mut().expect("prepared MoSR HIP plan");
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
            buffer_bytes: [self.net.bytes as u64, 0, 0, 0],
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
            "MoSR NHWC FP32 (HIP)".into()
        } else if self.fp16 {
            "MoSR NHWC FP16 (HIP)".into()
        } else {
            "MoSR NHWC mixed precision (HIP)".into()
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
impl Arg {
    fn as_param(&mut self) -> *mut c_void {
        match self {
            Self::Address(value) => ptr::from_mut(value).cast(),
            Self::Int(value) => ptr::from_mut(value).cast(),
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
            return Err(InferError::InvalidArgument("zero MoSR launch grid".into()));
        }
        let kernel = if let Some(&kernel) = self.kernels.get(name) {
            kernel
        } else {
            let symbol = CString::new(name).expect("MoSR kernel symbol");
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
            // SAFETY: Every launch matches its declared kernel signature.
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
