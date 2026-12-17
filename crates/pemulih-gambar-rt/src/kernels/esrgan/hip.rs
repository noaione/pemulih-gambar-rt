//! ESRGAN HIP adapter for the NHWC FP16/mixed path.

use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::ptr;

use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelInfo, ModelPackage, Precision, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_hip::{Device, DeviceBuffer, GraphExec, Kernel, Module, PinnedBuffer, Stream};

use super::network::{Architecture, EsrganShape, Filter, Network, parse_architecture, tail_strips};
use super::weights::{pack_f32_weights, pack_half_weights};
use crate::error::{InferError, Result, narrow};
use crate::kernel::KernelSession;
use crate::kernels::hip_page::{self, HipTilerSession, PageMemory};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

const RGB_OUT_LANES: i32 = 8;

fn tail_window(hb: i32) -> i32 {
    hb.min(32)
}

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
    rgb: usize,
    fea: usize,
    rrdb: usize,
    cat: usize,
    cat_alt: usize,
    tail_a: usize,
    tail_b: usize,
    bytes: usize,
}

enum ConvEpilogue {
    None,
    Residual {
        residual: *mut c_void,
        residual_stride: i32,
        scale: f32,
    },
    Rrdb {
        residual: *mut c_void,
        residual_stride: i32,
        scale: f32,
        rrdb: *mut c_void,
        rrdb_stride: i32,
    },
}

fn arena_layout(arch: Architecture, shape: EsrganShape, fp32: bool, fast_tail: bool) -> Layout {
    let mut bytes = 0usize;
    let mut take = |size: usize| {
        let offset = bytes.next_multiple_of(256);
        bytes = offset + size;
        offset
    };
    let elem = if fp32 { 4 } else { 2 };
    let pb = shape.body_pixels();
    let iscale = arch.internal_scale() as usize;
    let po = pb * iscale * iscale;
    let nf = arch.nf();
    let s_cat = arch.cat_channels();
    let in_lanes = if fp32 {
        arch.in_nc_internal()
    } else {
        lanes(arch.in_nc_internal())
    };
    let rgb = take(pb * in_lanes * elem);
    let fea = take(pb * nf * elem);
    let rrdb = take(pb * nf * elem);
    let cat = take(pb * s_cat * elem);
    let cat_alt = take(pb * s_cat * elem);
    let tail_ch = if fast_tail || fp32 {
        nf
    } else {
        nf.max(RGB_OUT_LANES as usize)
    };
    let tail_pixels = if fast_tail {
        let window = tail_window(shape.hb) as usize;
        window * iscale * shape.wb as usize * iscale
    } else {
        po
    };
    let tail_size = tail_pixels * tail_ch * elem;
    let tail_a = take(tail_size);
    let tail_b = take(tail_size);
    Layout {
        rgb,
        fea,
        rrdb,
        cat,
        cat_alt,
        tail_a,
        tail_b,
        bytes,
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

    fn capture(session: &mut EsrganHipSession, requested: EsrganShape) -> Result<Self> {
        let device = session.device;
        let scale = session.arch.scale;
        let in_bytes = requested.rgb_in_bytes(session.fp16);
        let out_bytes = requested.rgb_out_bytes(scale, session.fp16);
        let input = DeviceBuffer::new(device, in_bytes).map_err(hip_error)?;
        let output = DeviceBuffer::new(device, out_bytes).map_err(hip_error)?;
        let host_input = PinnedBuffer::new(device, in_bytes).map_err(hip_error)?;
        let host_output = PinnedBuffer::new(device, out_bytes).map_err(hip_error)?;
        let layout = arena_layout(session.arch, requested, session.fp32, session.fast_tail);
        let arena = session.arena.as_ref().expect("prepared ESRGAN HIP arena");
        let rgb_buf = arena.at(layout.rgb);
        let fea_buf = arena.at(layout.fea);
        let rrdb_buf = arena.at(layout.rrdb);
        let cat_buf = arena.at(layout.cat);
        let cat_alt_buf = arena.at(layout.cat_alt);
        let tail_a = arena.at(layout.tail_a);
        let tail_b = arena.at(layout.tail_b);
        let net = session.net.clone();
        let weights = session.weights.as_ptr();
        let no_matmul = session.module.no_matmul();
        let arch = session.arch;
        let n = requested.n;
        let hb = requested.hb;
        let wb = requested.wb;
        let pb = requested.body_pixels_i32();
        let nf = arch.nf() as i32;
        let gc = arch.gc() as i32;
        let s_cat = arch.cat_channels() as i32;
        let in_lanes = lanes(arch.in_nc_internal()) as i32;
        let mut list = Launches::new(&session.module);

        if session.fp32 {
            let in_nc = arch.in_nc_internal() as i32;
            let pb_us = requested.body_pixels();
            let wptr = |filter: Filter| -> *mut c_void { weights.wrapping_byte_add(filter.weight) };
            let bptr = |filter: Filter| -> *mut c_void { weights.wrapping_byte_add(filter.bias) };
            let push_copy = |list: &mut Launches,
                             dst: *mut c_void,
                             dst_stride: i32,
                             dst_offset: i32,
                             src: *mut c_void,
                             src_stride: i32,
                             src_offset: i32,
                             channels: i32,
                             pixels: usize|
             -> Result<()> {
                let count = pixels * channels as usize;
                list.push(
                    "esrgan_copy_nhwc_f32",
                    [(count.div_ceil(256)).max(1) as u32, 1, 1],
                    256,
                    vec![
                        dst.into(),
                        dst_stride.into(),
                        dst_offset.into(),
                        src.into(),
                        src_stride.into(),
                        src_offset.into(),
                        channels.into(),
                        (pixels as i32).into(),
                    ],
                )
            };
            let push_conv_f32 = |list: &mut Launches,
                                 out: *mut c_void,
                                 out_stride: i32,
                                 out_offset: i32,
                                 from: *mut c_void,
                                 in_stride: i32,
                                 in_offset: i32,
                                 filter: Filter,
                                 h: i32,
                                 w: i32,
                                 activation: i32,
                                 use_bias: bool|
             -> Result<()> {
                let sites = requested.n as usize * h as usize * w as usize;
                let grid = [
                    (sites.div_ceil(64)).max(1) as u32,
                    (filter.cout as usize).div_ceil(32).max(1) as u32,
                    1,
                ];
                let bias = if use_bias {
                    bptr(filter)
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
                        wptr(filter).into(),
                        bias.into(),
                        requested.n.into(),
                        h.into(),
                        w.into(),
                        (filter.cin as i32).into(),
                        (filter.cout as i32).into(),
                        3i32.into(),
                        3i32.into(),
                        1i32.into(),
                        in_stride.into(),
                        in_offset.into(),
                        out_stride.into(),
                        out_offset.into(),
                        activation.into(),
                    ],
                )
            };
            let pack_count = pb_us * arch.in_nc_internal();
            list.push(
                "esrgan_pack_unshuffle_f32",
                [(pack_count.div_ceil(256)).max(1) as u32, 1, 1],
                256,
                vec![
                    rgb_buf.into(),
                    input.as_ptr().into(),
                    n.into(),
                    requested.h.into(),
                    requested.w.into(),
                    hb.into(),
                    wb.into(),
                    arch.shuffle_factor.into(),
                    in_nc.into(),
                ],
            )?;
            push_conv_f32(
                &mut list,
                fea_buf,
                nf,
                0,
                rgb_buf,
                in_nc,
                0,
                net.conv_first,
                hb,
                wb,
                0,
                true,
            )?;
            push_copy(&mut list, rrdb_buf, nf, 0, fea_buf, nf, 0, nf, pb_us)?;
            for block in &net.blocks {
                push_copy(&mut list, cat_buf, s_cat, 0, rrdb_buf, nf, 0, nf, pb_us)?;
                let mut cat_cur = cat_buf;
                let mut cat_next = cat_alt_buf;
                for (rdb_idx, rdb) in block.rdbs.iter().enumerate() {
                    for (i, conv) in rdb.convs.iter().take(4).enumerate() {
                        let delta = (i as i32) * gc;
                        push_conv_f32(
                            &mut list,
                            cat_cur,
                            s_cat,
                            nf + delta,
                            cat_cur,
                            s_cat,
                            0,
                            *conv,
                            hb,
                            wb,
                            3,
                            true,
                        )?;
                    }
                    push_conv_f32(
                        &mut list,
                        cat_next,
                        s_cat,
                        0,
                        cat_cur,
                        s_cat,
                        0,
                        rdb.convs[4],
                        hb,
                        wb,
                        0,
                        true,
                    )?;
                    if rdb_idx == 2 {
                        let count = pb_us * arch.nf();
                        list.push(
                            "esrgan_rrdb_f32",
                            [(count.div_ceil(256)).max(1) as u32, 1, 1],
                            256,
                            vec![
                                rrdb_buf.into(),
                                cat_cur.into(),
                                s_cat.into(),
                                cat_next.into(),
                                s_cat.into(),
                                nf.into(),
                                pb.into(),
                            ],
                        )?;
                    } else {
                        let count = pb_us * arch.nf();
                        list.push(
                            "esrgan_residual_f32",
                            [(count.div_ceil(256)).max(1) as u32, 1, 1],
                            256,
                            vec![
                                cat_next.into(),
                                s_cat.into(),
                                0i32.into(),
                                cat_next.into(),
                                s_cat.into(),
                                0i32.into(),
                                cat_cur.into(),
                                s_cat.into(),
                                0i32.into(),
                                nf.into(),
                                pb.into(),
                                0.2f32.into(),
                            ],
                        )?;
                        std::mem::swap(&mut cat_cur, &mut cat_next);
                    }
                }
            }
            push_conv_f32(
                &mut list,
                tail_a,
                nf,
                0,
                rrdb_buf,
                nf,
                0,
                net.conv_body,
                hb,
                wb,
                0,
                true,
            )?;
            list.push(
                "esrgan_add_f32",
                [((pb_us * arch.nf()).div_ceil(256)).max(1) as u32, 1, 1],
                256,
                vec![fea_buf.into(), tail_a.into(), nf.into(), pb.into()],
            )?;
            let mut cur_h = hb;
            let mut cur_w = wb;
            for (stage, up) in net.upconvs.iter().enumerate() {
                let src = if stage == 0 { fea_buf } else { tail_a };
                let count = n as usize * cur_h as usize * cur_w as usize * arch.nf();
                list.push(
                    "esrgan_nearest2x_f32",
                    [(count.div_ceil(256)).max(1) as u32, 1, 1],
                    256,
                    vec![
                        tail_b.into(),
                        src.into(),
                        n.into(),
                        cur_h.into(),
                        cur_w.into(),
                        nf.into(),
                    ],
                )?;
                cur_h *= 2;
                cur_w *= 2;
                push_conv_f32(
                    &mut list, tail_a, nf, 0, tail_b, nf, 0, *up, cur_h, cur_w, 3, true,
                )?;
            }
            push_conv_f32(
                &mut list,
                tail_b,
                nf,
                0,
                tail_a,
                nf,
                0,
                net.hr_conv0,
                cur_h,
                cur_w,
                3,
                true,
            )?;
            push_conv_f32(
                &mut list,
                tail_a,
                3,
                0,
                tail_b,
                nf,
                0,
                net.hr_conv1,
                cur_h,
                cur_w,
                0,
                false,
            )?;
            let out_h = requested.h * scale;
            let out_w = requested.w * scale;
            let out_count = requested.n as usize * out_h as usize * out_w as usize;
            list.push(
                "esrgan_unpack_rgb_f32",
                [(out_count.div_ceil(256)).max(1) as u32, 1, 1],
                256,
                vec![
                    output.as_ptr().into(),
                    tail_a.into(),
                    weights.wrapping_byte_add(net.hr_conv1.bias).into(),
                    n.into(),
                    out_h.into(),
                    out_w.into(),
                    cur_h.into(),
                    cur_w.into(),
                    3i32.into(),
                ],
            )?;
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
                         out_stride: i32,
                         out_offset: i32,
                         from: *mut c_void,
                         in_stride: i32,
                         filter: Filter,
                         h: i32,
                         w: i32,
                         post: i32,
                         use_bias: bool,
                         epilogue: ConvEpilogue|
         -> Result<()> {
            let out_tiles = filter.cout.div_ceil(16);
            if out_tiles == 0 || out_tiles > 8 {
                return Err(InferError::InvalidArgument(
                    "ESRGAN HIP supports up to 128 output channels per convolution".into(),
                ));
            }
            let weight = weights.wrapping_byte_add(filter.weight);
            let bias = if use_bias {
                weights.wrapping_byte_add(filter.bias)
            } else {
                ptr::null_mut()
            };
            let (grid, threads) = if no_matmul {
                let pixels = h as usize * w as usize * n as usize;
                (
                    [
                        pixels.div_ceil(64) as u32,
                        (filter.cout as u32).div_ceil(32),
                        1,
                    ],
                    128,
                )
            } else {
                (
                    [(w as u32).div_ceil(32), (h as u32).div_ceil(16), n as u32],
                    512,
                )
            };
            let cin = filter.cin as i32;
            let cout = filter.cout as i32;
            let (name, args) = match epilogue {
                ConvEpilogue::None => (
                    format!("conv3x3_{out_tiles}"),
                    vec![
                        out.into(),
                        from.into(),
                        weight.into(),
                        bias.into(),
                        h.into(),
                        w.into(),
                        n.into(),
                        in_stride.into(),
                        cin.into(),
                        cout.into(),
                        out_stride.into(),
                        out_offset.into(),
                        post.into(),
                    ],
                ),
                ConvEpilogue::Residual {
                    residual,
                    residual_stride,
                    scale,
                } => (
                    format!("conv3x3_res_{out_tiles}"),
                    vec![
                        out.into(),
                        from.into(),
                        weight.into(),
                        bias.into(),
                        h.into(),
                        w.into(),
                        n.into(),
                        in_stride.into(),
                        cin.into(),
                        cout.into(),
                        out_stride.into(),
                        out_offset.into(),
                        residual.into(),
                        residual_stride.into(),
                        scale.into(),
                    ],
                ),
                ConvEpilogue::Rrdb {
                    residual,
                    residual_stride,
                    scale,
                    rrdb,
                    rrdb_stride,
                } => (
                    format!("conv3x3_rrdb_{out_tiles}"),
                    vec![
                        from.into(),
                        weight.into(),
                        bias.into(),
                        h.into(),
                        w.into(),
                        n.into(),
                        in_stride.into(),
                        cin.into(),
                        cout.into(),
                        residual.into(),
                        residual_stride.into(),
                        scale.into(),
                        rrdb.into(),
                        rrdb_stride.into(),
                    ],
                ),
            };
            list.push(&name, grid, threads, args)
        };
        let pack = if session.fp16 {
            "pack_unshuffle_nhwc_f16"
        } else {
            "pack_unshuffle_nhwc_f32"
        };
        let pack_count = requested.body_pixels() * lanes(arch.in_nc_internal());
        list.push(
            pack,
            [(pack_count.div_ceil(256)).max(1) as u32, 1, 1],
            256,
            vec![
                rgb_buf.into(),
                input.as_ptr().into(),
                n.into(),
                requested.h.into(),
                requested.w.into(),
                hb.into(),
                wb.into(),
                arch.shuffle_factor.into(),
                in_lanes.into(),
            ],
        )?;
        push_conv(
            &mut list,
            fea_buf,
            nf,
            0,
            rgb_buf,
            in_lanes,
            net.conv_first,
            hb,
            wb,
            0,
            true,
            ConvEpilogue::None,
        )?;
        // rrdb_buf = fea
        list.push(
            "copy_nhwc",
            [
                ((requested.body_pixels() * arch.nf() / 8).div_ceil(256)).max(1) as u32,
                1,
                1,
            ],
            256,
            vec![
                rrdb_buf.into(),
                nf.into(),
                0.into(),
                fea_buf.into(),
                nf.into(),
                0.into(),
                nf.into(),
                pb.into(),
            ],
        )?;
        for block in &net.blocks {
            // cat_buf[0..nf] = rrdb_buf. The two concat buffers ping-pong
            // through the RDBs; the last RDB fuses directly into rrdb_buf.
            let copy_grid = [
                ((requested.body_pixels() * arch.nf() / 8).div_ceil(256)).max(1) as u32,
                1,
                1,
            ];
            list.push(
                "copy_nhwc",
                copy_grid,
                256,
                vec![
                    cat_buf.into(),
                    s_cat.into(),
                    0.into(),
                    rrdb_buf.into(),
                    nf.into(),
                    0.into(),
                    nf.into(),
                    pb.into(),
                ],
            )?;
            let mut cat_cur = cat_buf;
            let mut cat_next = cat_alt_buf;
            for (rdb_idx, rdb) in block.rdbs.iter().enumerate() {
                push_conv(
                    &mut list,
                    cat_cur,
                    s_cat,
                    nf,
                    cat_cur,
                    s_cat,
                    rdb.convs[0],
                    hb,
                    wb,
                    1,
                    true,
                    ConvEpilogue::None,
                )?;
                push_conv(
                    &mut list,
                    cat_cur,
                    s_cat,
                    nf + gc,
                    cat_cur,
                    s_cat,
                    rdb.convs[1],
                    hb,
                    wb,
                    1,
                    true,
                    ConvEpilogue::None,
                )?;
                push_conv(
                    &mut list,
                    cat_cur,
                    s_cat,
                    nf + 2 * gc,
                    cat_cur,
                    s_cat,
                    rdb.convs[2],
                    hb,
                    wb,
                    1,
                    true,
                    ConvEpilogue::None,
                )?;
                push_conv(
                    &mut list,
                    cat_cur,
                    s_cat,
                    nf + 3 * gc,
                    cat_cur,
                    s_cat,
                    rdb.convs[3],
                    hb,
                    wb,
                    1,
                    true,
                    ConvEpilogue::None,
                )?;
                if rdb_idx == 2 {
                    push_conv(
                        &mut list,
                        ptr::null_mut(),
                        nf,
                        0,
                        cat_cur,
                        s_cat,
                        rdb.convs[4],
                        hb,
                        wb,
                        0,
                        true,
                        ConvEpilogue::Rrdb {
                            residual: cat_cur,
                            residual_stride: s_cat,
                            scale: 0.2,
                            rrdb: rrdb_buf,
                            rrdb_stride: nf,
                        },
                    )?;
                } else {
                    push_conv(
                        &mut list,
                        cat_next,
                        s_cat,
                        0,
                        cat_cur,
                        s_cat,
                        rdb.convs[4],
                        hb,
                        wb,
                        0,
                        true,
                        ConvEpilogue::Residual {
                            residual: cat_cur,
                            residual_stride: s_cat,
                            scale: 0.2,
                        },
                    )?;
                    std::mem::swap(&mut cat_cur, &mut cat_next);
                }
            }
        }
        push_conv(
            &mut list,
            fea_buf,
            nf,
            0,
            rrdb_buf,
            nf,
            net.conv_body,
            hb,
            wb,
            0,
            true,
            ConvEpilogue::Residual {
                residual: fea_buf,
                residual_stride: nf,
                scale: 1.0,
            },
        )?;
        if session.fast_tail {
            let window = tail_window(hb);
            let iscale = arch.internal_scale();
            let out_h = requested.h * scale;
            let out_w = requested.w * scale;
            let elem_out = if session.fp16 { 2usize } else { 4 };
            let body_row_bytes = wb as usize * nf as usize * 2;
            let feature_elems = arch.nf();
            for batch in 0..n {
                for strip in tail_strips(hb, window) {
                    let source_offset =
                        (batch as usize * hb as usize + strip.start as usize) * body_row_bytes;
                    let mut src = fea_buf.wrapping_byte_add(source_offset);
                    let mut dst = tail_a;
                    let mut spare = tail_b;
                    let mut sh = window;
                    let mut sw = wb;
                    for up in &net.upconvs {
                        let gx = (sw as u32).div_ceil(8).max(1);
                        let gy = (sh as u32).div_ceil(8).max(1);
                        list.push(
                            "upconv_nearest2x_leaky_f16",
                            [gx, gy, 1],
                            128,
                            vec![
                                dst.into(),
                                src.into(),
                                weights.wrapping_byte_add(up.tail_weight).into(),
                                weights.wrapping_byte_add(up.bias).into(),
                                1i32.into(),
                                sh.into(),
                                sw.into(),
                            ],
                        )?;
                        let old_dst = dst;
                        src = dst;
                        dst = spare;
                        spare = old_dst;
                        sh *= 2;
                        sw *= 2;
                    }
                    let hr0_tiles = net.hr_conv0.cout.div_ceil(16);
                    let hr0_name = format!("conv3x3_{hr0_tiles}");
                    list.push(
                        &hr0_name,
                        [
                            (sw as u32).div_ceil(32).max(1),
                            (sh as u32).div_ceil(16).max(1),
                            1,
                        ],
                        512,
                        vec![
                            dst.into(),
                            src.into(),
                            weights.wrapping_byte_add(net.hr_conv0.weight).into(),
                            weights.wrapping_byte_add(net.hr_conv0.bias).into(),
                            sh.into(),
                            sw.into(),
                            1i32.into(),
                            (feature_elems as i32).into(),
                            (net.hr_conv0.cin as i32).into(),
                            (net.hr_conv0.cout as i32).into(),
                            (feature_elems as i32).into(),
                            0i32.into(),
                            1i32.into(),
                        ],
                    )?;
                    let from = strip.from * iscale;
                    let rows = (strip.to * iscale).min(out_h) - from;
                    if rows > 0 {
                        let hw = out_h as usize * out_w as usize;
                        let first =
                            (batch as usize * 3 * hw + from as usize * out_w as usize) * elem_out;
                        let out_ptr = output.as_ptr().wrapping_byte_add(first);
                        let unpack = if session.fp16 {
                            "hr_conv1_unpack_f16"
                        } else {
                            "hr_conv1_unpack_f32"
                        };
                        list.push(
                            unpack,
                            [
                                (out_w as u32).div_ceil(16).max(1),
                                (rows as u32).div_ceil(4).max(1),
                                1,
                            ],
                            128,
                            vec![
                                out_ptr.into(),
                                dst.into(),
                                weights.wrapping_byte_add(net.hr_conv1.tail_weight).into(),
                                weights.wrapping_byte_add(net.hr_conv1.bias).into(),
                                ((strip.from - strip.start) * iscale).into(),
                                rows.into(),
                                out_h.into(),
                                out_w.into(),
                                sh.into(),
                                sw.into(),
                            ],
                        )?;
                    }
                }
            }
        } else {
            let mut cur_h = hb;
            let mut cur_w = wb;
            for (stage, up) in net.upconvs.iter().enumerate() {
                let src = if stage == 0 { fea_buf } else { tail_a };
                let count = n as usize * cur_h as usize * cur_w as usize * (arch.nf() / 8);
                list.push(
                    "nearest2x_nhwc",
                    [(count.div_ceil(256)).max(1) as u32, 1, 1],
                    256,
                    vec![
                        tail_b.into(),
                        src.into(),
                        n.into(),
                        cur_h.into(),
                        cur_w.into(),
                        nf.into(),
                    ],
                )?;
                cur_h *= 2;
                cur_w *= 2;
                push_conv(
                    &mut list,
                    tail_a,
                    nf,
                    0,
                    tail_b,
                    nf,
                    *up,
                    cur_h,
                    cur_w,
                    1,
                    true,
                    ConvEpilogue::None,
                )?;
            }
            push_conv(
                &mut list,
                tail_b,
                nf,
                0,
                tail_a,
                nf,
                net.hr_conv0,
                cur_h,
                cur_w,
                1,
                true,
                ConvEpilogue::None,
            )?;
            push_conv(
                &mut list,
                tail_a,
                RGB_OUT_LANES,
                0,
                tail_b,
                nf,
                net.hr_conv1,
                cur_h,
                cur_w,
                0,
                false,
                ConvEpilogue::None,
            )?;
            let out_h = requested.h * scale;
            let out_w = requested.w * scale;
            let unpack = if session.fp16 {
                "unpack_rgb_nhwc_f16"
            } else {
                "unpack_rgb_nhwc_f32"
            };
            let out_count = requested.n as usize * out_h as usize * out_w as usize;
            list.push(
                unpack,
                [(out_count.div_ceil(256)).max(1) as u32, 1, 1],
                256,
                vec![
                    output.as_ptr().into(),
                    tail_a.into(),
                    weights.wrapping_byte_add(net.hr_conv1.bias).into(),
                    n.into(),
                    out_h.into(),
                    out_w.into(),
                    cur_h.into(),
                    cur_w.into(),
                    RGB_OUT_LANES.into(),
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

struct EsrganHipSession {
    // Graphs retain the arena, leaf buffers, weights, and module addresses,
    // so the plans must be released before any of them.
    plans: VecDeque<(Shape, EsrganShape, HipPlan, [u64; 4])>,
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
    fast_tail: bool,
}

fn checked_shape(arch: Architecture, request: Shape) -> Result<EsrganShape> {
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
            "ESRGAN requires positive RGB NCHW dimensions within native indexing limits".into(),
        ));
    }
    let sf = arch.sf() as u32;
    let hb = h.div_ceil(sf);
    let wb = w.div_ceil(sf);
    let iscale = arch.internal_scale() as u64;
    let tail_pixels = u64::from(n) * u64::from(hb) * iscale * u64::from(wb) * iscale;
    let max_tail = tail_pixels * arch.nf() as u64;
    let max_body = u64::from(n) * u64::from(hb) * u64::from(wb) * arch.cat_channels() as u64;
    if max_tail.max(max_body) > (i32::MAX as u64) - 256 {
        return Err(InferError::InvalidArgument(
            "Requested ESRGAN shape exceeds native tensor indexing limits".into(),
        ));
    }
    Ok(EsrganShape {
        n: narrow(n, "ESRGAN batch size")?,
        h: narrow(h, "ESRGAN height")?,
        w: narrow(w, "ESRGAN width")?,
        hb: narrow(hb, "ESRGAN body height")?,
        wb: narrow(wb, "ESRGAN body width")?,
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
            "ESRGAN HIP requires FP16, mixed, or FP32 precision".into(),
        ));
    }
    if package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported ESRGAN model payload version".into(),
        ));
    }
    let arch = parse_architecture(package.section(1))?;
    if package.section(4).len() != 32 {
        return Err(InferError::InvalidArgument(
            "Invalid ESRGAN metadata".into(),
        ));
    }
    if let Some(name) = options.kernel_options.keys().next() {
        return Err(InferError::InvalidArgument(format!(
            "Invalid ESRGAN kernel option: {name}"
        )));
    }
    let source = Network::build(arch, false, false, false, false, false);
    let data = package.section(3);
    if !package.section(2).is_empty() || data.len() != source.bytes {
        return Err(InferError::InvalidArgument(
            "Invalid ESRGAN weight layout".into(),
        ));
    }
    let fp32 = options.precision == Precision::Fp32;
    let device = Device::open(options.device_id).map_err(hip_error)?;
    let module = Module::esrgan(device).map_err(hip_error)?;
    let fast_tail = !fp32 && arch.nf() == 64 && !module.no_matmul();
    let (net, packed) = if fp32 {
        let net = source.clone();
        let packed = pack_f32_weights(&source, data);
        (net, packed)
    } else {
        let net = Network::build(arch, true, false, false, false, fast_tail);
        let packed = pack_half_weights(&source, &net, data)?;
        (net, packed)
    };
    let mut weights = DeviceBuffer::new(device, packed.len()).map_err(hip_error)?;
    weights.upload(&packed).map_err(hip_error)?;
    let stream = Stream::new(device).map_err(hip_error)?;
    Ok(Box::new(EsrganHipSession {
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
        fast_tail,
    }))
}

impl EsrganHipSession {
    fn prepare(&mut self, shape: Shape) -> Result<EsrganShape> {
        let requested = checked_shape(self.arch, shape)?;
        if let Some(index) = self.plans.iter().position(|entry| entry.0 == shape) {
            let entry = self.plans.remove(index).expect("cached plan index");
            self.plans.push_front(entry);
            return Ok(requested);
        }
        self.stream.synchronize().map_err(hip_error)?;
        let layout = arena_layout(self.arch, requested, self.fp32, self.fast_tail);
        if self
            .arena
            .as_ref()
            .is_none_or(|arena| arena.capacity() < layout.bytes)
        {
            // Captured graphs bind the arena address.
            self.plans.clear();
            self.arena = None;
            self.arena = Some(DeviceBuffer::new(self.device, layout.bytes).map_err(hip_error)?);
        }
        if self.plans.len() == 4 {
            self.plans.pop_back();
        }
        let plan = HipPlan::capture(self, requested)?;
        let scale = self.arch.scale;
        let io =
            (requested.rgb_in_bytes(self.fp16) + requested.rgb_out_bytes(scale, self.fp16)) as u64;
        let buffers = [self.net.bytes as u64, layout.bytes as u64, 0, io];
        self.plans.push_front((shape, requested, plan, buffers));
        Ok(requested)
    }
}

impl Drop for EsrganHipSession {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

impl HipTilerSession for EsrganHipSession {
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
        let plan = &mut self.plans.front_mut().expect("prepared ESRGAN HIP plan").2;
        (plan.input_ptr(), plan.output_ptr())
    }

    fn page_enqueue(&mut self) -> Result<()> {
        let stream = &self.stream;
        let plan = &mut self.plans.front_mut().expect("prepared ESRGAN HIP plan").2;
        // SAFETY: The plan and its captured allocations remain live on the session stream.
        unsafe { plan.enqueue(stream) }.map_err(hip_error)
    }

    fn page_launch(
        &self,
        name: &std::ffi::CStr,
        grid: [u32; 3],
        args: &mut [*mut c_void],
    ) -> Result<()> {
        let kernel = self.module.kernel(name).map_err(hip_error)?;
        // SAFETY: Tiling dispatches match the shared kernel signatures and buffers
        // remain live until the stream drains.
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

impl KernelSession for EsrganHipSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "esrgan",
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
        io.input.bytes = input.rgb_in_bytes(self.fp16) as u64;
        io.output.shape = EsrganShape {
            n: input.n,
            h: input.h * self.arch.scale,
            w: input.w * self.arch.scale,
            ..input
        }
        .nchw();
        io.output.bytes = input.rgb_out_bytes(self.arch.scale, self.fp16) as u64;
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let input = checked_shape(self.arch, shape)?;
        let layout = arena_layout(self.arch, input, self.fp32, self.fast_tail);
        let (free, total) = self.device.memory().map_err(hip_error)?;
        let io = if self.plans.front().is_some_and(|entry| entry.0 == shape) {
            (input.rgb_in_bytes(self.fp16) + input.rgb_out_bytes(self.arch.scale, self.fp16)) as u64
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
        let in_bytes = requested.rgb_in_bytes(self.fp16);
        let out_bytes = requested.rgb_out_bytes(self.arch.scale, self.fp16);
        let entry = self.plans.front_mut().expect("prepared ESRGAN HIP plan");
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
            "ESRGAN NHWC FP32 (HIP)".into()
        } else if self.fp16 {
            "ESRGAN NHWC FP16 (HIP)".into()
        } else {
            "ESRGAN NHWC mixed precision (HIP)".into()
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
                "zero ESRGAN launch grid".into(),
            ));
        }
        let kernel = if let Some(&kernel) = self.kernels.get(name) {
            kernel
        } else {
            let symbol = CString::new(name).expect("ESRGAN kernel symbol");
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
