//! MoESR HIP adapter for the NHWC FP16/mixed non-fused path.

use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::ptr;

use pemulih_gambar_common::binary::BinaryReader;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelInfo, ModelPackage, Precision, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_hip::{Device, DeviceBuffer, GraphExec, Kernel, Module, PinnedBuffer, Stream};

use super::memory::checked_shape;
use super::network::{Block, Filter, Network};
use super::weights::device_weights;
use super::{CHANNELS, CONFIGURATION, FULL_HIDDEN, MoesrShape, RGB_LANES, SCALE};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::hip_page::{self, HipTilerSession, PageMemory};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

const FULL_EXPAND: usize = 344;
const FULL_GATED: usize = 176;
const REDUCED_EXPAND: usize = 192;
const REDUCED_GATED: usize = 96;
const FULL_GROUPS: usize = 43;
const REDUCED_GROUPS: usize = 24;
const BRANCH_CHANNELS: usize = 48;

fn hip_error(error: pemulih_gambar_hip::Error) -> InferError {
    if error.is_out_of_memory() {
        InferError::OutOfMemory(error.to_string())
    } else {
        InferError::InvalidArgument(error.to_string())
    }
}

fn copy_f32(dst: &mut [u8], src: &[u8], from: usize, to: usize, bytes: usize) {
    dst[to..to + bytes].copy_from_slice(&src[from..from + bytes]);
}

fn convert_dense(out: &mut [u8], raw: &[u8], from: Filter, to: Filter, elements: usize) {
    for i in 0..elements {
        let at = from.weight + i * 2;
        let value = half::f16::from_bits(u16::from_le_bytes([raw[at], raw[at + 1]])).to_f32();
        let dst = to.weight + i * 4;
        out[dst..dst + 4].copy_from_slice(&value.to_le_bytes());
    }
}

fn convert_block(out: &mut [u8], raw: &[u8], from: &Block, to: &Block, hidden: usize) {
    copy_f32(out, raw, from.norm_weight, to.norm_weight, CHANNELS * 4);
    copy_f32(out, raw, from.norm_bias, to.norm_bias, CHANNELS * 4);
    convert_dense(out, raw, from.expand, to.expand, hidden * 2 * 9 * CHANNELS);
    copy_f32(out, raw, from.expand.bias, to.expand.bias, hidden * 2 * 4);
    for (source, target, taps) in [
        (from.square, to.square, 9usize),
        (from.row, to.row, 11usize),
        (from.column, to.column, 11usize),
    ] {
        copy_f32(out, raw, source.weight, target.weight, 8 * taps * 4);
        copy_f32(out, raw, source.bias, target.bias, 8 * 4);
    }
    convert_dense(out, raw, from.project, to.project, hidden * CHANNELS * 9);
    copy_f32(out, raw, from.project.bias, to.project.bias, CHANNELS * 4);
    copy_f32(out, raw, from.gamma, to.gamma, CHANNELS * 4);
}

fn pack_fp32_weights(from: &Network, to: &Network, raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; to.bytes];
    convert_dense(&mut out, raw, from.first, to.first, 3 * CHANNELS * 9);
    copy_f32(&mut out, raw, from.first.bias, to.first.bias, CHANNELS * 4);
    for (fg, tg) in from.groups.iter().zip(&to.groups) {
        for (fb, tb) in fg.full.iter().zip(&tg.full) {
            convert_block(&mut out, raw, fb, tb, 170);
        }
        convert_dense(
            &mut out,
            raw,
            fg.down,
            tg.down,
            CHANNELS * (CHANNELS / 4) * 9,
        );
        copy_f32(
            &mut out,
            raw,
            fg.down.bias,
            tg.down.bias,
            (CHANNELS / 4) * 4,
        );
        for (fb, tb) in fg.reduced.iter().zip(&tg.reduced) {
            convert_block(&mut out, raw, fb, tb, 96);
        }
        convert_dense(&mut out, raw, fg.up, tg.up, CHANNELS * (4 * CHANNELS) * 9);
        copy_f32(&mut out, raw, fg.up.bias, tg.up.bias, (4 * CHANNELS) * 4);
    }
    convert_dense(&mut out, raw, from.last, to.last, CHANNELS * 48 * 9);
    copy_f32(&mut out, raw, from.last.bias, to.last.bias, 48 * 4);
    out
}

struct Layout {
    initial: usize,
    state: usize,
    reduced: usize,
    normalized: usize,
    projected: usize,
    gated: usize,
    bytes: usize,
}

fn arena_layout(shape: MoesrShape, no_matmul: bool, fp32: bool) -> Layout {
    let padded = shape.padded();
    let pixels = padded.pixels();
    let reduced = pixels / 4;
    let mut bytes = 0usize;
    let mut take = |size: usize| {
        let offset = bytes.next_multiple_of(256);
        bytes = offset + size;
        offset
    };
    let elem = if fp32 { 4 } else { 2 };
    let initial = take(pixels * CHANNELS * elem);
    let state = take(pixels * CHANNELS * elem);
    let reduced_buf = take(reduced * CHANNELS * elem);
    let normalized = take(pixels * CHANNELS * elem);
    let projected_ch = if fp32 {
        2 * FULL_HIDDEN
    } else if no_matmul {
        FULL_EXPAND
    } else {
        CHANNELS
    };
    let projected = take(pixels * projected_ch * elem);
    let gated_ch = if fp32 { FULL_HIDDEN } else { FULL_GATED };
    let gated = take(pixels * gated_ch * elem);
    Layout {
        initial,
        state,
        reduced: reduced_buf,
        normalized,
        projected,
        gated,
        bytes: bytes.max(16),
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

    fn capture(session: &mut MoesrHipSession, requested: MoesrShape) -> Result<Self> {
        let device = session.device;
        let fp16 = session.fp16;
        let in_bytes = requested.rgb_bytes(fp16) as usize;
        let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
        let input = DeviceBuffer::new(device, in_bytes).map_err(hip_error)?;
        let output = DeviceBuffer::new(device, out_bytes).map_err(hip_error)?;
        let host_input = PinnedBuffer::new(device, in_bytes).map_err(hip_error)?;
        let host_output = PinnedBuffer::new(device, out_bytes).map_err(hip_error)?;
        let layout = arena_layout(requested, session.module.no_matmul(), session.fp32);
        let arena = session.arena.as_ref().expect("prepared MoESR HIP arena");
        let initial = arena.at(layout.initial);
        let state = arena.at(layout.state);
        let reduced = arena.at(layout.reduced);
        let normalized = arena.at(layout.normalized);
        let projected = arena.at(layout.projected);
        let gated = arena.at(layout.gated);
        let net = session.net.clone();
        let weights = session.weights.as_ptr();
        let no_matmul = session.module.no_matmul();
        let padded = requested.padded();
        let h = padded.h;
        let w = padded.w;
        let n = padded.n;
        let sh = requested.h;
        let sw = requested.w;
        let px = padded.pixels_i32();
        let red_px = px / 4;
        let mut list = Launches::new(&session.module);

        if session.fp32 {
            let push_conv_f32 = |list: &mut Launches,
                                 out: *mut c_void,
                                 out_stride: i32,
                                 from: *mut c_void,
                                 in_stride: i32,
                                 filter: Filter,
                                 cin: usize,
                                 cout: usize,
                                 ch: i32,
                                 cw: i32|
             -> Result<()> {
                let sites = n as usize * ch as usize * cw as usize;
                let grid = [
                    sites.div_ceil(64).max(1) as u32,
                    cout.div_ceil(32).max(1) as u32,
                    1,
                ];
                list.push(
                    "pgrt_f32_conv_nhwc",
                    grid,
                    256,
                    vec![
                        out.into(),
                        from.into(),
                        weights.wrapping_byte_add(filter.weight).into(),
                        weights.wrapping_byte_add(filter.bias).into(),
                        n.into(),
                        ch.into(),
                        cw.into(),
                        (cin as i32).into(),
                        (cout as i32).into(),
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
            };
            let blocks = |total: usize| total.div_ceil(256).max(1) as u32;
            let norm_grid =
                |pixels: i32| [(pixels as usize * 32).div_ceil(256).max(1) as u32, 1, 1];
            let pack_total = padded.pixels() * 3;
            list.push(
                "moesr_pack_rgb_f32",
                [blocks(pack_total), 1, 1],
                256,
                vec![
                    normalized.into(),
                    input.as_ptr().into(),
                    sh.into(),
                    sw.into(),
                    h.into(),
                    w.into(),
                    (pack_total as i32).into(),
                ],
            )?;
            push_conv_f32(
                &mut list, projected, 64, normalized, 3, net.first, 3, CHANNELS, h, w,
            )?;
            let first_block = net.groups[0].full[0];
            list.push(
                "moesr_input_bias_norm_f32",
                norm_grid(px),
                256,
                vec![
                    state.into(),
                    initial.into(),
                    normalized.into(),
                    projected.into(),
                    weights.wrapping_byte_add(first_block.norm_weight).into(),
                    weights.wrapping_byte_add(first_block.norm_bias).into(),
                    px.into(),
                ],
            )?;
            for (group_index, group) in net.groups.iter().enumerate() {
                for (i, blk) in group.full.iter().enumerate() {
                    push_conv_f32(
                        &mut list,
                        projected,
                        2 * 170,
                        normalized,
                        64,
                        blk.expand,
                        64,
                        340,
                        h,
                        w,
                    )?;
                    let gate_total = (px as usize) * 170;
                    list.push(
                        "moesr_gate_f32",
                        [blocks(gate_total), 1, 1],
                        256,
                        vec![
                            gated.into(),
                            projected.into(),
                            weights.wrapping_byte_add(blk.square.weight).into(),
                            weights.wrapping_byte_add(blk.square.bias).into(),
                            weights.wrapping_byte_add(blk.row.weight).into(),
                            weights.wrapping_byte_add(blk.row.bias).into(),
                            weights.wrapping_byte_add(blk.column.weight).into(),
                            weights.wrapping_byte_add(blk.column.bias).into(),
                            170i32.into(),
                            h.into(),
                            w.into(),
                            px.into(),
                        ],
                    )?;
                    push_conv_f32(
                        &mut list,
                        projected,
                        64,
                        gated,
                        170,
                        blk.project,
                        170,
                        CHANNELS,
                        h,
                        w,
                    )?;
                    if let Some(next) = group.full.get(i + 1) {
                        list.push(
                            "moesr_residual_norm_f32",
                            norm_grid(px),
                            256,
                            vec![
                                state.into(),
                                normalized.into(),
                                projected.into(),
                                weights.wrapping_byte_add(blk.gamma).into(),
                                weights.wrapping_byte_add(next.norm_weight).into(),
                                weights.wrapping_byte_add(next.norm_bias).into(),
                                px.into(),
                            ],
                        )?;
                    } else {
                        let total = (px as usize) * CHANNELS;
                        list.push(
                            "moesr_gated_residual_f32",
                            [blocks(total), 1, 1],
                            256,
                            vec![
                                state.into(),
                                projected.into(),
                                weights.wrapping_byte_add(blk.gamma).into(),
                                (total as i32).into(),
                            ],
                        )?;
                    }
                }
                push_conv_f32(
                    &mut list, projected, 16, state, 64, group.down, 64, 16, h, w,
                )?;
                let hh = h / 2;
                let ww = w / 2;
                let reduced_block = group.reduced[0];
                list.push(
                    "moesr_reduce_norm_f32",
                    norm_grid(red_px),
                    256,
                    vec![
                        reduced.into(),
                        normalized.into(),
                        projected.into(),
                        weights.wrapping_byte_add(reduced_block.norm_weight).into(),
                        weights.wrapping_byte_add(reduced_block.norm_bias).into(),
                        hh.into(),
                        ww.into(),
                        red_px.into(),
                    ],
                )?;
                for (i, blk) in group.reduced.iter().enumerate() {
                    push_conv_f32(
                        &mut list,
                        projected,
                        2 * 96,
                        normalized,
                        64,
                        blk.expand,
                        64,
                        192,
                        hh,
                        ww,
                    )?;
                    let gate_total = (red_px as usize) * 96;
                    list.push(
                        "moesr_gate_f32",
                        [blocks(gate_total), 1, 1],
                        256,
                        vec![
                            gated.into(),
                            projected.into(),
                            weights.wrapping_byte_add(blk.square.weight).into(),
                            weights.wrapping_byte_add(blk.square.bias).into(),
                            weights.wrapping_byte_add(blk.row.weight).into(),
                            weights.wrapping_byte_add(blk.row.bias).into(),
                            weights.wrapping_byte_add(blk.column.weight).into(),
                            weights.wrapping_byte_add(blk.column.bias).into(),
                            96i32.into(),
                            hh.into(),
                            ww.into(),
                            red_px.into(),
                        ],
                    )?;
                    push_conv_f32(
                        &mut list,
                        projected,
                        64,
                        gated,
                        96,
                        blk.project,
                        96,
                        CHANNELS,
                        hh,
                        ww,
                    )?;
                    if let Some(next) = group.reduced.get(i + 1) {
                        list.push(
                            "moesr_residual_norm_f32",
                            norm_grid(red_px),
                            256,
                            vec![
                                reduced.into(),
                                normalized.into(),
                                projected.into(),
                                weights.wrapping_byte_add(blk.gamma).into(),
                                weights.wrapping_byte_add(next.norm_weight).into(),
                                weights.wrapping_byte_add(next.norm_bias).into(),
                                red_px.into(),
                            ],
                        )?;
                    } else {
                        let total = (red_px as usize) * CHANNELS;
                        list.push(
                            "moesr_gated_residual_f32",
                            [blocks(total), 1, 1],
                            256,
                            vec![
                                reduced.into(),
                                projected.into(),
                                weights.wrapping_byte_add(blk.gamma).into(),
                                (total as i32).into(),
                            ],
                        )?;
                    }
                }
                push_conv_f32(
                    &mut list, projected, 256, reduced, 64, group.up, 64, 256, hh, ww,
                )?;
                if group_index + 1 < net.groups.len() {
                    let next_block = net.groups[group_index + 1].full[0];
                    list.push(
                        "moesr_expand_residual_norm_f32",
                        norm_grid(px),
                        256,
                        vec![
                            state.into(),
                            normalized.into(),
                            projected.into(),
                            weights.wrapping_byte_add(next_block.norm_weight).into(),
                            weights.wrapping_byte_add(next_block.norm_bias).into(),
                            h.into(),
                            w.into(),
                            px.into(),
                        ],
                    )?;
                } else {
                    let total = (px as usize) * CHANNELS;
                    list.push(
                        "moesr_expand_residual_add_f32",
                        [blocks(total), 1, 1],
                        256,
                        vec![
                            state.into(),
                            initial.into(),
                            projected.into(),
                            h.into(),
                            w.into(),
                            (total as i32).into(),
                        ],
                    )?;
                }
            }
            push_conv_f32(&mut list, projected, 48, state, 64, net.last, 64, 48, h, w)?;
            let out_h = SCALE * sh;
            let out_w = SCALE * sw;
            let out_total =
                (requested.pixels_i32() as usize) * 3 * (SCALE as usize) * (SCALE as usize);
            list.push(
                "moesr_output_rgb_f32",
                [blocks(out_total), 1, 1],
                256,
                vec![
                    output.as_ptr().into(),
                    projected.into(),
                    out_h.into(),
                    out_w.into(),
                    h.into(),
                    w.into(),
                    (out_total as i32).into(),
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

        let grid_for = |total: usize, threads: u32| -> [u32; 3] {
            [(total.div_ceil(threads as usize).max(1)) as u32, 1, 1]
        };
        let norm_grid = |pixels: i32| -> [u32; 3] { grid_for((pixels as usize) * 32, 256) };
        let push_conv = |list: &mut Launches,
                         out: *mut c_void,
                         from: *mut c_void,
                         filter: Filter,
                         cin: usize,
                         cout: usize,
                         ch: i32,
                         cw: i32|
         -> Result<()> {
            let taps = 9usize;
            if no_matmul {
                let tx = (cw as u32).div_ceil(16);
                let ty = (ch as u32).div_ceil(8);
                let use_w64 = cout > 32;
                let (name, blocks) = if use_w64 {
                    ("moesr_conv_w_1", (cout as u32).div_ceil(64))
                } else {
                    ("moesr_conv_1", (cout as u32).div_ceil(32))
                };
                list.push(
                    name,
                    [tx * ty, blocks, n as u32],
                    256,
                    vec![
                        out.into(),
                        from.into(),
                        weights.wrapping_byte_add(filter.weight).into(),
                        ch.into(),
                        cw.into(),
                        n.into(),
                        (cin as i32).into(),
                        (cin as i32).into(),
                        (cout as i32).into(),
                        (cout as i32).into(),
                        0i32.into(),
                        3i32.into(),
                    ],
                )?;
                return Ok(());
            }
            let mut offset = 0usize;
            while offset < cout {
                let local = (cout - offset).min(128);
                let out_tiles = (local + 15) / 16;
                let use_w64 = no_matmul && local % 64 == 0;
                let name = if use_w64 {
                    format!("moesr_conv_w_{out_tiles}")
                } else {
                    format!("moesr_conv_{out_tiles}")
                };
                let weight = weights.wrapping_byte_add(filter.weight + offset * taps * cin * 2);
                let (grid, threads) = if no_matmul {
                    let tx = (cw as u32).div_ceil(16);
                    let ty = (ch as u32).div_ceil(8);
                    let blocks = if use_w64 {
                        (local as u32).div_ceil(64)
                    } else {
                        (local as u32).div_ceil(32)
                    };
                    ([tx * ty, blocks, n as u32], 256)
                } else {
                    (
                        [(cw as u32).div_ceil(16), (ch as u32).div_ceil(16), n as u32],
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
                        ch.into(),
                        cw.into(),
                        n.into(),
                        (cin as i32).into(),
                        (cin as i32).into(),
                        (local as i32).into(),
                        (cout as i32).into(),
                        (offset as i32).into(),
                        3i32.into(),
                    ],
                )?;
                offset += local;
            }
            Ok(())
        };

        let push_expand_conv = |list: &mut Launches,
                                branch_out: *mut c_void,
                                gated_out: *mut c_void,
                                from: *mut c_void,
                                filter: Filter,
                                cin: usize,
                                cout: usize,
                                gated_stride: usize,
                                ch: i32,
                                cw: i32|
         -> Result<()> {
            let bias = weights.wrapping_byte_add(filter.bias);
            let weight = weights.wrapping_byte_add(filter.weight);
            list.push(
                "moesr_expand_fused_wmma",
                [(cw as u32).div_ceil(16), (ch as u32).div_ceil(16), n as u32],
                512,
                vec![
                    branch_out.into(),
                    from.into(),
                    weight.into(),
                    bias.into(),
                    gated_out.into(),
                    ch.into(),
                    cw.into(),
                    n.into(),
                    (cin as i32).into(),
                    (cin as i32).into(),
                    (cout as i32).into(),
                    (BRANCH_CHANNELS as i32).into(),
                    0i32.into(),
                    3i32.into(),
                    (gated_stride as i32).into(),
                    (BRANCH_CHANNELS as i32).into(),
                    (cout as i32).into(),
                ],
            )?;
            Ok(())
        };
        let push_gate_branch = |list: &mut Launches,
                                name: &str,
                                gated_out: *mut c_void,
                                branch_in: *mut c_void,
                                blk: Block,
                                ch: i32,
                                cw: i32,
                                pixels: i32|
         -> Result<()> {
            let tiled = name.starts_with("gate_branch_tiled");
            let blocks = if tiled {
                (cw as usize).div_ceil(16) * (ch as usize).div_ceil(16) * (n as usize)
            } else {
                (pixels as usize) * 6
            };
            let threads = if tiled { 256 } else { 64 };
            let blocks = if tiled { blocks } else { blocks.div_ceil(64) };
            list.push(
                name,
                [blocks.max(1) as u32, 1, 1],
                threads,
                vec![
                    gated_out.into(),
                    branch_in.into(),
                    weights.wrapping_byte_add(blk.expand.bias).into(),
                    weights.wrapping_byte_add(blk.square.weight).into(),
                    weights.wrapping_byte_add(blk.square.bias).into(),
                    weights.wrapping_byte_add(blk.row.weight).into(),
                    weights.wrapping_byte_add(blk.row.bias).into(),
                    weights.wrapping_byte_add(blk.column.weight).into(),
                    weights.wrapping_byte_add(blk.column.bias).into(),
                    ch.into(),
                    cw.into(),
                    pixels.into(),
                ],
            )
        };

        let pack = if fp16 { "pack_rgb_f16" } else { "pack_rgb_f32" };
        let pack_total = (px as usize) * RGB_LANES;
        list.push(
            pack,
            grid_for(pack_total, 256),
            256,
            vec![
                normalized.into(),
                input.as_ptr().into(),
                sh.into(),
                sw.into(),
                h.into(),
                w.into(),
                (pack_total as i32).into(),
            ],
        )?;
        push_conv(
            &mut list, projected, normalized, net.first, RGB_LANES, CHANNELS, h, w,
        )?;
        let first_block = net.groups[0].full[0];
        list.push(
            "input_bias_norm",
            norm_grid(px),
            256,
            vec![
                state.into(),
                initial.into(),
                normalized.into(),
                projected.into(),
                weights.wrapping_byte_add(net.first.bias).into(),
                weights.wrapping_byte_add(first_block.norm_weight).into(),
                weights.wrapping_byte_add(first_block.norm_bias).into(),
                px.into(),
            ],
        )?;

        for (group_index, group) in net.groups.iter().enumerate() {
            for (i, blk) in group.full.iter().enumerate() {
                if no_matmul {
                    push_conv(
                        &mut list,
                        projected,
                        normalized,
                        blk.expand,
                        CHANNELS,
                        FULL_EXPAND,
                        h,
                        w,
                    )?;
                    let gate_total = (px as usize) * FULL_GROUPS;
                    list.push(
                        "gate_full_nhwc",
                        grid_for(gate_total, 64),
                        64,
                        vec![
                            gated.into(),
                            projected.into(),
                            weights.wrapping_byte_add(blk.expand.bias).into(),
                            weights.wrapping_byte_add(blk.square.weight).into(),
                            weights.wrapping_byte_add(blk.square.bias).into(),
                            weights.wrapping_byte_add(blk.row.weight).into(),
                            weights.wrapping_byte_add(blk.row.bias).into(),
                            weights.wrapping_byte_add(blk.column.weight).into(),
                            weights.wrapping_byte_add(blk.column.bias).into(),
                            h.into(),
                            w.into(),
                            px.into(),
                        ],
                    )?;
                } else {
                    push_expand_conv(
                        &mut list,
                        projected,
                        gated,
                        normalized,
                        blk.expand,
                        CHANNELS,
                        FULL_EXPAND,
                        FULL_GATED,
                        h,
                        w,
                    )?;
                    push_gate_branch(
                        &mut list,
                        "gate_branch_tiled_full",
                        gated,
                        projected,
                        *blk,
                        h,
                        w,
                        px,
                    )?;
                }
                if no_matmul {
                    push_conv(
                        &mut list,
                        projected,
                        gated,
                        blk.project,
                        FULL_GATED,
                        CHANNELS,
                        h,
                        w,
                    )?;
                    if let Some(next) = group.full.get(i + 1) {
                        list.push(
                            "residual_norm_nhwc",
                            norm_grid(px),
                            256,
                            vec![
                                state.into(),
                                normalized.into(),
                                projected.into(),
                                weights.wrapping_byte_add(blk.project.bias).into(),
                                weights.wrapping_byte_add(blk.gamma).into(),
                                weights.wrapping_byte_add(next.norm_weight).into(),
                                weights.wrapping_byte_add(next.norm_bias).into(),
                                px.into(),
                            ],
                        )?;
                    } else {
                        let pairs = (px as usize) * (CHANNELS / 2);
                        list.push(
                            "gated_residual_nhwc",
                            grid_for(pairs, 256),
                            256,
                            vec![
                                state.into(),
                                projected.into(),
                                weights.wrapping_byte_add(blk.project.bias).into(),
                                weights.wrapping_byte_add(blk.gamma).into(),
                                (pairs as i32).into(),
                            ],
                        )?;
                    }
                } else if let Some(next) = group.full.get(i + 1) {
                    list.push(
                        "moesr_project_fused_norm",
                        [(w as u32).div_ceil(16), (h as u32).div_ceil(16), n as u32],
                        512,
                        vec![
                            state.into(),
                            normalized.into(),
                            gated.into(),
                            weights.wrapping_byte_add(blk.project.weight).into(),
                            weights.wrapping_byte_add(blk.project.bias).into(),
                            weights.wrapping_byte_add(blk.gamma).into(),
                            weights.wrapping_byte_add(next.norm_weight).into(),
                            weights.wrapping_byte_add(next.norm_bias).into(),
                            h.into(),
                            w.into(),
                            n.into(),
                            (FULL_GATED as i32).into(),
                        ],
                    )?;
                } else {
                    list.push(
                        "moesr_project_fused_res",
                        [(w as u32).div_ceil(16), (h as u32).div_ceil(16), n as u32],
                        512,
                        vec![
                            state.into(),
                            normalized.into(),
                            gated.into(),
                            weights.wrapping_byte_add(blk.project.weight).into(),
                            weights.wrapping_byte_add(blk.project.bias).into(),
                            weights.wrapping_byte_add(blk.gamma).into(),
                            weights.wrapping_byte_add(blk.gamma).into(),
                            weights.wrapping_byte_add(blk.gamma).into(),
                            h.into(),
                            w.into(),
                            n.into(),
                            (FULL_GATED as i32).into(),
                        ],
                    )?;
                }
            }

            push_conv(
                &mut list,
                projected,
                state,
                group.down,
                CHANNELS,
                CHANNELS / 4,
                h,
                w,
            )?;
            let hh = h / 2;
            let ww = w / 2;
            let reduced_block = group.reduced[0];
            list.push(
                "reduce_norm_nhwc",
                norm_grid(red_px),
                256,
                vec![
                    reduced.into(),
                    normalized.into(),
                    projected.into(),
                    weights.wrapping_byte_add(group.down.bias).into(),
                    weights.wrapping_byte_add(reduced_block.norm_weight).into(),
                    weights.wrapping_byte_add(reduced_block.norm_bias).into(),
                    hh.into(),
                    ww.into(),
                    red_px.into(),
                ],
            )?;

            for (i, blk) in group.reduced.iter().enumerate() {
                if no_matmul {
                    push_conv(
                        &mut list,
                        projected,
                        normalized,
                        blk.expand,
                        CHANNELS,
                        REDUCED_EXPAND,
                        hh,
                        ww,
                    )?;
                    let gate_total = (red_px as usize) * REDUCED_GROUPS;
                    list.push(
                        "gate_reduced_nhwc",
                        grid_for(gate_total, 64),
                        64,
                        vec![
                            gated.into(),
                            projected.into(),
                            weights.wrapping_byte_add(blk.expand.bias).into(),
                            weights.wrapping_byte_add(blk.square.weight).into(),
                            weights.wrapping_byte_add(blk.square.bias).into(),
                            weights.wrapping_byte_add(blk.row.weight).into(),
                            weights.wrapping_byte_add(blk.row.bias).into(),
                            weights.wrapping_byte_add(blk.column.weight).into(),
                            weights.wrapping_byte_add(blk.column.bias).into(),
                            hh.into(),
                            ww.into(),
                            red_px.into(),
                        ],
                    )?;
                } else {
                    push_expand_conv(
                        &mut list,
                        projected,
                        gated,
                        normalized,
                        blk.expand,
                        CHANNELS,
                        REDUCED_EXPAND,
                        REDUCED_GATED,
                        hh,
                        ww,
                    )?;
                    push_gate_branch(
                        &mut list,
                        "gate_branch_tiled_reduced",
                        gated,
                        projected,
                        *blk,
                        hh,
                        ww,
                        red_px,
                    )?;
                }
                if no_matmul {
                    push_conv(
                        &mut list,
                        projected,
                        gated,
                        blk.project,
                        REDUCED_GATED,
                        CHANNELS,
                        hh,
                        ww,
                    )?;
                    if let Some(next) = group.reduced.get(i + 1) {
                        list.push(
                            "residual_norm_nhwc",
                            norm_grid(red_px),
                            256,
                            vec![
                                reduced.into(),
                                normalized.into(),
                                projected.into(),
                                weights.wrapping_byte_add(blk.project.bias).into(),
                                weights.wrapping_byte_add(blk.gamma).into(),
                                weights.wrapping_byte_add(next.norm_weight).into(),
                                weights.wrapping_byte_add(next.norm_bias).into(),
                                red_px.into(),
                            ],
                        )?;
                    } else {
                        let pairs = (red_px as usize) * (CHANNELS / 2);
                        list.push(
                            "gated_residual_nhwc",
                            grid_for(pairs, 256),
                            256,
                            vec![
                                reduced.into(),
                                projected.into(),
                                weights.wrapping_byte_add(blk.project.bias).into(),
                                weights.wrapping_byte_add(blk.gamma).into(),
                                (pairs as i32).into(),
                            ],
                        )?;
                    }
                } else if let Some(next) = group.reduced.get(i + 1) {
                    list.push(
                        "moesr_project_fused_norm",
                        [(ww as u32).div_ceil(16), (hh as u32).div_ceil(16), n as u32],
                        512,
                        vec![
                            reduced.into(),
                            normalized.into(),
                            gated.into(),
                            weights.wrapping_byte_add(blk.project.weight).into(),
                            weights.wrapping_byte_add(blk.project.bias).into(),
                            weights.wrapping_byte_add(blk.gamma).into(),
                            weights.wrapping_byte_add(next.norm_weight).into(),
                            weights.wrapping_byte_add(next.norm_bias).into(),
                            hh.into(),
                            ww.into(),
                            n.into(),
                            (REDUCED_GATED as i32).into(),
                        ],
                    )?;
                } else {
                    list.push(
                        "moesr_project_fused_res",
                        [(ww as u32).div_ceil(16), (hh as u32).div_ceil(16), n as u32],
                        512,
                        vec![
                            reduced.into(),
                            normalized.into(),
                            gated.into(),
                            weights.wrapping_byte_add(blk.project.weight).into(),
                            weights.wrapping_byte_add(blk.project.bias).into(),
                            weights.wrapping_byte_add(blk.gamma).into(),
                            weights.wrapping_byte_add(blk.gamma).into(),
                            weights.wrapping_byte_add(blk.gamma).into(),
                            hh.into(),
                            ww.into(),
                            n.into(),
                            (REDUCED_GATED as i32).into(),
                        ],
                    )?;
                }
            }

            push_conv(
                &mut list,
                projected,
                reduced,
                group.up,
                CHANNELS,
                4 * CHANNELS,
                hh,
                ww,
            )?;
            if group_index + 1 < net.groups.len() {
                let next_block = net.groups[group_index + 1].full[0];
                list.push(
                    "expand_residual_norm_nhwc",
                    norm_grid(px),
                    256,
                    vec![
                        state.into(),
                        normalized.into(),
                        projected.into(),
                        weights.wrapping_byte_add(group.up.bias).into(),
                        weights.wrapping_byte_add(next_block.norm_weight).into(),
                        weights.wrapping_byte_add(next_block.norm_bias).into(),
                        h.into(),
                        w.into(),
                        px.into(),
                    ],
                )?;
            } else {
                let total = (px as usize) * CHANNELS;
                list.push(
                    "expand_residual_add_nhwc",
                    grid_for(total, 256),
                    256,
                    vec![
                        state.into(),
                        initial.into(),
                        projected.into(),
                        weights.wrapping_byte_add(group.up.bias).into(),
                        h.into(),
                        w.into(),
                        (total as i32).into(),
                    ],
                )?;
            }
        }

        push_conv(
            &mut list,
            projected,
            state,
            net.last,
            CHANNELS,
            3 * (SCALE as usize) * (SCALE as usize),
            h,
            w,
        )?;
        let out_h = SCALE * sh;
        let out_w = SCALE * sw;
        let out_total = (requested.pixels_i32() as usize) * 3 * (SCALE as usize) * (SCALE as usize);
        let output_name = if fp16 {
            "output_nhwc_f16"
        } else {
            "output_nhwc_f32"
        };
        list.push(
            output_name,
            grid_for(out_total, 256),
            256,
            vec![
                output.as_ptr().into(),
                projected.into(),
                weights.wrapping_byte_add(net.last.bias).into(),
                out_h.into(),
                out_w.into(),
                h.into(),
                w.into(),
                (out_total as i32).into(),
            ],
        )?;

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

struct MoesrHipSession {
    // Graphs retain the arena, leaf buffers, weights, and module addresses,
    // so the plans must be released before any of them.
    plans: VecDeque<(Shape, MoesrShape, HipPlan, [u64; 4])>,
    arena: Option<DeviceBuffer>,
    page_memory: PageMemory,
    stream: Stream,
    net: Network,
    weights: DeviceBuffer,
    module: Module,
    device: Device,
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
            "MoESR HIP requires FP16, mixed, or FP32 precision".into(),
        ));
    }
    if package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported MoESR model payload version".into(),
        ));
    }
    let mut reader = BinaryReader::new(package.section(1));
    for &expected in &CONFIGURATION {
        if reader.read_u32()? != expected {
            return Err(InferError::InvalidArgument(
                "Unsupported MoESR architecture".into(),
            ));
        }
    }
    if reader.remaining_len() != 0 || package.section(4).len() != 32 {
        return Err(InferError::InvalidArgument("Invalid MoESR metadata".into()));
    }
    if let Some(name) = options.kernel_options.keys().next() {
        return Err(InferError::InvalidArgument(format!(
            "Invalid MoESR kernel option: {name}"
        )));
    }
    let source = Network::new(false, false);
    let data = package.section(3);
    if !package.section(2).is_empty() || data.len() != source.bytes {
        return Err(InferError::InvalidArgument(
            "Invalid MoESR weight layout".into(),
        ));
    }
    let fp32 = options.precision == Precision::Fp32;
    let (net, packed) = if fp32 {
        let net = Network::fp32();
        let packed = pack_fp32_weights(&source, &net, data);
        (net, packed)
    } else {
        let net = Network::new(true, false);
        let packed = device_weights(&source, &net, data, false, false);
        (net, packed)
    };
    let device = Device::open(options.device_id).map_err(hip_error)?;
    let module = Module::moesr(device).map_err(hip_error)?;
    let mut weights = DeviceBuffer::new(device, packed.len()).map_err(hip_error)?;
    weights.upload(&packed).map_err(hip_error)?;
    let stream = Stream::new(device).map_err(hip_error)?;
    Ok(Box::new(MoesrHipSession {
        plans: VecDeque::new(),
        arena: None,
        page_memory: PageMemory::default(),
        stream,
        net,
        weights,
        module,
        device,
        fp16: options.precision == Precision::Fp16,
        fp32,
    }))
}

impl MoesrHipSession {
    fn prepare(&mut self, shape: Shape) -> Result<MoesrShape> {
        let requested = checked_shape(shape)?;
        if let Some(index) = self.plans.iter().position(|entry| entry.0 == shape) {
            let entry = self.plans.remove(index).expect("cached plan index");
            self.plans.push_front(entry);
            return Ok(requested);
        }
        self.stream.synchronize().map_err(hip_error)?;
        let layout = arena_layout(requested, self.module.no_matmul(), self.fp32);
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
        if self.plans.len() == 2 {
            self.plans.pop_back();
        }
        let plan = HipPlan::capture(self, requested)?;
        let io = requested.rgb_bytes(self.fp16) * (1 + (SCALE as u64) * (SCALE as u64));
        let buffers = [self.net.bytes as u64, layout.bytes as u64, 0, io];
        self.plans.push_front((shape, requested, plan, buffers));
        Ok(requested)
    }
}

impl Drop for MoesrHipSession {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

impl HipTilerSession for MoesrHipSession {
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
        let plan = &mut self.plans.front_mut().expect("prepared MoESR HIP plan").2;
        (plan.input_ptr(), plan.output_ptr())
    }

    fn page_enqueue(&mut self) -> Result<()> {
        let stream = &self.stream;
        let plan = &mut self.plans.front_mut().expect("prepared MoESR HIP plan").2;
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

impl KernelSession for MoesrHipSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "moesr",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 2,
            minimum: 2,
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
        let input = checked_shape(shape)?;
        let mut io = self.tensors();
        io.input.shape = shape;
        io.input.bytes = input.rgb_bytes(self.fp16) as u64;
        let s = SCALE as u32;
        let [n, _, h, w] = shape.dimensions;
        io.output.shape = Shape::nchw(n, 3, s * h, s * w);
        io.output.bytes = io.input.bytes * (SCALE as u64) * (SCALE as u64);
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let input = checked_shape(shape)?;
        let layout = arena_layout(input, self.module.no_matmul(), self.fp32);
        let (free, total) = self.device.memory().map_err(hip_error)?;
        let io = if self.plans.front().is_some_and(|entry| entry.0 == shape) {
            input.rgb_bytes(self.fp16) * (1 + (SCALE as u64) * (SCALE as u64))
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
        let in_bytes = requested.rgb_bytes(self.fp16) as usize;
        let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
        let entry = self.plans.front_mut().expect("prepared MoESR HIP plan");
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
            "MoESR NHWC FP32 (HIP)".into()
        } else if self.fp16 {
            "MoESR NHWC FP16 (HIP)".into()
        } else {
            "MoESR NHWC mixed precision (HIP)".into()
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
            return Err(InferError::InvalidArgument("zero MoESR launch grid".into()));
        }
        let kernel = if let Some(&kernel) = self.kernels.get(name) {
            kernel
        } else {
            let symbol = CString::new(name).expect("MoESR kernel symbol");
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
