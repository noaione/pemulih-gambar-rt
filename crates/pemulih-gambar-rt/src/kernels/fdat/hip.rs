//! FDAT HIP adapter for the NHWC FP16/mixed half-storage path.

use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::ptr;

use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::schema::FdatLayoutSpec;
use pemulih_gambar_common::{
    ModelFamily, ModelInfo, ModelPackage, Precision, Shape, TilingConstraints, TilingOptions,
};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_hip::{Device, DeviceBuffer, GraphExec, Kernel, Module, Stream};

use super::layout::Network;
use super::{FdatShape, GRAM_SPLITS, RGB_LANES, SUPPORTED_HEADS, UP1_LANES, minimum_size};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::hip_common::HipArg as Arg;
use crate::kernels::hip_page::{self, HipTilerSession, PageMemory};
use crate::kernels::hip_staging::HostStaging;
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

fn cdiv(a: usize, b: usize) -> u32 {
    (a.div_ceil(b).max(1)) as u32
}

fn grid_x(a: usize, threads: usize) -> [u32; 3] {
    [cdiv(a, threads), 1, 1]
}

fn depthwise_grid(h: i32, w: i32, batch: i32, channels: i32) -> [u32; 3] {
    [
        cdiv(channels as usize, 64),
        cdiv(w as usize, 16),
        (batch as usize * (h as usize).div_ceil(16)) as u32,
    ]
}

struct Layout {
    in_packed: usize,
    res: usize,
    x: usize,
    qkv: usize,
    norm: usize,
    branch: usize,
    kbuf: usize,
    vbuf: usize,
    conv_out: usize,
    proj: usize,
    hidden: usize,
    mix: usize,
    gram: usize,
    attn: usize,
    sums: usize,
    cmap: usize,
    up0: usize,
    up0_raw: usize,
    up1: usize,
    up1_raw: usize,
    last: usize,
    bytes: usize,
}

fn arena_layout(net: &Network, shape: FdatShape, fp16: bool, fp32: bool) -> Layout {
    if fp32 {
        let heads = net.spec.heads as usize;
        let slots = net.slots;
        let n = shape.n as usize;
        let tokens = shape.tokens();
        let plane = tokens * slots * 4;
        let mut end = 0usize;
        let mut take = |size: usize| -> usize {
            let offset = end.next_multiple_of(256);
            end = offset + size;
            offset
        };
        let in_packed = take(tokens * net.in_lanes * 4);
        let res = take(tokens * slots * 4);
        let x = take(tokens * slots * 4);
        let qkv = take(4 * plane);
        let gram = take(n * heads * GRAM_SPLITS * 960 * 4);
        let attn = take(n * heads * 900 * 4);
        let sums = take(n * slots * 4);
        let cmap = take(n * slots * 4);
        let up0 = take(4 * plane);
        let up0_raw = take(4 * plane);
        let rgb_plane = 16 * tokens * RGB_LANES * 4;
        let up1_raw = take(tokens * 16 * UP1_LANES * 4);
        let up1 = take(rgb_plane);
        let last = take(rgb_plane);
        return Layout {
            in_packed,
            res,
            x,
            qkv,
            norm: qkv,
            branch: qkv,
            kbuf: qkv,
            vbuf: qkv,
            conv_out: qkv + plane,
            proj: qkv + 2 * plane,
            hidden: qkv,
            mix: qkv,
            gram,
            attn,
            sums,
            cmap,
            up0,
            up0_raw,
            up1,
            up1_raw,
            last,
            bytes: end.max(256),
        };
    }
    let heads = net.spec.heads as usize;
    let slots = net.slots;
    let n = shape.n as usize;
    let tokens = shape.tokens();
    let wide = if fp16 { 2 } else { 4 };
    let mut end = 0usize;
    let mut take = |size: usize| -> usize {
        let offset = end.next_multiple_of(256);
        end = offset + size;
        offset
    };
    let in_packed = take(tokens * net.in_lanes * 2);
    let sums = take(n * slots * 4);
    let cmap = take(n * slots * 4);
    let gram = take(n * heads * GRAM_SPLITS * 960 * 4);
    let attn = take(n * heads * 900 * 4);
    let plane = tokens * slots * 2;
    let qkv = take(plane);
    let norm = take(plane);
    let plane_aligned = plane.next_multiple_of(256);
    // kbuf and vbuf alias conv_out and each other. The FP32 projection buffer
    // becomes the two half hidden planes, so the fused fc2 window kernel can
    // read hidden while writing QKV, and mix uses the dead k/v planes.
    let kbuf = take(2 * plane_aligned);
    let vbuf = kbuf + plane_aligned;
    let branch = take(plane);
    let proj = take(tokens * slots * 4);
    let hidden = proj;
    let mix = kbuf;
    let conv_out = kbuf;
    let x = take(tokens * slots * wide);
    let res = take(tokens * slots * wide);
    let rgb_plane = 16 * tokens * RGB_LANES * 2;
    let mut tail = x;
    let mut take_tail = |size: usize| -> usize {
        let offset = tail.next_multiple_of(256);
        tail = offset + size;
        offset
    };
    let up0 = take_tail(4 * tokens * slots * 2);
    let up1 = take_tail(rgb_plane);
    let last = take_tail(rgb_plane);
    Layout {
        in_packed,
        res,
        x,
        qkv,
        norm,
        branch,
        kbuf,
        vbuf,
        conv_out,
        proj,
        hidden,
        mix,
        gram,
        attn,
        sums,
        cmap,
        up0,
        up0_raw: up0,
        up1,
        up1_raw: up1,
        last,
        bytes: end.max(tail).next_multiple_of(256).max(256),
    }
}

struct Op<'m> {
    kernel: Kernel<'m>,
    grid: [u32; 3],
    threads: u32,
    args: Vec<Arg>,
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

    fn push(&mut self, name: &str, grid: [u32; 3], threads: u32, args: Vec<Arg>) -> Result<()> {
        if grid.contains(&0) {
            return Err(InferError::InvalidArgument("zero FDAT launch grid".into()));
        }
        let kernel = if let Some(&kernel) = self.kernels.get(name) {
            kernel
        } else {
            let symbol = CString::new(name).expect("FDAT kernel symbol");
            let kernel = self.module.kernel(&symbol).map_err(InferError::from)?;
            self.kernels.insert(name.into(), kernel);
            kernel
        };
        self.ops.push(Op {
            kernel,
            grid,
            threads,
            args,
        });
        Ok(())
    }

    fn enqueue(&mut self, stream: &Stream) -> pemulih_gambar_hip::Result<()> {
        let mut params = Vec::new();
        for op in &mut self.ops {
            params.clear();
            params.extend(op.args.iter_mut().map(Arg::as_param));
            // SAFETY: Every launch matches its declared kernel signature and the
            // captured allocations stay live for the lifetime of the graph.
            unsafe { stream.launch(op.kernel, op.grid, [op.threads, 1, 1], &mut params)? };
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn push_conv_f32<'m>(
    list: &mut Launches<'m>,
    weights: *mut c_void,
    out: *mut c_void,
    out_stride: i32,
    input: *mut c_void,
    in_stride: i32,
    weight_offset: usize,
    bias: Option<usize>,
    shape: FdatShape,
    h: i32,
    w: i32,
    cin: i32,
    cout: i32,
    kh: i32,
    kw: i32,
    groups: i32,
) -> Result<()> {
    let sites = shape.n as usize * h as usize * w as usize;
    let cout_g = cout / groups;
    let blocks_per_group = (cout_g + 31) / 32;
    let grid = [cdiv(sites, 64), (groups * blocks_per_group) as u32, 1];
    let bias = bias.map_or(ptr::null_mut(), |offset| weights.wrapping_byte_add(offset));
    list.push(
        "pgrt_f32_conv_nhwc",
        grid,
        256,
        vec![
            Arg::Address(out),
            Arg::Address(input),
            Arg::Address(weights.wrapping_byte_add(weight_offset)),
            Arg::Address(bias),
            Arg::Int(shape.n),
            Arg::Int(h),
            Arg::Int(w),
            Arg::Int(cin),
            Arg::Int(cout),
            Arg::Int(kh),
            Arg::Int(kw),
            Arg::Int(groups),
            Arg::Int(in_stride),
            Arg::Int(0),
            Arg::Int(out_stride),
            Arg::Int(0),
            Arg::Int(0),
        ],
    )
}

fn conv3_kernel(no_matmul: bool, cout: usize) -> (&'static str, usize) {
    if no_matmul {
        return ("fdat_conv3", 64);
    }
    match cout {
        128 => ("fdat_conv3_8", 128),
        192 => ("fdat_conv3_6", 96),
        8 => ("fdat_conv3_1", 16),
        _ => ("fdat_conv3", 64),
    }
}

#[allow(clippy::too_many_arguments)]
fn push_conv3<'m>(
    list: &mut Launches<'m>,
    out: *mut c_void,
    input: *mut c_void,
    weight: *mut c_void,
    h: i32,
    w: i32,
    batch: i32,
    in_stride: i32,
    cin: i32,
    cout: i32,
    out_stride: i32,
) -> Result<()> {
    let (name, filters) = conv3_kernel(list.no_matmul, cout as usize);
    let sites = batch as usize * h as usize * w as usize;
    list.push(
        name,
        [cdiv(sites, 64), cdiv(cout as usize, filters), 1],
        128,
        vec![
            Arg::Address(out),
            Arg::Address(input),
            Arg::Address(weight),
            Arg::Int(h),
            Arg::Int(w),
            Arg::Int(batch),
            Arg::Int(in_stride),
            Arg::Int(cin),
            Arg::Int(cout),
            Arg::Int(out_stride),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
fn push_gemm_f32<'m>(
    list: &mut Launches<'m>,
    weights: *mut c_void,
    out: *mut c_void,
    out_stride: i32,
    input: *mut c_void,
    in_stride: i32,
    weight_offset: usize,
    tokens: i32,
    cin: i32,
    cout: i32,
    accumulate: bool,
) -> Result<()> {
    list.push(
        "pgrt_f32_gemm",
        [cdiv(tokens as usize, 64), cdiv(cout as usize, 32), 1],
        256,
        vec![
            Arg::Address(out),
            Arg::Address(input),
            Arg::Address(weights.wrapping_byte_add(weight_offset)),
            Arg::Address(ptr::null_mut()),
            Arg::Int(tokens),
            Arg::Int(in_stride),
            Arg::Int(cin),
            Arg::Int(cout),
            Arg::Int(out_stride),
            Arg::Int(0),
            Arg::Int(0),
            Arg::Int(i32::from(accumulate)),
            Arg::Int(0),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
fn build_launches_fp32<'m>(
    module: &'m Module,
    net: &Network,
    weights: *mut c_void,
    arena: &DeviceBuffer,
    layout: &Layout,
    input: *mut c_void,
    output: *mut c_void,
    shape: FdatShape,
) -> Result<Launches<'m>> {
    let mut list = Launches::new(module);
    let heads = net.spec.heads as i32;
    let slots = net.slots;
    let slots_i = slots as i32;
    let in_lanes = net.in_lanes;
    let n = shape.n;
    let h = shape.h;
    let w = shape.w;
    let fh = shape.fh;
    let fw = shape.fw;
    let tokens = shape.tokens();
    let tokens_i = tokens as i32;
    let area = shape.area();
    let area_i = area as i32;
    let count = tokens * slots;
    let count_i = count as i32;
    let plane = tokens * slots * 4;
    let square = slots * slots * 4;
    let aim = net.spec.aim_dim as i32;
    let unshuffle = net.spec.unshuffle as i32;

    let wptr = |offset: usize| -> *mut c_void { weights.wrapping_byte_add(offset) };
    let ap = |offset: usize| -> *mut c_void { arena.at(offset) };
    let null = ptr::null_mut::<c_void>();

    let in_packed = ap(layout.in_packed);
    let res = ap(layout.res);
    let x = ap(layout.x);
    let qkv = ap(layout.qkv);
    let q = qkv;
    let k = qkv.wrapping_byte_add(plane);
    let v = qkv.wrapping_byte_add(2 * plane);
    let nplane = qkv.wrapping_byte_add(3 * plane);
    let [gram, attn, sums, cmap] = [layout.gram, layout.attn, layout.sums, layout.cmap].map(ap);
    let [up0, up0_raw, up1, up1_raw, last] = [
        layout.up0,
        layout.up0_raw,
        layout.up1,
        layout.up1_raw,
        layout.last,
    ]
    .map(ap);

    let depthwise_grid = |planes: i32| -> [u32; 3] {
        [
            (planes * (slots_i / 64)) as u32,
            cdiv(fw as usize, 8),
            (n as usize * (fh as usize).div_ceil(8)) as u32,
        ]
    };

    list.push(
        "fdat_f32_pack",
        grid_x(tokens * in_lanes, 256),
        256,
        vec![
            Arg::Address(in_packed),
            Arg::Address(input),
            Arg::Int(n),
            Arg::Int(h),
            Arg::Int(w),
            Arg::Int(fh),
            Arg::Int(fw),
            Arg::Int(unshuffle),
            Arg::Int(in_lanes as i32),
        ],
    )?;
    push_conv_f32(
        &mut list,
        weights,
        x,
        slots_i,
        in_packed,
        in_lanes as i32,
        net.first_w,
        None,
        shape,
        fh,
        fw,
        in_lanes as i32,
        slots_i,
        3,
        3,
        1,
    )?;
    list.push(
        "fdat_f32_sum",
        grid_x(count, 256),
        256,
        vec![
            Arg::Address(res),
            Arg::Address(x),
            Arg::Address(null),
            Arg::Address(wptr(net.first_b)),
            Arg::Int(count_i),
            Arg::Int(slots_i),
        ],
    )?;

    for (group_index, group) in net.groups.iter().enumerate() {
        let first_block = &group.blocks[0];
        let conv = if group_index == 0 { null } else { k };
        list.push(
            "fdat_f32_norm",
            grid_x(tokens, 8),
            256,
            vec![
                Arg::Address(nplane),
                Arg::Address(res),
                Arg::Address(conv),
                Arg::Address(wptr(first_block.norm1[0])),
                Arg::Address(wptr(first_block.norm1[1])),
                Arg::Int(tokens_i),
                Arg::Int(heads),
            ],
        )?;
        for part in 0..3usize {
            let out = [q, k, v][part];
            push_gemm_f32(
                &mut list,
                weights,
                out,
                slots_i,
                nplane,
                slots_i,
                first_block.qkv + part * square,
                tokens_i,
                slots_i,
                slots_i,
                false,
            )?;
        }
        for (block_index, block) in group.blocks.iter().enumerate() {
            if block.spatial {
                let windows = (fh as usize).div_ceil(8) * (fw as usize).div_ceil(8);
                list.push(
                    "fdat_f32_spatial",
                    [windows as u32, heads as u32, n as u32],
                    64,
                    vec![
                        Arg::Address(qkv),
                        Arg::Address(wptr(block.table)),
                        Arg::Int(n),
                        Arg::Int(fh),
                        Arg::Int(fw),
                        Arg::Int(heads),
                    ],
                )?;
                list.push(
                    "fdat_zero",
                    grid_x(n as usize * slots, 256),
                    256,
                    vec![Arg::Address(sums), Arg::Int((n as usize * slots) as i32)],
                )?;
                list.push(
                    "fdat_f32_depthwise",
                    depthwise_grid(1),
                    256,
                    vec![
                        Arg::Address(k),
                        Arg::Address(nplane),
                        Arg::Address(wptr(block.branch)),
                        Arg::Address(sums),
                        Arg::Int(n),
                        Arg::Int(fh),
                        Arg::Int(fw),
                        Arg::Int(slots_i),
                        Arg::Int(1),
                        Arg::Int(1),
                    ],
                )?;
                list.push(
                    "fdat_f32_channel_map",
                    [n as u32, 1, 1],
                    256,
                    vec![
                        Arg::Address(cmap),
                        Arg::Address(sums),
                        Arg::Address(wptr(block.gate[0])),
                        Arg::Address(wptr(block.gate[1])),
                        Arg::Int(n),
                        Arg::Int(slots_i),
                        Arg::Int(aim),
                        Arg::Int(area_i),
                    ],
                )?;
            } else {
                list.push(
                    "fdat_f32_gram",
                    [GRAM_SPLITS as u32, heads as u32, n as u32],
                    256,
                    vec![
                        Arg::Address(gram),
                        Arg::Address(qkv),
                        Arg::Int(n),
                        Arg::Int(heads),
                        Arg::Int(area_i),
                    ],
                )?;
                list.push(
                    "fdat_f32_channel_softmax",
                    [(30 * heads) as u32, n as u32, 1],
                    32,
                    vec![
                        Arg::Address(attn),
                        Arg::Address(gram),
                        Arg::Address(wptr(block.table)),
                        Arg::Int(heads),
                    ],
                )?;
                list.push(
                    "fdat_f32_channel_apply",
                    [cdiv(area, 128), heads as u32, n as u32],
                    256,
                    vec![
                        Arg::Address(qkv),
                        Arg::Address(attn),
                        Arg::Int(n),
                        Arg::Int(heads),
                        Arg::Int(area_i),
                    ],
                )?;
                list.push(
                    "fdat_f32_depthwise",
                    depthwise_grid(1),
                    256,
                    vec![
                        Arg::Address(k),
                        Arg::Address(nplane),
                        Arg::Address(wptr(block.branch)),
                        Arg::Address(null),
                        Arg::Int(n),
                        Arg::Int(fh),
                        Arg::Int(fw),
                        Arg::Int(slots_i),
                        Arg::Int(1),
                        Arg::Int(1),
                    ],
                )?;
            }
            // Project the attention output into the third plane.
            push_gemm_f32(
                &mut list,
                weights,
                v,
                slots_i,
                q,
                slots_i,
                block.proj_w,
                tokens_i,
                slots_i,
                slots_i,
                false,
            )?;
            let x_in = if block_index == 0 { res } else { x };
            let gate = if block.spatial {
                cmap
            } else {
                wptr(block.gate[0])
            };
            list.push(
                "fdat_f32_residual",
                grid_x(tokens, 8),
                256,
                vec![
                    Arg::Address(x),
                    Arg::Address(x_in),
                    Arg::Address(v),
                    Arg::Address(wptr(block.proj_b)),
                    Arg::Address(k),
                    Arg::Address(gate),
                    Arg::Address(nplane),
                    Arg::Address(wptr(block.norm2[0])),
                    Arg::Address(wptr(block.norm2[1])),
                    Arg::Int(tokens_i),
                    Arg::Int(area_i),
                    Arg::Int(heads),
                    Arg::Int(i32::from(block.spatial)),
                ],
            )?;
            for part in 0..2usize {
                let out = if part == 0 { q } else { k };
                push_gemm_f32(
                    &mut list,
                    weights,
                    out,
                    slots_i,
                    nplane,
                    slots_i,
                    block.fc1 + part * square,
                    tokens_i,
                    slots_i,
                    slots_i,
                    false,
                )?;
            }
            list.push(
                "fdat_f32_depthwise",
                depthwise_grid(2),
                256,
                vec![
                    Arg::Address(v),
                    Arg::Address(qkv),
                    Arg::Address(wptr(block.smix)),
                    Arg::Address(null),
                    Arg::Int(n),
                    Arg::Int(fh),
                    Arg::Int(fw),
                    Arg::Int(slots_i),
                    Arg::Int(2),
                    Arg::Int(0),
                ],
            )?;
            for part in 0..2usize {
                let input = if part == 0 { v } else { nplane };
                push_gemm_f32(
                    &mut list,
                    weights,
                    x,
                    slots_i,
                    input,
                    slots_i,
                    block.fc2 + part * square,
                    tokens_i,
                    slots_i,
                    slots_i,
                    true,
                )?;
            }
            if let Some(next) = group.blocks.get(block_index + 1) {
                list.push(
                    "fdat_f32_norm",
                    grid_x(tokens, 8),
                    256,
                    vec![
                        Arg::Address(nplane),
                        Arg::Address(x),
                        Arg::Address(null),
                        Arg::Address(wptr(next.norm1[0])),
                        Arg::Address(wptr(next.norm1[1])),
                        Arg::Int(tokens_i),
                        Arg::Int(heads),
                    ],
                )?;
                for part in 0..3usize {
                    let out = [q, k, v][part];
                    push_gemm_f32(
                        &mut list,
                        weights,
                        out,
                        slots_i,
                        nplane,
                        slots_i,
                        next.qkv + part * square,
                        tokens_i,
                        slots_i,
                        slots_i,
                        false,
                    )?;
                }
            }
        }
        push_conv_f32(
            &mut list, weights, k, slots_i, x, slots_i, group.conv, None, shape, fh, fw, slots_i,
            slots_i, 3, 3, 1,
        )?;
    }

    list.push(
        "fdat_f32_sum",
        grid_x(count, 256),
        256,
        vec![
            Arg::Address(q),
            Arg::Address(k),
            Arg::Address(res),
            Arg::Address(null),
            Arg::Int(count_i),
            Arg::Int(slots_i),
        ],
    )?;
    push_conv_f32(
        &mut list,
        weights,
        k,
        slots_i,
        q,
        slots_i,
        net.after_w,
        None,
        shape,
        fh,
        fw,
        slots_i,
        slots_i,
        3,
        3,
        1,
    )?;
    push_conv_f32(
        &mut list,
        weights,
        x,
        slots_i,
        in_packed,
        in_lanes as i32,
        net.first_w,
        None,
        shape,
        fh,
        fw,
        in_lanes as i32,
        slots_i,
        3,
        3,
        1,
    )?;
    list.push(
        "fdat_f32_sum",
        grid_x(count, 256),
        256,
        vec![
            Arg::Address(x),
            Arg::Address(k),
            Arg::Address(x),
            Arg::Address(wptr(net.first_b)),
            Arg::Int(count_i),
            Arg::Int(slots_i),
        ],
    )?;

    // First transposed convolution and shuffle with exact GELU.
    push_conv_f32(
        &mut list,
        weights,
        up0_raw,
        4 * slots_i,
        x,
        slots_i,
        net.up0_w,
        None,
        shape,
        fh,
        fw,
        slots_i,
        4 * slots_i,
        3,
        3,
        1,
    )?;
    list.push(
        "fdat_f32_shuffle",
        grid_x(4 * n as usize * fh as usize * fw as usize * slots, 256),
        256,
        vec![
            Arg::Address(up0),
            Arg::Address(up0_raw),
            Arg::Address(wptr(net.up0_b)),
            Arg::Int(n),
            Arg::Int(fh),
            Arg::Int(fw),
            Arg::Int(slots_i),
            Arg::Int(slots_i),
            Arg::Int(1),
        ],
    )?;
    let h2 = 2 * fh;
    let w2 = 2 * fw;
    push_conv_f32(
        &mut list,
        weights,
        up1_raw,
        4 * UP1_LANES as i32,
        up0,
        slots_i,
        net.up1_w,
        None,
        shape,
        h2,
        w2,
        slots_i,
        4 * UP1_LANES as i32,
        3,
        3,
        1,
    )?;
    list.push(
        "fdat_f32_shuffle",
        grid_x(4 * n as usize * h2 as usize * w2 as usize * RGB_LANES, 256),
        256,
        vec![
            Arg::Address(up1),
            Arg::Address(up1_raw),
            Arg::Address(wptr(net.up1_b)),
            Arg::Int(n),
            Arg::Int(h2),
            Arg::Int(w2),
            Arg::Int(UP1_LANES as i32),
            Arg::Int(RGB_LANES as i32),
            Arg::Int(0),
        ],
    )?;
    let h4 = 2 * h2;
    let w4 = 2 * w2;
    push_conv_f32(
        &mut list,
        weights,
        last,
        RGB_LANES as i32,
        up1,
        RGB_LANES as i32,
        net.last_w,
        None,
        shape,
        h4,
        w4,
        RGB_LANES as i32,
        RGB_LANES as i32,
        3,
        3,
        1,
    )?;
    let scale = net.spec.scale as i32;
    let oh = h * scale;
    let ow = w * scale;
    let output_pixels = n as usize * oh as usize * ow as usize;
    list.push(
        "fdat_f32_unpack",
        grid_x(output_pixels, 256),
        256,
        vec![
            Arg::Address(output),
            Arg::Address(last),
            Arg::Address(wptr(net.last_b)),
            Arg::Int(n),
            Arg::Int(h4),
            Arg::Int(w4),
            Arg::Int(oh),
            Arg::Int(ow),
        ],
    )?;
    Ok(list)
}

#[allow(clippy::too_many_arguments)]
fn build_launches<'m>(
    module: &'m Module,
    net: &Network,
    weights: *mut c_void,
    arena: &DeviceBuffer,
    layout: &Layout,
    input: *mut c_void,
    output: *mut c_void,
    shape: FdatShape,
    fp16: bool,
    fp32: bool,
) -> Result<Launches<'m>> {
    if fp32 {
        return build_launches_fp32(module, net, weights, arena, layout, input, output, shape);
    }
    let mut list = Launches::new(module);
    let heads = net.spec.heads as i32;
    let slots = net.slots as i32;
    let slots_us = net.slots;
    let in_lanes = net.in_lanes as i32;
    let in_lanes_us = net.in_lanes;
    let n = shape.n;
    let h = shape.h;
    let w = shape.w;
    let fh = shape.fh;
    let fw = shape.fw;
    let scale = net.spec.scale as i32;
    let fp16i = i32::from(fp16);
    let tokens = shape.tokens();
    let tokens_i = tokens as i32;
    let area = shape.area();
    let area_i = area as i32;
    let count = tokens * slots_us;
    let count_i = count as i32;
    let square_bytes = slots_us * slots_us * 2;
    let unshuffle = net.spec.unshuffle as i32;
    let aim = net.spec.aim_dim as i32;
    let use_mega = !list.no_matmul;
    let mega_threads = (heads as u32) * 64;

    let wptr = |offset: usize| -> *mut c_void { weights.wrapping_byte_add(offset) };
    let ap = |offset: usize| -> *mut c_void { arena.at(offset) };
    let null = ptr::null_mut::<c_void>();

    let [in_packed, res, x, qkv, norm, branch, kbuf, vbuf, conv_out] = [
        layout.in_packed,
        layout.res,
        layout.x,
        layout.qkv,
        layout.norm,
        layout.branch,
        layout.kbuf,
        layout.vbuf,
        layout.conv_out,
    ]
    .map(ap);
    let [proj, hidden, mix] = [layout.proj, layout.hidden, layout.mix].map(ap);
    let [gram, attn, sums, cmap] = [layout.gram, layout.attn, layout.sums, layout.cmap].map(ap);
    let [up0, up1, last] = [layout.up0, layout.up1, layout.last].map(ap);

    let push = |list: &mut Launches<'m>,
                name: &str,
                grid: [u32; 3],
                threads: u32,
                args: Vec<Arg>|
     -> Result<()> { list.push(name, grid, threads, args) };

    let pack_count = tokens * in_lanes_us;
    push(
        &mut list,
        "fdat_pack",
        grid_x(pack_count, 256),
        256,
        vec![
            Arg::Address(in_packed),
            Arg::Address(input),
            Arg::Int(n),
            Arg::Int(h),
            Arg::Int(w),
            Arg::Int(fh),
            Arg::Int(fw),
            Arg::Int(unshuffle),
            Arg::Int(in_lanes),
            Arg::Int(fp16i),
        ],
    )?;

    let scalar_kernels = list.no_matmul;
    let out_tiles = |cout: i32| -> usize {
        if cout % 128 == 0 {
            8
        } else if cout % 96 == 0 {
            6
        } else {
            4
        }
    };
    let gemm_grid = |cout: i32| -> [u32; 3] {
        let tiles = out_tiles(cout);
        [cdiv(tokens, 64), cdiv(cout as usize, 16 * tiles), 1]
    };
    let gemm_threads = 128u32;

    push_conv3(
        &mut list,
        x,
        in_packed,
        wptr(net.first_w),
        fh,
        fw,
        n,
        in_lanes,
        in_lanes,
        slots,
        slots,
    )?;
    push(
        &mut list,
        "fdat_init_res",
        grid_x(count, 256),
        256,
        vec![
            Arg::Address(res),
            Arg::Address(x),
            Arg::Address(wptr(net.first_b)),
            Arg::Int(count_i),
            Arg::Int(slots),
            Arg::Int(fp16i),
        ],
    )?;

    for (group_index, group) in net.groups.iter().enumerate() {
        let first_block = &group.blocks[0];
        let conv_prev = if group_index == 0 { null } else { conv_out };
        if use_mega {
            push(
                &mut list,
                &format!("fdat_ln_qkv_h{heads}"),
                [cdiv(tokens, 64), 1, 1],
                mega_threads,
                vec![
                    Arg::Address(res),
                    Arg::Address(conv_prev),
                    Arg::Address(norm),
                    Arg::Address(qkv),
                    Arg::Address(kbuf),
                    Arg::Address(vbuf),
                    Arg::Address(wptr(first_block.qkv)),
                    Arg::Address(wptr(first_block.norm1[0])),
                    Arg::Address(wptr(first_block.norm1[1])),
                    Arg::Int(tokens_i),
                    Arg::Int(fp16i),
                ],
            )?;
        } else {
            push(
                &mut list,
                "fdat_add_conv_norm",
                grid_x(tokens, 8),
                256,
                vec![
                    Arg::Address(res),
                    Arg::Address(conv_prev),
                    Arg::Address(norm),
                    Arg::Address(wptr(first_block.norm1[0])),
                    Arg::Address(wptr(first_block.norm1[1])),
                    Arg::Int(tokens_i),
                    Arg::Int(heads),
                    Arg::Int(fp16i),
                ],
            )?;
        }

        for (block_index, block) in group.blocks.iter().enumerate() {
            let slots_tiles = out_tiles(slots);
            let gemm_h_name = format!("fdat_gemm_h_{slots_tiles}");
            let gemm_f32_name = format!("fdat_gemm_f32_{slots_tiles}");
            let gemm_pair_name = format!("fdat_gemm_f32_pair_{slots_tiles}");
            if !use_mega {
                for (part, plane) in [qkv, kbuf, vbuf].into_iter().enumerate() {
                    push(
                        &mut list,
                        &gemm_h_name,
                        gemm_grid(slots),
                        gemm_threads,
                        vec![
                            Arg::Address(plane),
                            Arg::Address(norm),
                            Arg::Address(wptr(block.qkv + part * square_bytes)),
                            Arg::Int(tokens_i),
                            Arg::Int(slots),
                            Arg::Int(slots),
                            Arg::Int(slots),
                            Arg::Int(slots),
                        ],
                    )?;
                }
            }
            let do_sums = i32::from(block.spatial);
            if block.spatial {
                push(
                    &mut list,
                    "fdat_zero",
                    grid_x(n as usize * slots_us, 256),
                    256,
                    vec![Arg::Address(sums), Arg::Int((n as usize * slots_us) as i32)],
                )?;
            }
            push(
                &mut list,
                "fdat_depthwise",
                depthwise_grid(fh, fw, n, slots),
                256,
                vec![
                    Arg::Address(branch),
                    Arg::Address(norm),
                    Arg::Address(wptr(block.branch)),
                    Arg::Address(sums),
                    Arg::Int(n),
                    Arg::Int(fh),
                    Arg::Int(fw),
                    Arg::Int(slots),
                    Arg::Int(slots),
                    Arg::Int(1),
                    Arg::Int(do_sums),
                ],
            )?;
            if block.spatial {
                let windows = (fh as usize).div_ceil(8) * (fw as usize).div_ceil(8);
                let attn_threads = if list.no_matmul {
                    64
                } else {
                    128 * heads as u32
                };
                let attn_grid_y = if list.no_matmul { heads as usize } else { 1 };
                push(
                    &mut list,
                    "fdat_spatial_attn",
                    [windows as u32, attn_grid_y as u32, n as u32],
                    attn_threads,
                    vec![
                        Arg::Address(qkv),
                        Arg::Address(kbuf),
                        Arg::Address(vbuf),
                        Arg::Address(wptr(block.table)),
                        Arg::Int(n),
                        Arg::Int(fh),
                        Arg::Int(fw),
                        Arg::Int(slots),
                        Arg::Int(heads),
                    ],
                )?;
                push(
                    &mut list,
                    "fdat_channel_map",
                    [n as u32, 1, 1],
                    256,
                    vec![
                        Arg::Address(cmap),
                        Arg::Address(sums),
                        Arg::Address(wptr(block.gate[0])),
                        Arg::Address(wptr(block.gate[1])),
                        Arg::Int(n),
                        Arg::Int(slots),
                        Arg::Int(aim),
                        Arg::Int(area_i),
                    ],
                )?;
            } else {
                let gram_threads = if list.no_matmul { 256 } else { 128 };
                push(
                    &mut list,
                    "fdat_gram",
                    [GRAM_SPLITS as u32, heads as u32, n as u32],
                    gram_threads,
                    vec![
                        Arg::Address(gram),
                        Arg::Address(qkv),
                        Arg::Address(kbuf),
                        Arg::Int(n),
                        Arg::Int(heads),
                        Arg::Int(area_i),
                    ],
                )?;
                push(
                    &mut list,
                    "fdat_channel_softmax",
                    [30 * heads as u32, n as u32, 1],
                    32,
                    vec![
                        Arg::Address(attn),
                        Arg::Address(gram),
                        Arg::Address(wptr(block.table)),
                        Arg::Int(heads),
                    ],
                )?;
                let apply_rows = if scalar_kernels { 128 } else { 64 };
                let apply_threads = if scalar_kernels {
                    256
                } else {
                    128 * heads as u32
                };
                let apply_grid_y = if scalar_kernels { heads as usize } else { 1 };
                push(
                    &mut list,
                    "fdat_channel_apply",
                    [cdiv(area, apply_rows), apply_grid_y as u32, n as u32],
                    apply_threads,
                    vec![
                        Arg::Address(qkv),
                        Arg::Address(vbuf),
                        Arg::Address(attn),
                        Arg::Int(n),
                        Arg::Int(heads),
                        Arg::Int(area_i),
                    ],
                )?;
            }
            let x_in = if block_index == 0 { res } else { x };
            let hidden_channels = 2 * slots;
            if use_mega {
                let name = format!(
                    "fdat_proj_fc1_h{heads}_{}",
                    if block.spatial { "spatial" } else { "channel" }
                );
                push(
                    &mut list,
                    &name,
                    [cdiv(tokens, 64), 1, 1],
                    mega_threads,
                    vec![
                        Arg::Address(x),
                        Arg::Address(x_in),
                        Arg::Address(qkv),
                        Arg::Address(branch),
                        Arg::Address(cmap),
                        Arg::Address(if block.spatial {
                            null
                        } else {
                            wptr(block.gate[0])
                        }),
                        Arg::Address(wptr(block.proj_w)),
                        Arg::Address(wptr(block.proj_b)),
                        Arg::Address(wptr(block.norm2[0])),
                        Arg::Address(wptr(block.norm2[1])),
                        Arg::Address(hidden),
                        Arg::Address(wptr(block.fc1)),
                        Arg::Int(tokens_i),
                        Arg::Int(area_i),
                        Arg::Int(fp16i),
                    ],
                )?;
            } else {
                push(
                    &mut list,
                    &gemm_f32_name,
                    gemm_grid(slots),
                    gemm_threads,
                    vec![
                        Arg::Address(proj),
                        Arg::Address(qkv),
                        Arg::Address(wptr(block.proj_w)),
                        Arg::Int(tokens_i),
                        Arg::Int(slots),
                        Arg::Int(slots),
                        Arg::Int(slots),
                        Arg::Int(slots),
                        Arg::Int(0),
                    ],
                )?;
                if block.spatial {
                    push(
                        &mut list,
                        "fdat_interact_spatial",
                        grid_x(tokens, 8),
                        256,
                        vec![
                            Arg::Address(x),
                            Arg::Address(x_in),
                            Arg::Address(proj),
                            Arg::Address(branch),
                            Arg::Address(wptr(block.proj_b)),
                            Arg::Address(cmap),
                            Arg::Address(wptr(block.norm2[0])),
                            Arg::Address(wptr(block.norm2[1])),
                            Arg::Address(norm),
                            Arg::Int(tokens_i),
                            Arg::Int(heads),
                            Arg::Int(fh),
                            Arg::Int(fw),
                            Arg::Int(fp16i),
                        ],
                    )?;
                } else {
                    push(
                        &mut list,
                        "fdat_interact_channel",
                        grid_x(tokens, 8),
                        256,
                        vec![
                            Arg::Address(x),
                            Arg::Address(x_in),
                            Arg::Address(proj),
                            Arg::Address(branch),
                            Arg::Address(wptr(block.proj_b)),
                            Arg::Address(wptr(block.gate[0])),
                            Arg::Address(wptr(block.norm2[0])),
                            Arg::Address(wptr(block.norm2[1])),
                            Arg::Address(norm),
                            Arg::Int(tokens_i),
                            Arg::Int(heads),
                            Arg::Int(fp16i),
                        ],
                    )?;
                }
                let hidden_tiles = out_tiles(hidden_channels);
                let gemm_gelu_name = format!("fdat_gemm_gelu_{hidden_tiles}");
                push(
                    &mut list,
                    &gemm_gelu_name,
                    gemm_grid(hidden_channels),
                    gemm_threads,
                    vec![
                        Arg::Address(hidden),
                        Arg::Address(norm),
                        Arg::Address(wptr(block.fc1)),
                        Arg::Int(tokens_i),
                        Arg::Int(slots),
                        Arg::Int(slots),
                        Arg::Int(hidden_channels),
                        Arg::Int(hidden_channels),
                    ],
                )?;
            }
            if !use_mega {
                push(
                    &mut list,
                    "fdat_depthwise",
                    depthwise_grid(fh, fw, n, hidden_channels),
                    256,
                    vec![
                        Arg::Address(mix),
                        Arg::Address(hidden),
                        Arg::Address(wptr(block.smix)),
                        Arg::Address(null),
                        Arg::Int(n),
                        Arg::Int(fh),
                        Arg::Int(fw),
                        Arg::Int(slots),
                        Arg::Int(hidden_channels),
                        Arg::Int(0),
                        Arg::Int(0),
                    ],
                )?;
            }
            if list.no_matmul {
                push(
                    &mut list,
                    &gemm_pair_name,
                    gemm_grid(slots),
                    gemm_threads,
                    vec![
                        Arg::Address(proj),
                        Arg::Address(mix),
                        Arg::Address(wptr(block.fc2)),
                        Arg::Address(wptr(block.fc2 + square_bytes)),
                        Arg::Int(tokens_i),
                        Arg::Int(hidden_channels),
                        Arg::Int(slots),
                        Arg::Int(slots),
                        Arg::Int(slots),
                    ],
                )?;
                if let Some(next) = group.blocks.get(block_index + 1) {
                    push(
                        &mut list,
                        "fdat_fc2_add_norm",
                        grid_x(tokens, 8),
                        256,
                        vec![
                            Arg::Address(x),
                            Arg::Address(null),
                            Arg::Address(proj),
                            Arg::Address(norm),
                            Arg::Address(wptr(next.norm1[0])),
                            Arg::Address(wptr(next.norm1[1])),
                            Arg::Int(tokens_i),
                            Arg::Int(heads),
                            Arg::Int(fp16i),
                        ],
                    )?;
                } else {
                    push(
                        &mut list,
                        "fdat_fc2_add_norm",
                        grid_x(tokens, 8),
                        256,
                        vec![
                            Arg::Address(x),
                            Arg::Address(qkv),
                            Arg::Address(proj),
                            Arg::Address(null),
                            Arg::Address(null),
                            Arg::Address(null),
                            Arg::Int(tokens_i),
                            Arg::Int(heads),
                            Arg::Int(fp16i),
                        ],
                    )?;
                }
            } else if use_mega {
                let windows = ((fh as usize).div_ceil(8) * (fw as usize).div_ceil(8)) as u32;
                if let Some(next) = group.blocks.get(block_index + 1) {
                    push(
                        &mut list,
                        &format!("fdat_fc2_qkv_h{heads}"),
                        [windows, n as u32, 1],
                        mega_threads,
                        vec![
                            Arg::Address(x),
                            Arg::Address(hidden),
                            Arg::Address(wptr(block.smix)),
                            Arg::Address(wptr(block.fc2)),
                            Arg::Address(wptr(block.fc2 + square_bytes)),
                            Arg::Address(wptr(next.norm1[0])),
                            Arg::Address(wptr(next.norm1[1])),
                            Arg::Address(norm),
                            Arg::Address(wptr(next.qkv)),
                            Arg::Address(qkv),
                            Arg::Address(kbuf),
                            Arg::Address(vbuf),
                            Arg::Int(fh),
                            Arg::Int(fw),
                            Arg::Int(fp16i),
                        ],
                    )?;
                } else {
                    push(
                        &mut list,
                        &format!("fdat_fc2_h{heads}"),
                        [windows, n as u32, 1],
                        mega_threads,
                        vec![
                            Arg::Address(x),
                            Arg::Address(qkv),
                            Arg::Address(hidden),
                            Arg::Address(wptr(block.smix)),
                            Arg::Address(wptr(block.fc2)),
                            Arg::Address(wptr(block.fc2 + square_bytes)),
                            Arg::Int(fh),
                            Arg::Int(fw),
                            Arg::Int(fp16i),
                        ],
                    )?;
                }
            } else {
                let fc2_name = format!("fdat_fc2_{slots_tiles}");
                let out_half = if group.blocks.get(block_index + 1).is_some() {
                    null
                } else {
                    qkv
                };
                let (next_norm, next_gamma, next_beta) =
                    if let Some(next) = group.blocks.get(block_index + 1) {
                        (norm, wptr(next.norm1[0]), wptr(next.norm1[1]))
                    } else {
                        (null, null, null)
                    };
                push(
                    &mut list,
                    &fc2_name,
                    gemm_grid(slots),
                    gemm_threads,
                    vec![
                        Arg::Address(x),
                        Arg::Address(out_half),
                        Arg::Address(next_norm),
                        Arg::Address(mix),
                        Arg::Address(wptr(block.fc2)),
                        Arg::Address(wptr(block.fc2 + square_bytes)),
                        Arg::Address(next_gamma),
                        Arg::Address(next_beta),
                        Arg::Int(tokens_i),
                        Arg::Int(hidden_channels),
                        Arg::Int(slots),
                        Arg::Int(slots),
                        Arg::Int(slots),
                        Arg::Int(fp16i),
                    ],
                )?;
            }
        }
        push_conv3(
            &mut list,
            conv_out,
            qkv,
            wptr(group.conv),
            fh,
            fw,
            n,
            slots,
            slots,
            slots,
            slots,
        )?;
    }

    push(
        &mut list,
        "fdat_trunk_sum",
        grid_x(count, 256),
        256,
        vec![
            Arg::Address(qkv),
            Arg::Address(conv_out),
            Arg::Address(res),
            Arg::Int(count_i),
            Arg::Int(fp16i),
        ],
    )?;
    push_conv3(
        &mut list,
        conv_out,
        qkv,
        wptr(net.after_w),
        fh,
        fw,
        n,
        slots,
        slots,
        slots,
        slots,
    )?;
    push_conv3(
        &mut list,
        qkv,
        in_packed,
        wptr(net.first_w),
        fh,
        fw,
        n,
        in_lanes,
        in_lanes,
        slots,
        slots,
    )?;
    push(
        &mut list,
        "fdat_body_sum",
        grid_x(count, 256),
        256,
        vec![
            Arg::Address(qkv),
            Arg::Address(conv_out),
            Arg::Address(qkv),
            Arg::Address(wptr(net.first_b)),
            Arg::Int(count_i),
            Arg::Int(slots),
        ],
    )?;

    let up0_args = |list: &mut Launches<'m>| -> Result<()> {
        let args = vec![
            Arg::Address(up0),
            Arg::Address(qkv),
            Arg::Address(wptr(net.up0_w)),
            Arg::Address(wptr(net.up0_b)),
            Arg::Int(n),
            Arg::Int(fh),
            Arg::Int(fw),
            Arg::Int(slots),
        ];
        if list.no_matmul {
            list.push(
                "fdat_upsample_gelu",
                grid_x(
                    n as usize * (2 * fh) as usize * (2 * fw) as usize * slots_us,
                    256,
                ),
                256,
                args,
            )
        } else {
            let tiles = out_tiles(slots);
            let name = format!("fdat_upsample_gelu_{tiles}");
            list.push(
                &name,
                [cdiv(tokens, 64), cdiv(slots_us, 16 * tiles), 4],
                128,
                args,
            )
        }
    };
    up0_args(&mut list)?;

    let up1_args = |list: &mut Launches<'m>| -> Result<()> {
        let args = vec![
            Arg::Address(up1),
            Arg::Address(up0),
            Arg::Address(wptr(net.up1_w)),
            Arg::Address(wptr(net.up1_b)),
            Arg::Int(n),
            Arg::Int(2 * fh),
            Arg::Int(2 * fw),
            Arg::Int(slots),
        ];
        if list.no_matmul {
            list.push(
                "fdat_upsample_rgb",
                grid_x(n as usize * (4 * fh) as usize * (4 * fw) as usize, 256),
                256,
                args,
            )
        } else {
            list.push("fdat_upsample_rgb", [cdiv(4 * tokens, 64), 1, 4], 128, args)
        }
    };
    up1_args(&mut list)?;

    push_conv3(
        &mut list,
        last,
        up1,
        wptr(net.last_w),
        4 * fh,
        4 * fw,
        n,
        8,
        8,
        8,
        8,
    )?;
    let oh = h * scale;
    let ow = w * scale;
    let output_pixels = n as usize * oh as usize * ow as usize;
    push(
        &mut list,
        "fdat_unpack",
        grid_x(output_pixels, 256),
        256,
        vec![
            Arg::Address(output),
            Arg::Address(last),
            Arg::Address(wptr(net.last_b)),
            Arg::Int(n),
            Arg::Int(4 * fh),
            Arg::Int(4 * fw),
            Arg::Int(oh),
            Arg::Int(ow),
            Arg::Int(fp16i),
        ],
    )?;
    Ok(list)
}

struct HipPlan {
    graph: GraphExec,
    input: DeviceBuffer,
    output: DeviceBuffer,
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

    fn capture(session: &mut FdatHipSession, shape: FdatShape) -> Result<Self> {
        let device = session.device;
        let fp16 = session.fp16;
        let elem = if fp16 { 2 } else { 4 };
        let in_bytes = shape.pixels() * 3 * elem;
        let scale = session.network.spec.scale as usize;
        let out_bytes = in_bytes * scale * scale;
        let input = DeviceBuffer::new(device, in_bytes.max(1)).map_err(InferError::from)?;
        let output = DeviceBuffer::new(device, out_bytes.max(1)).map_err(InferError::from)?;
        let layout = arena_layout(&session.network, shape, fp16, session.fp32);
        let arena = session.arena.as_ref().expect("prepared fdat HIP arena");
        let weights = session.weights.as_ptr();
        let mut launches = build_launches(
            &session.module,
            &session.network,
            weights,
            arena,
            &layout,
            input.as_ptr(),
            output.as_ptr(),
            shape,
            fp16,
            session.fp32,
        )?;
        let graph = session
            .stream
            .capture(|stream| launches.enqueue(stream))
            .map_err(InferError::from)?;
        Ok(Self {
            graph,
            input,
            output,
            device,
        })
    }

    fn run(
        &mut self,
        stream: &Stream,
        input: &[u8],
        output: &mut [u8],
        staging: &mut HostStaging,
    ) -> Result<()> {
        self.device.select().map_err(InferError::from)?;
        // SAFETY: The graph and copies are on one stream. The caller drained
        // the stream, and the buffers and module outlive the submitted work.
        let (host_input, host_output) = staging.parts();
        unsafe {
            host_input.write(input);
            let status = stream
                .upload_at(&mut self.input, 0, host_input, 0, input.len())
                .and_then(|()| self.graph.launch(stream))
                .and_then(|()| stream.download_at(host_output, 0, &self.output, 0, output.len()));
            let synchronized = stream.synchronize();
            status.map_err(InferError::from)?;
            synchronized.map_err(InferError::from)?;
            host_output.read(output);
        }
        Ok(())
    }
}

struct FdatHipSession {
    plans: VecDeque<(Shape, FdatShape, HipPlan, [u64; 4])>,
    page_memory: PageMemory,
    stream: Stream,
    arena: Option<DeviceBuffer>,
    host: HostStaging,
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
    if package.schema != ModelFamily::FDAT.expected_schema() {
        return Err(InferError::InvalidArgument(
            "Unsupported FDAT model payload version".into(),
        ));
    }
    let spec = FdatLayoutSpec::parse(package.section(1))
        .ok_or_else(|| InferError::InvalidArgument("Unsupported FDAT model architecture".into()))?;
    if !package.section(2).is_empty() || package.section(4).len() != 32 {
        return Err(InferError::InvalidArgument(
            "Invalid FDAT model metadata".into(),
        ));
    }
    if !SUPPORTED_HEADS.contains(&spec.heads) {
        return Err(InferError::InvalidArgument(format!(
            "FDAT models with {} channels are not supported (expected 120 or 180)",
            spec.embed_dim
        )));
    }
    if !matches!(
        options.precision,
        Precision::Fp16 | Precision::Mixed | Precision::Fp32
    ) {
        return Err(InferError::InvalidArgument(
            "FDAT HIP requires FP16, mixed, or FP32 precision".into(),
        ));
    }
    let fp16 = options.precision == Precision::Fp16;
    let fp32 = options.precision == Precision::Fp32;
    let (network, packed) = Network::pack(spec, package.section(3), !fp32)?;
    let device = Device::open(options.device_id).map_err(InferError::from)?;
    let module = Module::fdat(device).map_err(InferError::from)?;
    let mut weights = DeviceBuffer::new(device, packed.len().max(1)).map_err(InferError::from)?;
    weights.upload(&packed).map_err(InferError::from)?;
    let stream = Stream::new(device).map_err(InferError::from)?;
    Ok(Box::new(FdatHipSession {
        plans: VecDeque::new(),
        page_memory: PageMemory::default(),
        stream,
        arena: None,
        host: HostStaging::new(),
        weights,
        network,
        module,
        device,
        fp16,
        fp32,
    }))
}

impl FdatHipSession {
    fn prepare(&mut self, shape: Shape) -> Result<FdatShape> {
        let requested = FdatShape::from_shape(shape, &self.network.spec)?;
        if let Some(index) = self.plans.iter().position(|entry| entry.0 == shape) {
            let entry = self.plans.remove(index).expect("cached plan index");
            self.plans.push_front(entry);
            return Ok(requested);
        }
        self.stream.synchronize().map_err(InferError::from)?;
        let layout = arena_layout(&self.network, requested, self.fp16, self.fp32);
        let needs_arena = self
            .arena
            .as_ref()
            .is_none_or(|arena| arena.capacity() < layout.bytes);
        if needs_arena {
            self.plans.clear();
            self.arena = None;
            self.arena =
                Some(DeviceBuffer::new(self.device, layout.bytes).map_err(InferError::from)?);
        }
        if self.plans.len() == 4 {
            self.plans.pop_back();
        }
        let plan = HipPlan::capture(self, requested)?;
        let elem = if self.fp16 { 2 } else { 4 };
        let input_bytes = requested.pixels() * 3 * elem;
        let scale = self.network.spec.scale as usize;
        let io = (input_bytes * (1 + scale * scale)) as u64;
        let buffers = [self.network.bytes as u64, layout.bytes as u64, 0, io];
        self.plans.push_front((shape, requested, plan, buffers));
        Ok(requested)
    }
}

impl Drop for FdatHipSession {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

impl HipTilerSession for FdatHipSession {
    fn page_device(&self) -> Device {
        self.device
    }

    fn page_state(&mut self) -> (&Stream, &mut PageMemory) {
        (&self.stream, &mut self.page_memory)
    }

    fn page_prepared(&self, shape: Shape) -> bool {
        self.plans.iter().any(|entry| entry.0 == shape)
    }
    fn page_prepare(&mut self, shape: Shape) -> Result<()> {
        self.prepare(shape).map(|_| ())
    }
    fn page_model_ptrs(&mut self) -> (*mut c_void, *mut c_void) {
        let plan = &mut self.plans.front_mut().expect("prepared FDAT HIP plan").2;
        (plan.input_ptr(), plan.output_ptr())
    }
    fn page_enqueue(&mut self) -> Result<()> {
        let stream = &self.stream;
        let plan = &mut self.plans.front_mut().expect("prepared FDAT HIP plan").2;
        // SAFETY: The plan and its captured allocations remain live on the stream.
        unsafe { plan.enqueue(stream) }.map_err(InferError::from)
    }
}

impl KernelSession for FdatHipSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "fdat",
            scale: self.network.spec.scale,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 1,
            minimum: minimum_size(&self.network.spec) as i32,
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
        let s = FdatShape::from_shape(shape, &self.network.spec)?;
        let elem = if self.fp16 { 2 } else { 4 };
        let [n, _, h, w] = shape.dimensions;
        let mut io = self.tensors();
        io.input.shape = shape;
        io.input.bytes = (s.pixels() * 3 * elem) as u64;
        let scale = self.network.spec.scale;
        io.output.shape = Shape::nchw(n, 3, h * scale, w * scale);
        io.output.bytes = io.input.bytes * (scale as u64) * (scale as u64);
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let requested = FdatShape::from_shape(shape, &self.network.spec)?;
        let layout = arena_layout(&self.network, requested, self.fp16, self.fp32);
        let (free, total) = self.device.memory().map_err(InferError::from)?;
        let elem = if self.fp16 { 2 } else { 4 };
        let scale = self.network.spec.scale as usize;
        let io = if self.plans.front().is_some_and(|entry| entry.0 == shape) {
            (requested.pixels() * 3 * elem * (1 + scale * scale)) as u64
        } else {
            0
        };
        Ok(MemoryInfo {
            buffer_bytes: [self.network.bytes as u64, layout.bytes as u64, 0, io],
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
        let in_bytes = requested.pixels() * 3 * elem;
        let scale = self.network.spec.scale as usize;
        let out_bytes = in_bytes * scale * scale;
        self.host.ensure(self.device, in_bytes, out_bytes)?;
        let entry = self.plans.front_mut().expect("prepared FDAT HIP plan");
        entry.2.run(
            &self.stream,
            &input[..in_bytes],
            &mut output[..out_bytes],
            &mut self.host,
        )
    }

    #[cfg(feature = "cuda")]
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
            "FDAT NHWC FP32 (HIP)".into()
        } else if self.fp16 {
            "FDAT NHWC FP16 (HIP)".into()
        } else {
            "FDAT NHWC mixed precision (HIP)".into()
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
