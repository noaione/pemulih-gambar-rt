//! DAT2 HIP adapter for the NHWC FP16/mixed half-storage path.

use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::ptr;

use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelFamily, ModelInfo, ModelPackage, Precision, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_cuda::float_to_half;
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_hip::{Device, DeviceBuffer, GraphExec, Kernel, Module, Stream};

use super::layout::{NetworkLayout, PAD};
use super::{Dat2Shape, GRAM_SPLITS, STRIP_HALO};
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

fn i32_arg(label: &str, value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| {
        InferError::InvalidArgument(format!("DAT2 {label} is too large for HIP kernels"))
    })
}

fn conv3_grid(h: i32, w: i32, batch: i32, cout: i32, filters: usize) -> [u32; 3] {
    let sites = (batch as usize) * (h as usize) * (w as usize);
    [cdiv(sites, 64), cdiv(cout as usize, filters), 1]
}

fn conv3_kernel(no_matmul: bool, cout: usize) -> (&'static str, usize) {
    if no_matmul {
        return ("dat2_conv3", 64);
    }
    match cout {
        192 => ("dat2_conv3_6", 96),
        256 => ("dat2_conv3_8", 128),
        8 => ("dat2_conv3_1", 16),
        _ => ("dat2_conv3", 64),
    }
}

struct Layout {
    in_packed: usize,
    sums: usize,
    cmap: usize,
    gram: usize,
    attn_mat: usize,
    x: usize,
    res: usize,
    qkv: usize,
    hidden: usize,
    norm: usize,
    mix: usize,
    conv_in: usize,
    conv_out: usize,
    fea: usize,
    up0_out: usize,
    up_in: usize,
    up_big: usize,
    up_out: usize,
    up_last: usize,
    bytes: usize,
}

fn arena_layout(shape: Dat2Shape, fp16: bool, fp32: bool) -> Layout {
    if fp32 {
        let n = shape.n as usize;
        let tokens = shape.tokens();
        let plane = tokens * PAD * 4;
        let mut end = 0usize;
        let mut take = |size: usize| -> usize {
            let offset = end.next_multiple_of(256);
            end = offset + size;
            offset
        };
        let in_packed = take(tokens * 8 * 4);
        let sums = take(n * PAD * 4);
        let cmap = take(n * PAD * 4);
        let gram = take(n * 6 * GRAM_SPLITS as usize * 960 * 4);
        let attn_mat = take(n * 6 * 900 * 4);
        let x = take(tokens * PAD * 4);
        let res = take(tokens * PAD * 4);
        let qkv = take(3 * plane);
        let hidden = take(2 * plane);
        let norm = take(plane);
        let mix = take(plane);
        let conv_in = take(plane);
        let conv_out = take(plane);
        let fea = take(plane);
        let up0_out = take(tokens * 256 * 4);
        let up_in = take(tokens * 256 * 4);
        let (_, height) = shape.strip_rows();
        let cols = 2 * shape.w as usize;
        let strip_tokens = height * cols;
        let up_big = take(strip_tokens * 256 * 4);
        let up_out = take(strip_tokens * 256 * 4);
        let up_last = take(strip_tokens * 4 * 8 * 4);
        return Layout {
            in_packed,
            sums,
            cmap,
            gram,
            attn_mat,
            x,
            res,
            qkv,
            hidden,
            norm,
            mix,
            conv_in,
            conv_out,
            fea,
            up0_out,
            up_in,
            up_big,
            up_out,
            up_last,
            bytes: end.max(256),
        };
    }
    let n = shape.n as usize;
    let tokens = shape.tokens();
    let plane = tokens * PAD * 2;
    let wide = if fp16 { 2 } else { 4 };
    let mut end = 0usize;
    let mut take = |size: usize| -> usize {
        let offset = end.next_multiple_of(256);
        end = offset + size;
        offset
    };
    let in_packed = take(tokens * 8 * 2);
    let sums = take(n * PAD * 4);
    let cmap = take(n * PAD * 4);
    let gram = take(n * 6 * GRAM_SPLITS as usize * 960 * 4);
    let attn_mat = take(n * 6 * 900 * 4);
    let x = take(tokens * PAD * wide);
    let res = take(tokens * PAD * wide);
    let qkv = take(3 * plane);
    let norm = take(plane);

    // Half-mode aliasing: Q/K/V stores overlap the attention/interaction and
    // FFN temporaries (mirroring the CUDA shared layout); norm stays separate
    // because the legacy HIP kernels read/write it across the block.
    let hidden = qkv;
    let gated = qkv + 2 * plane;
    let mix = gated;
    let conv_in = qkv;
    let conv_out = qkv + plane;
    let fea = x;

    // The upsampler reuses the trunk from x onward: up0 -> up_in -> strip buffers.
    let mut tail = x;
    let mut take_tail = |size: usize| -> usize {
        let offset = tail.next_multiple_of(256);
        tail = offset + size;
        offset
    };
    let strip_tokens = shape.strip_rows().1 * 2 * shape.w as usize;
    let up0_out = x;
    let _up0_reserve = take_tail(tokens * 256 * 2);
    let up_big = take_tail(strip_tokens * 256 * 2);
    let up_out = take_tail(strip_tokens * 256 * 2);
    let up_last = take_tail(strip_tokens * 4 * 8 * 2);
    let up_in = tail.max(qkv);
    let up_end = up_in + tokens * 256 * 2;
    let extent = end.max(tail).max(up_end);
    Layout {
        in_packed,
        sums,
        cmap,
        gram,
        attn_mat,
        x,
        res,
        qkv,
        hidden,
        norm,
        mix,
        conv_in,
        conv_out,
        fea,
        up0_out,
        up_in,
        up_big,
        up_out,
        up_last,
        bytes: extent.next_multiple_of(256).max(256),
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
        if grid.iter().any(|v| *v == 0) {
            return Err(InferError::InvalidArgument("zero DAT2 launch grid".into()));
        }
        let kernel = if let Some(&kernel) = self.kernels.get(name) {
            kernel
        } else {
            let symbol = CString::new(name).expect("DAT2 kernel symbol");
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
    list.push(
        name,
        conv3_grid(h, w, batch, cout, filters),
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
fn push_conv_f32<'m>(
    list: &mut Launches<'m>,
    weights: *mut c_void,
    out: *mut c_void,
    out_stride: i32,
    input: *mut c_void,
    in_stride: i32,
    weight_offset: usize,
    batch: i32,
    h: i32,
    w: i32,
    cin: i32,
    cout: i32,
) -> Result<()> {
    let sites = batch as usize * h as usize * w as usize;
    list.push(
        "pgrt_f32_conv_nhwc",
        [cdiv(sites, 64), ((cout + 31) / 32) as u32, 1],
        256,
        vec![
            Arg::Address(out),
            Arg::Address(input),
            Arg::Address(weights.wrapping_byte_add(weight_offset)),
            Arg::Address(ptr::null_mut()),
            Arg::Int(batch),
            Arg::Int(h),
            Arg::Int(w),
            Arg::Int(cin),
            Arg::Int(cout),
            Arg::Int(3),
            Arg::Int(3),
            Arg::Int(1),
            Arg::Int(in_stride),
            Arg::Int(0),
            Arg::Int(out_stride),
            Arg::Int(0),
            Arg::Int(0),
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
    bias_offset: Option<usize>,
    tokens: i32,
    cin: i32,
    cout: i32,
    accumulate: bool,
) -> Result<()> {
    let bias = bias_offset.map_or(ptr::null_mut(), |offset| weights.wrapping_byte_add(offset));
    list.push(
        "pgrt_f32_gemm",
        [cdiv(tokens as usize, 64), cdiv(cout as usize, 32), 1],
        256,
        vec![
            Arg::Address(out),
            Arg::Address(input),
            Arg::Address(weights.wrapping_byte_add(weight_offset)),
            Arg::Address(bias),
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
    net: &NetworkLayout,
    weights: *mut c_void,
    arena: &DeviceBuffer,
    layout: &Layout,
    input: *mut c_void,
    output: *mut c_void,
    shape: Dat2Shape,
) -> Result<Launches<'m>> {
    let mut list = Launches::new(module);
    let n = shape.n;
    let h = shape.h;
    let w = shape.w;
    let area = shape.area();
    let tokens = shape.tokens();
    let n_us = n as usize;
    let h_us = h as usize;
    let w_us = w as usize;
    let tokens_i = i32_arg("token count", tokens)?;
    let area_i = i32_arg("pixel count", area)?;
    let tokens192_i = i32_arg("token channel count", tokens * PAD)?;
    let tokens64_i = i32_arg("upsampler pixel count", tokens * 64)?;
    let sums_count = i32_arg("channel sum count", n_us * PAD)?;

    let wptr = |offset: usize| -> *mut c_void { weights.wrapping_byte_add(offset) };
    let ap = |offset: usize| -> *mut c_void { arena.at(offset) };
    let null = ptr::null_mut::<c_void>();
    let in_packed = ap(layout.in_packed);
    let sums = ap(layout.sums);
    let cmap = ap(layout.cmap);
    let gram = ap(layout.gram);
    let attn_mat = ap(layout.attn_mat);
    let x = ap(layout.x);
    let res = ap(layout.res);
    let qkv = ap(layout.qkv);
    let hidden = ap(layout.hidden);
    let att = ap(layout.norm);
    let cv = ap(layout.mix);
    let conv_in = ap(layout.conv_in);
    let conv_out = ap(layout.conv_out);
    let fea = ap(layout.fea);
    let up0_out = ap(layout.up0_out);
    let up_in = ap(layout.up_in);
    let up_big = ap(layout.up_big);
    let up_out = ap(layout.up_out);
    let up_last = ap(layout.up_last);
    let gated = att;

    list.push(
        "dat2_f32_pack",
        grid_x(tokens * 8, 256),
        256,
        vec![
            Arg::Address(in_packed),
            Arg::Address(input),
            Arg::Int(n),
            Arg::Int(h),
            Arg::Int(w),
        ],
    )?;
    push_conv_f32(
        &mut list,
        weights,
        fea,
        192,
        in_packed,
        8,
        net.conv_first_w,
        n,
        h,
        w,
        8,
        192,
    )?;

    list.push(
        "dat2_f32_ln_init",
        grid_x(tokens, 8),
        256,
        vec![
            Arg::Address(x),
            Arg::Address(fea),
            Arg::Address(wptr(net.conv_first_b)),
            Arg::Address(wptr(net.before_rg_g)),
            Arg::Address(wptr(net.before_rg_b)),
            Arg::Int(tokens_i),
        ],
    )?;

    let padded_h = (h + 31) / 32 * 32;
    let padded_w = (w + 31) / 32 * 32;
    let windows0 = ((padded_h / 8) as usize) * ((padded_w / 32) as usize);
    let windows1 = ((padded_h / 32) as usize) * ((padded_w / 8) as usize);

    for group in &net.groups {
        list.push(
            "dat2_f32_copy",
            grid_x(tokens * PAD, 256),
            256,
            vec![Arg::Address(res), Arg::Address(x), Arg::Int(tokens192_i)],
        )?;
        for block in &group.blocks {
            list.push(
                "dat2_f32_ln_bare",
                grid_x(tokens, 8),
                256,
                vec![Arg::Address(att), Arg::Address(x), Arg::Int(tokens_i)],
            )?;
            push_gemm_f32(
                &mut list,
                weights,
                qkv,
                576,
                att,
                192,
                block.qkv_w,
                Some(block.qkv_b),
                tokens_i,
                192,
                576,
                false,
            )?;
            if block.spatial {
                list.push(
                    "dat2_zero",
                    grid_x(n_us * PAD, 256),
                    256,
                    vec![Arg::Address(sums), Arg::Int(sums_count)],
                )?;
                let (shifted, sy0, sx0, sy1, sx1) = if block.shifted {
                    (true, 4, 16, 16, 4)
                } else {
                    (false, 0, 0, 0, 0)
                };
                list.push(
                    "dat2_f32_spatial",
                    [windows0 as u32, 3, n as u32],
                    256,
                    vec![
                        Arg::Address(att),
                        Arg::Address(qkv),
                        Arg::Address(wptr(block.pos0)),
                        Arg::Int(n),
                        Arg::Int(h),
                        Arg::Int(w),
                        Arg::Int(8),
                        Arg::Int(32),
                        Arg::Int(sy0),
                        Arg::Int(sx0),
                        Arg::Int(padded_h),
                        Arg::Int(padded_w),
                        Arg::Int(0),
                        Arg::Int(i32::from(shifted)),
                    ],
                )?;
                list.push(
                    "dat2_f32_spatial",
                    [windows1 as u32, 3, n as u32],
                    256,
                    vec![
                        Arg::Address(att),
                        Arg::Address(qkv),
                        Arg::Address(wptr(block.pos1)),
                        Arg::Int(n),
                        Arg::Int(h),
                        Arg::Int(w),
                        Arg::Int(32),
                        Arg::Int(8),
                        Arg::Int(sy1),
                        Arg::Int(sx1),
                        Arg::Int(padded_h),
                        Arg::Int(padded_w),
                        Arg::Int(3),
                        Arg::Int(i32::from(shifted)),
                    ],
                )?;
                list.push(
                    "dat2_f32_depthwise",
                    [3, cdiv(w_us, 8), (n_us * h_us.div_ceil(16)) as u32],
                    256,
                    vec![
                        Arg::Address(cv),
                        Arg::Address(qkv),
                        Arg::Address(wptr(block.dw_w)),
                        Arg::Address(wptr(block.dw_b)),
                        Arg::Address(sums),
                        Arg::Int(n),
                        Arg::Int(h),
                        Arg::Int(w),
                        Arg::Int(1),
                    ],
                )?;
                list.push(
                    "dat2_f32_channel_map",
                    [n as u32, 1, 1],
                    256,
                    vec![
                        Arg::Address(cmap),
                        Arg::Address(sums),
                        Arg::Address(wptr(block.ci_w1)),
                        Arg::Address(wptr(block.ci_b1)),
                        Arg::Address(wptr(block.ci_w2)),
                        Arg::Address(wptr(block.ci_b2)),
                        Arg::Int(n),
                        Arg::Int(area_i),
                    ],
                )?;
                list.push(
                    "dat2_f32_interaction",
                    grid_x(tokens, 8),
                    256,
                    vec![
                        Arg::Address(qkv),
                        Arg::Address(att),
                        Arg::Address(cv),
                        Arg::Address(cmap),
                        Arg::Address(wptr(block.si_w1)),
                        Arg::Address(wptr(block.si_b1)),
                        Arg::Address(wptr(block.si_w2)),
                        Arg::Address(wptr(block.si_b2)),
                        Arg::Int(tokens_i),
                        Arg::Int(area_i),
                        Arg::Int(1),
                    ],
                )?;
            } else {
                list.push(
                    "dat2_zero",
                    grid_x(n_us * PAD, 256),
                    256,
                    vec![Arg::Address(sums), Arg::Int(sums_count)],
                )?;
                list.push(
                    "dat2_f32_channel_gram",
                    [GRAM_SPLITS, 6, n as u32],
                    256,
                    vec![
                        Arg::Address(gram),
                        Arg::Address(qkv),
                        Arg::Int(n),
                        Arg::Int(area_i),
                    ],
                )?;
                list.push(
                    "dat2_channel_softmax",
                    [180, n as u32, 1],
                    32,
                    vec![
                        Arg::Address(attn_mat),
                        Arg::Address(gram),
                        Arg::Address(wptr(block.temp)),
                        Arg::Int(n),
                    ],
                )?;
                list.push(
                    "dat2_f32_channel_apply",
                    [cdiv(area, 128), 6, n as u32],
                    256,
                    vec![
                        Arg::Address(att),
                        Arg::Address(qkv),
                        Arg::Address(attn_mat),
                        Arg::Address(sums),
                        Arg::Int(n),
                        Arg::Int(area_i),
                    ],
                )?;
                list.push(
                    "dat2_f32_depthwise",
                    [3, cdiv(w_us, 8), (n_us * h_us.div_ceil(16)) as u32],
                    256,
                    vec![
                        Arg::Address(cv),
                        Arg::Address(qkv),
                        Arg::Address(wptr(block.dw_w)),
                        Arg::Address(wptr(block.dw_b)),
                        Arg::Address(null),
                        Arg::Int(n),
                        Arg::Int(h),
                        Arg::Int(w),
                        Arg::Int(0),
                    ],
                )?;
                list.push(
                    "dat2_f32_channel_map",
                    [n as u32, 1, 1],
                    256,
                    vec![
                        Arg::Address(cmap),
                        Arg::Address(sums),
                        Arg::Address(wptr(block.ci_w1)),
                        Arg::Address(wptr(block.ci_b1)),
                        Arg::Address(wptr(block.ci_w2)),
                        Arg::Address(wptr(block.ci_b2)),
                        Arg::Int(n),
                        Arg::Int(area_i),
                    ],
                )?;
                list.push(
                    "dat2_f32_interaction",
                    grid_x(tokens, 8),
                    256,
                    vec![
                        Arg::Address(qkv),
                        Arg::Address(att),
                        Arg::Address(cv),
                        Arg::Address(cmap),
                        Arg::Address(wptr(block.si_w1)),
                        Arg::Address(wptr(block.si_b1)),
                        Arg::Address(wptr(block.si_w2)),
                        Arg::Address(wptr(block.si_b2)),
                        Arg::Int(tokens_i),
                        Arg::Int(area_i),
                        Arg::Int(0),
                    ],
                )?;
            }
            push_gemm_f32(
                &mut list,
                weights,
                x,
                192,
                qkv,
                192,
                block.proj_w,
                Some(block.proj_b),
                tokens_i,
                192,
                192,
                true,
            )?;
            list.push(
                "dat2_f32_ln_bare",
                grid_x(tokens, 8),
                256,
                vec![Arg::Address(att), Arg::Address(x), Arg::Int(tokens_i)],
            )?;
            push_gemm_f32(
                &mut list,
                weights,
                hidden,
                384,
                att,
                192,
                block.fc1_w,
                Some(block.fc1_b),
                tokens_i,
                192,
                384,
                false,
            )?;
            list.push(
                "dat2_f32_gate",
                [1, cdiv(w_us, 8), (n_us * h_us.div_ceil(4)) as u32],
                256,
                vec![
                    Arg::Address(gated),
                    Arg::Address(hidden),
                    Arg::Address(wptr(block.sg_norm_g)),
                    Arg::Address(wptr(block.sg_norm_b)),
                    Arg::Address(wptr(block.sg_conv_w)),
                    Arg::Address(wptr(block.sg_conv_b)),
                    Arg::Int(n),
                    Arg::Int(h),
                    Arg::Int(w),
                ],
            )?;
            push_gemm_f32(
                &mut list,
                weights,
                x,
                192,
                gated,
                192,
                block.fc2_w,
                Some(block.fc2_b),
                tokens_i,
                192,
                192,
                true,
            )?;
        }
        list.push(
            "dat2_f32_convert_x",
            grid_x(tokens * PAD, 256),
            256,
            vec![
                Arg::Address(conv_in),
                Arg::Address(x),
                Arg::Int(tokens192_i),
            ],
        )?;
        push_conv_f32(
            &mut list,
            weights,
            conv_out,
            192,
            conv_in,
            192,
            group.conv_w,
            n,
            h,
            w,
            192,
            192,
        )?;
        list.push(
            "dat2_f32_group_residual",
            grid_x(tokens * PAD, 256),
            256,
            vec![
                Arg::Address(x),
                Arg::Address(res),
                Arg::Address(conv_out),
                Arg::Address(wptr(group.conv_b)),
                Arg::Int(tokens192_i),
            ],
        )?;
    }

    list.push(
        "dat2_f32_ln_affine",
        grid_x(tokens, 8),
        256,
        vec![
            Arg::Address(conv_in),
            Arg::Address(x),
            Arg::Address(wptr(net.final_norm_g)),
            Arg::Address(wptr(net.final_norm_b)),
            Arg::Int(tokens_i),
        ],
    )?;
    push_conv_f32(
        &mut list,
        weights,
        conv_out,
        192,
        conv_in,
        192,
        net.conv_after_w,
        n,
        h,
        w,
        192,
        192,
    )?;
    push_conv_f32(
        &mut list,
        weights,
        fea,
        192,
        in_packed,
        8,
        net.conv_first_w,
        n,
        h,
        w,
        8,
        192,
    )?;
    list.push(
        "dat2_f32_body_output",
        grid_x(tokens * PAD, 256),
        256,
        vec![
            Arg::Address(conv_in),
            Arg::Address(conv_out),
            Arg::Address(wptr(net.conv_after_b)),
            Arg::Address(fea),
            Arg::Address(wptr(net.conv_first_b)),
            Arg::Int(tokens192_i),
        ],
    )?;
    push_conv_f32(
        &mut list,
        weights,
        conv_out,
        64,
        conv_in,
        192,
        net.before_up_w,
        n,
        h,
        w,
        192,
        64,
    )?;
    list.push(
        "dat2_f32_bias_leaky",
        grid_x(tokens * 64, 256),
        256,
        vec![
            Arg::Address(conv_out),
            Arg::Address(wptr(net.before_up_b)),
            Arg::Int(tokens64_i),
        ],
    )?;
    push_conv_f32(
        &mut list, weights, up0_out, 256, conv_out, 64, net.up0_w, n, h, w, 64, 256,
    )?;
    list.push(
        "dat2_f32_shuffle",
        grid_x(tokens * 64, 256),
        256,
        vec![
            Arg::Address(up_in),
            Arg::Address(up0_out),
            Arg::Address(wptr(net.up0_b)),
            Arg::Int(n),
            Arg::Int(h),
            Arg::Int(w),
        ],
    )?;

    let (core, height) = shape.strip_rows();
    let rows2 = 2 * h as usize;
    let cols2 = 2 * w as usize;
    let plane_out = 4 * rows2 * cols2;
    let plane_out_i = i32_arg("output plane size", plane_out)?;
    for item in 0..n_us {
        for first in (0..rows2).step_by(core) {
            let last = (first + core).min(rows2);
            let top = first.saturating_sub(STRIP_HALO).min(rows2 - height);
            let in_off = (item * rows2 + top) * cols2 * 64 * 4;
            let up_in_ptr = up_in.wrapping_byte_add(in_off);
            let strip_sites = height * cols2;
            push_conv_f32(
                &mut list,
                weights,
                up_big,
                256,
                up_in_ptr,
                64,
                net.up1_w,
                1,
                height as i32,
                cols2 as i32,
                64,
                256,
            )?;
            list.push(
                "dat2_f32_shuffle",
                grid_x(strip_sites * 64, 256),
                256,
                vec![
                    Arg::Address(up_out),
                    Arg::Address(up_big),
                    Arg::Address(wptr(net.up1_b)),
                    Arg::Int(1),
                    Arg::Int(height as i32),
                    Arg::Int(cols2 as i32),
                ],
            )?;
            let h2 = 2 * height;
            let w2 = 2 * cols2;
            push_conv_f32(
                &mut list, weights, up_last, 8, up_out, 64, net.last_w, 1, h2 as i32, w2 as i32,
                64, 8,
            )?;
            let count = 4 * (last - first) * cols2;
            let written = item * 3 * plane_out + 4 * first * cols2;
            let out_ptr = output.wrapping_byte_add(written * 4);
            let last_off = 4 * (first - top) * cols2 * 8 * 4;
            let up_last_ptr = up_last.wrapping_byte_add(last_off);
            list.push(
                "dat2_f32_unpack",
                grid_x(count, 256),
                256,
                vec![
                    Arg::Address(out_ptr),
                    Arg::Address(up_last_ptr),
                    Arg::Address(wptr(net.last_b)),
                    Arg::Int(plane_out_i),
                    Arg::Int(i32_arg("unpack count", count)?),
                ],
            )?;
        }
    }
    Ok(list)
}

#[allow(clippy::too_many_arguments)]
fn build_launches<'m>(
    module: &'m Module,
    net: &NetworkLayout,
    weights: *mut c_void,
    arena: &DeviceBuffer,
    layout: &Layout,
    input: *mut c_void,
    output: *mut c_void,
    shape: Dat2Shape,
    fp16: bool,
    fp32: bool,
) -> Result<Launches<'m>> {
    if fp32 {
        return build_launches_fp32(module, net, weights, arena, layout, input, output, shape);
    }
    let mut list = Launches::new(module);
    let n = shape.n;
    let h = shape.h;
    let w = shape.w;
    let area = shape.area();
    let tokens = shape.tokens();
    let n_us = n as usize;
    let tokens_i = i32_arg("token count", tokens)?;
    let area_i = i32_arg("pixel count", area)?;
    let tokens192_i = i32_arg("token channel count", tokens * PAD)?;
    let tokens64_i = i32_arg("upsampler pixel count", tokens * 64)?;
    let sums_count = i32_arg("channel sum count", n_us * PAD)?;
    let res_half = i32::from(fp16);
    let io_half = i32::from(fp16);
    let plane = tokens * PAD * 2;

    let wptr = |offset: usize| -> *mut c_void { weights.wrapping_byte_add(offset) };
    let ap = |offset: usize| -> *mut c_void { arena.at(offset) };
    let null = ptr::null_mut::<c_void>();
    let in_packed = ap(layout.in_packed);
    let sums = ap(layout.sums);
    let cmap = ap(layout.cmap);
    let gram = ap(layout.gram);
    let attn_mat = ap(layout.attn_mat);
    let x = ap(layout.x);
    let res = ap(layout.res);
    let qkv = ap(layout.qkv);
    let hidden = ap(layout.hidden);
    let norm = ap(layout.norm);
    let mix = ap(layout.mix);
    let conv_in = ap(layout.conv_in);
    let conv_out = ap(layout.conv_out);
    let fea = ap(layout.fea);
    let up0_out = ap(layout.up0_out);
    let up_in = ap(layout.up_in);
    let up_big = ap(layout.up_big);
    let up_out = ap(layout.up_out);
    let up_last = ap(layout.up_last);
    let precision_suffix = if fp16 { "fp16" } else { "mixed" };
    let q = qkv;
    let k = qkv.wrapping_byte_add(plane);
    let gated = qkv.wrapping_byte_add(2 * plane);
    let hidden0 = hidden;
    let hidden1 = hidden.wrapping_byte_add(plane);

    list.push(
        "dat2_pack",
        grid_x(tokens * 8, 256),
        256,
        vec![
            Arg::Address(in_packed),
            Arg::Address(input),
            Arg::Int(n),
            Arg::Int(h),
            Arg::Int(w),
            Arg::Int(io_half),
        ],
    )?;
    push_conv3(
        &mut list,
        fea,
        in_packed,
        wptr(net.conv_first_w),
        h,
        w,
        n,
        8,
        8,
        PAD as i32,
        PAD as i32,
    )?;
    list.push(
        "dat2_ln_init",
        grid_x(tokens, 8),
        256,
        vec![
            Arg::Address(res),
            Arg::Address(fea),
            Arg::Address(wptr(net.conv_first_b)),
            Arg::Address(wptr(net.before_rg_g)),
            Arg::Address(wptr(net.before_rg_b)),
            Arg::Int(tokens_i),
            Arg::Int(res_half),
        ],
    )?;

    let dw_grid = |h: i32, w: i32, batch: i32| -> [u32; 3] {
        [
            3,
            cdiv(w as usize, 16),
            (batch as usize * (h as usize).div_ceil(16)) as u32,
        ]
    };
    let padded_h = (h + 31) / 32 * 32;
    let padded_w = (w + 31) / 32 * 32;
    let windows0 = ((padded_h / 8) as usize) * ((padded_w / 32) as usize);
    let windows1 = ((padded_h / 32) as usize) * ((padded_w / 8) as usize);

    let groups = net.groups.len();
    for group_idx in 0..groups {
        let group = &net.groups[group_idx];
        let first_block = &group.blocks[0];
        if list.no_matmul {
            if group_idx == 0 {
                list.push(
                    "dat2_group_start",
                    grid_x(tokens, 8),
                    256,
                    vec![
                        Arg::Address(res),
                        Arg::Address(null),
                        Arg::Address(null),
                        Arg::Address(norm),
                        Arg::Int(tokens_i),
                        Arg::Int(res_half),
                        Arg::Int(0),
                    ],
                )?;
            } else {
                let previous_bias = net.groups[group_idx - 1].conv_b;
                list.push(
                    "dat2_group_start",
                    grid_x(tokens, 8),
                    256,
                    vec![
                        Arg::Address(res),
                        Arg::Address(conv_out),
                        Arg::Address(wptr(previous_bias)),
                        Arg::Address(norm),
                        Arg::Int(tokens_i),
                        Arg::Int(res_half),
                        Arg::Int(1),
                    ],
                )?;
            }
            list.push(
                "dat2_qkv",
                [cdiv(tokens, 64), 6, 1],
                128,
                vec![
                    Arg::Address(qkv),
                    Arg::Address(norm),
                    Arg::Address(wptr(first_block.qkv_w)),
                    Arg::Address(wptr(first_block.qkv_b)),
                    Arg::Int(tokens_i),
                    Arg::Int(PAD as i32),
                ],
            )?;
        } else {
            let (conv, conv_bias) = if group_idx == 0 {
                (null, null)
            } else {
                (conv_out, wptr(net.groups[group_idx - 1].conv_b))
            };
            list.push(
                &format!("dat2_ln_qkv_{precision_suffix}"),
                [cdiv(tokens, 64), 1, 1],
                384,
                vec![
                    Arg::Address(qkv),
                    Arg::Address(res),
                    Arg::Address(wptr(first_block.qkv_w)),
                    Arg::Address(wptr(first_block.qkv_b)),
                    Arg::Address(conv),
                    Arg::Address(conv_bias),
                    Arg::Int(tokens_i),
                ],
            )?;
        }

        for (block_index, block) in group.blocks.iter().enumerate() {
            if block.spatial {
                list.push(
                    "dat2_zero",
                    grid_x(n_us * PAD, 256),
                    256,
                    vec![Arg::Address(sums), Arg::Int(sums_count)],
                )?;
                let (shifted, sy0, sx0, sy1, sx1) = if block.shifted {
                    (true, 4, 16, 16, 4)
                } else {
                    (false, 0, 0, 0, 0)
                };
                let attn_name = if shifted {
                    "dat2_spatial_attn_shifted"
                } else {
                    "dat2_spatial_attn"
                };
                let (grid0, threads0, grid1, threads1) = if list.no_matmul {
                    (
                        [windows0 as u32, 3, n as u32],
                        256u32,
                        [windows1 as u32, 3, n as u32],
                        256u32,
                    )
                } else {
                    (
                        [windows0 as u32, 3, n as u32],
                        512u32,
                        [windows1 as u32, 3, n as u32],
                        512u32,
                    )
                };
                list.push(
                    attn_name,
                    grid0,
                    threads0,
                    vec![
                        Arg::Address(q),
                        Arg::Address(qkv),
                        Arg::Address(wptr(block.pos0)),
                        Arg::Int(n),
                        Arg::Int(h),
                        Arg::Int(w),
                        Arg::Int(8),
                        Arg::Int(32),
                        Arg::Int(sy0),
                        Arg::Int(sx0),
                        Arg::Int(padded_h),
                        Arg::Int(padded_w),
                        Arg::Int(0),
                    ],
                )?;
                list.push(
                    attn_name,
                    grid1,
                    threads1,
                    vec![
                        Arg::Address(q),
                        Arg::Address(qkv),
                        Arg::Address(wptr(block.pos1)),
                        Arg::Int(n),
                        Arg::Int(h),
                        Arg::Int(w),
                        Arg::Int(32),
                        Arg::Int(8),
                        Arg::Int(sy1),
                        Arg::Int(sx1),
                        Arg::Int(padded_h),
                        Arg::Int(padded_w),
                        Arg::Int(3),
                    ],
                )?;
                list.push(
                    "dat2_depthwise",
                    dw_grid(h, w, n),
                    256,
                    vec![
                        Arg::Address(k),
                        Arg::Address(qkv.wrapping_byte_add(2 * plane)),
                        Arg::Address(wptr(block.dw_w)),
                        Arg::Address(wptr(block.dw_b)),
                        Arg::Address(sums),
                        Arg::Int(n),
                        Arg::Int(h),
                        Arg::Int(w),
                        Arg::Int(1),
                        Arg::Int(0),
                        Arg::Address(null),
                    ],
                )?;
                list.push(
                    "dat2_channel_map",
                    [n as u32, 1, 1],
                    256,
                    vec![
                        Arg::Address(cmap),
                        Arg::Address(sums),
                        Arg::Address(wptr(block.ci_w1)),
                        Arg::Address(wptr(block.ci_b1)),
                        Arg::Address(wptr(block.ci_w2)),
                        Arg::Address(wptr(block.ci_b2)),
                        Arg::Int(n),
                        Arg::Int(area_i),
                    ],
                )?;
                if list.no_matmul {
                    list.push(
                        "dat2_interaction",
                        grid_x(tokens, 8),
                        256,
                        vec![
                            Arg::Address(mix),
                            Arg::Address(q),
                            Arg::Address(k),
                            Arg::Address(cmap),
                            Arg::Address(wptr(block.si_w1)),
                            Arg::Address(wptr(block.si_b1)),
                            Arg::Address(wptr(block.si_w2)),
                            Arg::Address(wptr(block.si_b2)),
                            Arg::Int(tokens_i),
                            Arg::Int(area_i),
                            Arg::Int(1),
                        ],
                    )?;
                }
            } else {
                let gram_threads = if list.no_matmul { 256 } else { 128 };
                list.push(
                    "dat2_channel_gram",
                    [GRAM_SPLITS as u32, 6, n as u32],
                    gram_threads,
                    vec![
                        Arg::Address(gram),
                        Arg::Address(qkv),
                        Arg::Int(n),
                        Arg::Int(area_i),
                    ],
                )?;
                list.push(
                    "dat2_channel_softmax",
                    [180, n as u32, 1],
                    32,
                    vec![
                        Arg::Address(attn_mat),
                        Arg::Address(gram),
                        Arg::Address(wptr(block.temp)),
                        Arg::Int(n),
                    ],
                )?;
                list.push(
                    "dat2_zero",
                    grid_x(n_us * PAD, 256),
                    256,
                    vec![Arg::Address(sums), Arg::Int(sums_count)],
                )?;
                let (apply_grid, apply_threads) = if list.no_matmul {
                    ([cdiv(area, 128), 6, n as u32], 256u32)
                } else {
                    ([cdiv(area, 256), 6, n as u32], 128u32)
                };
                list.push(
                    "dat2_channel_apply",
                    apply_grid,
                    apply_threads,
                    vec![
                        Arg::Address(q),
                        Arg::Address(qkv),
                        Arg::Address(attn_mat),
                        Arg::Address(sums),
                        Arg::Int(n),
                        Arg::Int(area_i),
                    ],
                )?;
                list.push(
                    "dat2_depthwise",
                    dw_grid(h, w, n),
                    256,
                    vec![
                        Arg::Address(k),
                        Arg::Address(qkv.wrapping_byte_add(2 * plane)),
                        Arg::Address(wptr(block.dw_w)),
                        Arg::Address(wptr(block.dw_b)),
                        Arg::Address(null),
                        Arg::Int(n),
                        Arg::Int(h),
                        Arg::Int(w),
                        Arg::Int(0),
                        Arg::Int(0),
                        Arg::Address(null),
                    ],
                )?;
                list.push(
                    "dat2_channel_map",
                    [n as u32, 1, 1],
                    256,
                    vec![
                        Arg::Address(cmap),
                        Arg::Address(sums),
                        Arg::Address(wptr(block.ci_w1)),
                        Arg::Address(wptr(block.ci_b1)),
                        Arg::Address(wptr(block.ci_w2)),
                        Arg::Address(wptr(block.ci_b2)),
                        Arg::Int(n),
                        Arg::Int(area_i),
                    ],
                )?;
                if list.no_matmul {
                    list.push(
                        "dat2_interaction",
                        grid_x(tokens, 8),
                        256,
                        vec![
                            Arg::Address(mix),
                            Arg::Address(q),
                            Arg::Address(k),
                            Arg::Address(cmap),
                            Arg::Address(wptr(block.si_w1)),
                            Arg::Address(wptr(block.si_b1)),
                            Arg::Address(wptr(block.si_w2)),
                            Arg::Address(wptr(block.si_b2)),
                            Arg::Int(tokens_i),
                            Arg::Int(area_i),
                            Arg::Int(0),
                        ],
                    )?;
                }
            }

            let x_in = if block_index == 0 { res } else { x };
            if list.no_matmul {
                let (res_grid, res_threads) = ([cdiv(tokens, 16), 1, 1], 256u32);
                list.push(
                    "dat2_gemm_res",
                    res_grid,
                    res_threads,
                    vec![
                        Arg::Address(norm),
                        Arg::Address(x),
                        Arg::Address(x_in),
                        Arg::Address(mix),
                        Arg::Address(wptr(block.proj_w)),
                        Arg::Address(wptr(block.proj_b)),
                        Arg::Int(tokens_i),
                        Arg::Int(res_half),
                        Arg::Int(0),
                    ],
                )?;
                list.push(
                    "dat2_norm_bare",
                    grid_x(tokens, 8),
                    256,
                    vec![
                        Arg::Address(norm),
                        Arg::Address(x),
                        Arg::Int(tokens_i),
                        Arg::Int(res_half),
                    ],
                )?;
                for part in 0..2usize {
                    let out_plane = hidden.wrapping_byte_add(part * plane);
                    let weight_off = block.fc1_w + part * PAD * PAD * 2;
                    let bias_off = block.fc1_b + part * PAD * 4;
                    list.push(
                        "dat2_gemm_gelu_h",
                        [cdiv(tokens, 64), 2, 1],
                        128,
                        vec![
                            Arg::Address(out_plane),
                            Arg::Address(norm),
                            Arg::Address(wptr(weight_off)),
                            Arg::Address(wptr(bias_off)),
                            Arg::Int(tokens_i),
                            Arg::Int(PAD as i32),
                            Arg::Int(PAD as i32),
                            Arg::Int(PAD as i32),
                            Arg::Int(PAD as i32),
                        ],
                    )?;
                }
                list.push(
                    "dat2_sg_norm",
                    grid_x(tokens, 8),
                    256,
                    vec![
                        Arg::Address(hidden1),
                        Arg::Address(wptr(block.sg_norm_g)),
                        Arg::Address(wptr(block.sg_norm_b)),
                        Arg::Int(tokens_i),
                    ],
                )?;
            } else {
                let name = format!(
                    "dat2_proj_fc1_{precision_suffix}_{}",
                    if block.spatial { "spatial" } else { "channel" }
                );
                list.push(
                    &name,
                    [cdiv(tokens, 64), 1, 1],
                    384,
                    vec![
                        Arg::Address(x),
                        Arg::Address(x_in),
                        Arg::Address(q),
                        Arg::Address(k),
                        Arg::Address(cmap),
                        Arg::Address(wptr(block.si_w1)),
                        Arg::Address(wptr(block.si_b1)),
                        Arg::Address(wptr(block.si_w2)),
                        Arg::Address(wptr(block.si_b2)),
                        Arg::Address(wptr(block.proj_w)),
                        Arg::Address(wptr(block.proj_b)),
                        Arg::Address(hidden),
                        Arg::Address(wptr(block.fc1_w)),
                        Arg::Address(wptr(block.fc1_b)),
                        Arg::Address(wptr(block.sg_norm_g)),
                        Arg::Address(wptr(block.sg_norm_b)),
                        Arg::Int(tokens_i),
                        Arg::Int(area_i),
                    ],
                )?;
            }
            list.push(
                "dat2_depthwise",
                dw_grid(h, w, n),
                256,
                vec![
                    Arg::Address(gated),
                    Arg::Address(hidden1),
                    Arg::Address(wptr(block.sg_conv_w)),
                    Arg::Address(wptr(block.sg_conv_b)),
                    Arg::Address(null),
                    Arg::Int(n),
                    Arg::Int(h),
                    Arg::Int(w),
                    Arg::Int(0),
                    Arg::Int(1),
                    Arg::Address(hidden0),
                ],
            )?;
            if let Some(next) = group.blocks.get(block_index + 1) {
                if list.no_matmul {
                    list.push(
                        "dat2_gemm_res",
                        [cdiv(tokens, 16), 1, 1],
                        256,
                        vec![
                            Arg::Address(norm),
                            Arg::Address(x),
                            Arg::Address(x),
                            Arg::Address(gated),
                            Arg::Address(wptr(block.fc2_w)),
                            Arg::Address(wptr(block.fc2_b)),
                            Arg::Int(tokens_i),
                            Arg::Int(res_half),
                            Arg::Int(0),
                        ],
                    )?;
                    list.push(
                        "dat2_norm_bare",
                        grid_x(tokens, 8),
                        256,
                        vec![
                            Arg::Address(norm),
                            Arg::Address(x),
                            Arg::Int(tokens_i),
                            Arg::Int(res_half),
                        ],
                    )?;
                    list.push(
                        "dat2_qkv",
                        [cdiv(tokens, 64), 6, 1],
                        128,
                        vec![
                            Arg::Address(qkv),
                            Arg::Address(norm),
                            Arg::Address(wptr(next.qkv_w)),
                            Arg::Address(wptr(next.qkv_b)),
                            Arg::Int(tokens_i),
                            Arg::Int(PAD as i32),
                        ],
                    )?;
                } else {
                    list.push(
                        &format!("dat2_fc2_ln_qkv_{precision_suffix}"),
                        [cdiv(tokens, 64), 1, 1],
                        384,
                        vec![
                            Arg::Address(x),
                            Arg::Address(gated),
                            Arg::Address(wptr(block.fc2_w)),
                            Arg::Address(wptr(block.fc2_b)),
                            Arg::Address(qkv),
                            Arg::Address(wptr(next.qkv_w)),
                            Arg::Address(wptr(next.qkv_b)),
                            Arg::Int(tokens_i),
                        ],
                    )?;
                }
            } else {
                let (final_grid, final_threads) = if list.no_matmul {
                    ([cdiv(tokens, 16), 1, 1], 256u32)
                } else {
                    ([cdiv(tokens, 64), 2, 1], 128u32)
                };
                list.push(
                    "dat2_gemm_res",
                    final_grid,
                    final_threads,
                    vec![
                        Arg::Address(conv_in),
                        Arg::Address(null),
                        Arg::Address(x),
                        Arg::Address(gated),
                        Arg::Address(wptr(block.fc2_w)),
                        Arg::Address(wptr(block.fc2_b)),
                        Arg::Int(tokens_i),
                        Arg::Int(res_half),
                        Arg::Int(1),
                    ],
                )?;
                push_conv3(
                    &mut list,
                    conv_out,
                    conv_in,
                    wptr(group.conv_w),
                    h,
                    w,
                    n,
                    PAD as i32,
                    PAD as i32,
                    PAD as i32,
                    PAD as i32,
                )?;
            }
        }
    }
    let last_group_bias = net
        .groups
        .last()
        .ok_or_else(|| InferError::InvalidArgument("DAT2 has no residual groups".into()))?
        .conv_b;
    list.push(
        "dat2_group_residual",
        grid_x(tokens * PAD, 256),
        256,
        vec![
            Arg::Address(x),
            Arg::Address(res),
            Arg::Address(conv_out),
            Arg::Address(wptr(last_group_bias)),
            Arg::Int(tokens192_i),
            Arg::Int(res_half),
        ],
    )?;

    list.push(
        "dat2_ln_final",
        grid_x(tokens, 8),
        256,
        vec![
            Arg::Address(conv_in),
            Arg::Address(x),
            Arg::Address(wptr(net.final_norm_g)),
            Arg::Address(wptr(net.final_norm_b)),
            Arg::Int(tokens_i),
            Arg::Int(res_half),
        ],
    )?;
    push_conv3(
        &mut list,
        conv_out,
        conv_in,
        wptr(net.conv_after_w),
        h,
        w,
        n,
        PAD as i32,
        PAD as i32,
        PAD as i32,
        PAD as i32,
    )?;
    push_conv3(
        &mut list,
        fea,
        in_packed,
        wptr(net.conv_first_w),
        h,
        w,
        n,
        8,
        8,
        PAD as i32,
        PAD as i32,
    )?;
    list.push(
        "dat2_body_output",
        grid_x(tokens * PAD, 256),
        256,
        vec![
            Arg::Address(conv_in),
            Arg::Address(conv_out),
            Arg::Address(wptr(net.conv_after_b)),
            Arg::Address(fea),
            Arg::Address(wptr(net.conv_first_b)),
            Arg::Int(tokens192_i),
        ],
    )?;
    push_conv3(
        &mut list,
        conv_out,
        conv_in,
        wptr(net.before_up_w),
        h,
        w,
        n,
        PAD as i32,
        PAD as i32,
        64,
        64,
    )?;
    list.push(
        "dat2_bias_leaky",
        grid_x(tokens * 64, 256),
        256,
        vec![
            Arg::Address(conv_out),
            Arg::Address(wptr(net.before_up_b)),
            Arg::Int(tokens64_i),
        ],
    )?;
    push_conv3(
        &mut list,
        up0_out,
        conv_out,
        wptr(net.up0_w),
        h,
        w,
        n,
        64,
        64,
        256,
        256,
    )?;
    list.push(
        "dat2_shuffle",
        grid_x(tokens * 64, 256),
        256,
        vec![
            Arg::Address(up_in),
            Arg::Address(up0_out),
            Arg::Address(wptr(net.up0_b)),
            Arg::Int(n),
            Arg::Int(h),
            Arg::Int(w),
        ],
    )?;

    let (core, height) = shape.strip_rows();
    let rows2 = 2 * h as usize;
    let cols2 = 2 * w as usize;
    let plane_out = 4 * rows2 * cols2;
    let plane_out_i = i32_arg("output plane size", plane_out)?;
    let io_elem = if fp16 { 2 } else { 4 };
    let out_half = i32::from(fp16);
    for item in 0..n_us {
        for first in (0..rows2).step_by(core) {
            let last = (first + core).min(rows2);
            let top = first.saturating_sub(STRIP_HALO).min(rows2 - height);
            let in_off = (item * rows2 + top) * cols2 * 64 * 2;
            let up_in_ptr = up_in.wrapping_byte_add(in_off);
            let strip_sites = height * cols2;
            push_conv3(
                &mut list,
                up_big,
                up_in_ptr,
                wptr(net.up1_w),
                height as i32,
                cols2 as i32,
                1,
                64,
                64,
                256,
                256,
            )?;
            list.push(
                "dat2_shuffle",
                grid_x(strip_sites * 64, 256),
                256,
                vec![
                    Arg::Address(up_out),
                    Arg::Address(up_big),
                    Arg::Address(wptr(net.up1_b)),
                    Arg::Int(1),
                    Arg::Int(height as i32),
                    Arg::Int(cols2 as i32),
                ],
            )?;
            let h2 = 2 * height;
            let w2 = 2 * cols2;
            push_conv3(
                &mut list,
                up_last,
                up_out,
                wptr(net.last_w),
                h2 as i32,
                w2 as i32,
                1,
                64,
                64,
                8,
                8,
            )?;
            let count = 4 * (last - first) * cols2;
            let written = item * 3 * plane_out + 4 * first * cols2;
            let out_ptr = output.wrapping_byte_add(written * io_elem);
            let last_off = 4 * (first - top) * cols2 * 8 * 2;
            let up_last_ptr = up_last.wrapping_byte_add(last_off);
            list.push(
                "dat2_unpack",
                grid_x(count, 256),
                256,
                vec![
                    Arg::Address(out_ptr),
                    Arg::Address(up_last_ptr),
                    Arg::Address(wptr(net.last_b)),
                    Arg::Int(plane_out_i),
                    Arg::Int(i32_arg("unpack count", count)?),
                    Arg::Int(out_half),
                ],
            )?;
        }
    }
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

    fn capture(session: &mut Dat2HipSession, shape: Dat2Shape) -> Result<Self> {
        let device = session.device;
        let fp16 = session.fp16;
        let elem = if fp16 { 2 } else { 4 };
        let in_bytes = shape.tokens() * 3 * elem;
        let out_bytes = in_bytes * 16;
        let input = DeviceBuffer::new(device, in_bytes.max(1)).map_err(InferError::from)?;
        let output = DeviceBuffer::new(device, out_bytes.max(1)).map_err(InferError::from)?;
        let layout = arena_layout(shape, fp16, session.fp32);
        let arena = session.arena.as_ref().expect("prepared dat2 HIP arena");
        let weights = session.weights.as_ptr();
        let mut launches = build_launches(
            &session.module,
            &session.network,
            weights,
            &arena,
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

struct Dat2HipSession {
    plans: VecDeque<(Shape, Dat2Shape, HipPlan, [u64; 4])>,
    page_memory: PageMemory,
    stream: Stream,
    arena: Option<DeviceBuffer>,
    host: HostStaging,
    weights: DeviceBuffer,
    network: NetworkLayout,
    module: Module,
    device: Device,
    fp16: bool,
    fp32: bool,
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    if package.schema != ModelFamily::DAT2.expected_schema() {
        return Err(InferError::InvalidArgument(
            "Unsupported DAT2 model payload version".into(),
        ));
    }
    if !package.section(2).is_empty() || package.section(4).len() != 32 {
        return Err(InferError::InvalidArgument(
            "Invalid DAT2 model metadata".into(),
        ));
    }
    if !matches!(
        options.precision,
        Precision::Fp16 | Precision::Mixed | Precision::Fp32
    ) {
        return Err(InferError::InvalidArgument(
            "DAT2 HIP requires FP16, mixed, or FP32 precision".into(),
        ));
    }
    if let Some(name) = options.kernel_options.keys().next() {
        return Err(InferError::InvalidArgument(format!(
            "Invalid DAT2 kernel option: {name}"
        )));
    }
    let packed = NetworkLayout::build(false)?;
    if package.section(3).len() != packed.bytes {
        return Err(InferError::InvalidArgument(
            "Invalid DAT2 weight layout".into(),
        ));
    }
    let fp16 = options.precision == Precision::Fp16;
    let fp32 = options.precision == Precision::Fp32;
    let network = NetworkLayout::build(!fp32)?;
    let data = package.section(3);
    let host = if fp32 {
        data.to_vec()
    } else {
        let mut host = vec![0u8; network.bytes];
        for (src, dst) in packed.tensors.iter().zip(&network.tensors) {
            let from = &data[src.offset..src.offset + src.floats * 4];
            if dst.half {
                let to = &mut host[dst.offset..dst.offset + dst.floats * 2];
                for (h, f) in to
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(from.as_chunks::<4>().0)
                {
                    *h = float_to_half(f32::from_le_bytes(*f)).to_le_bytes();
                }
            } else {
                host[dst.offset..dst.offset + from.len()].copy_from_slice(from);
            }
        }
        host
    };
    let device = Device::open(options.device_id).map_err(InferError::from)?;
    let module = Module::dat2(device).map_err(InferError::from)?;
    let mut weights = DeviceBuffer::new(device, network.bytes.max(1)).map_err(InferError::from)?;
    weights.upload(&host).map_err(InferError::from)?;
    let stream = Stream::new(device).map_err(InferError::from)?;
    Ok(Box::new(Dat2HipSession {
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

impl Dat2HipSession {
    fn prepare(&mut self, shape: Shape) -> Result<Dat2Shape> {
        let requested = Dat2Shape::from_shape(shape)?;
        if let Some(index) = self.plans.iter().position(|entry| entry.0 == shape) {
            let entry = self.plans.remove(index).expect("cached plan index");
            self.plans.push_front(entry);
            return Ok(requested);
        }
        self.stream.synchronize().map_err(InferError::from)?;
        let layout = arena_layout(requested, self.fp16, self.fp32);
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
        let in_bytes = requested.tokens() * 3 * elem;
        let io = (in_bytes * 17) as u64;
        let buffers = [self.network.bytes as u64, layout.bytes as u64, 0, io];
        self.plans.push_front((shape, requested, plan, buffers));
        Ok(requested)
    }
}

impl Drop for Dat2HipSession {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

impl HipTilerSession for Dat2HipSession {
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
        let plan = &mut self.plans.front_mut().expect("prepared DAT2 HIP plan").2;
        (plan.input_ptr(), plan.output_ptr())
    }
    fn page_enqueue(&mut self) -> Result<()> {
        let stream = &self.stream;
        let plan = &mut self.plans.front_mut().expect("prepared DAT2 HIP plan").2;
        // SAFETY: The plan and its captured allocations remain live on the stream.
        unsafe { plan.enqueue(stream) }.map_err(InferError::from)
    }
}

impl KernelSession for Dat2HipSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "dat2",
            scale: 4,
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
        let s = Dat2Shape::from_shape(shape)?;
        let elem = if self.fp16 { 2 } else { 4 };
        let mut io = self.tensors();
        io.input.shape = shape;
        io.input.bytes = (s.tokens() * 3 * elem) as u64;
        io.output.shape = Shape::nchw(s.n as u32, 3, (s.h * 4) as u32, (s.w * 4) as u32);
        io.output.bytes = (s.tokens() * 16 * 3 * elem) as u64;
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let requested = Dat2Shape::from_shape(shape)?;
        let layout = arena_layout(requested, self.fp16, self.fp32);
        let (free, total) = self.device.memory().map_err(InferError::from)?;
        let elem = if self.fp16 { 2 } else { 4 };
        let io = if self.plans.front().is_some_and(|entry| entry.0 == shape) {
            (requested.tokens() * 3 * elem * 17) as u64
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
        let in_bytes = requested.tokens() * 3 * elem;
        let out_bytes = in_bytes * 16;
        self.host.ensure(self.device, in_bytes, out_bytes)?;
        let entry = self.plans.front_mut().expect("prepared DAT2 HIP plan");
        entry.2.run(
            &self.stream,
            &input[..in_bytes],
            &mut output[..out_bytes],
            &mut self.host,
        )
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
            "DAT2 NHWC FP32 (HIP)".into()
        } else if self.fp16 {
            "DAT2 NHWC FP16 (HIP)".into()
        } else {
            "DAT2 NHWC mixed precision (HIP)".into()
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
