//! Shape-specific scheduling, kernel binding, and HIP graph replay.

use std::ffi::c_void;
use std::ptr;

use pemulih_gambar_hip::{Device, DeviceBuffer, GraphExec, Result, Stream};

use super::super::network::{GateShape, OpKind, ResolvedModel, TensorGeom};
use super::HipSession;
use crate::kernels::hip_common::{HipArg as Arg, HipLaunches as Launches};
use crate::kernels::hip_staging::HostStaging;

const THREADS: u32 = 256;
const CONV_THREADS: u32 = 128;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct F32Op {
    input: [u64; 4],
    out: u64,
    weights: [u64; 3],
    channels: [i32; 4],
    out_channels: i32,
    h: i32,
    w: i32,
    n: i32,
    input_h: i32,
    input_w: i32,
    kind: i32,
    scratch: i32,
}

pub(super) struct Plan {
    // The executable is destroyed before the allocations captured by it.
    graph: GraphExec,
    input: DeviceBuffer,
    output: DeviceBuffer,
    _padded_io: Option<(DeviceBuffer, DeviceBuffer)>,
    _fp32_ops: Option<DeviceBuffer>,
    device: Device,
}

impl Plan {
    pub(super) fn input_ptr(&self) -> *mut c_void {
        self.input.as_ptr()
    }

    pub(super) fn output_ptr(&self) -> *mut c_void {
        self.output.as_ptr()
    }

    /// The caller must drain the session stream before replacing this plan or its arena.
    pub(super) unsafe fn enqueue(&mut self, stream: &Stream) -> Result<()> {
        // SAFETY: The caller guarantees the GPU allocations captured by the graph stay live.
        unsafe { self.graph.launch(stream) }
    }

    pub(super) fn capture(
        session: &mut HipSession,
        dims: GateShape,
        resolved: &ResolvedModel,
    ) -> Result<Self> {
        let device = session.device;
        let padded = session.model.padded(dims);
        let bytes = dims.rgb_bytes(false) as usize;
        let input = DeviceBuffer::new(device, bytes)?;
        let output = DeviceBuffer::new(device, bytes)?;
        let arena = session.arena.as_ref().expect("prepared HIP arena");
        let padded_io = (padded != dims)
            .then(|| {
                let bytes = padded.rgb_bytes(false) as usize;
                Ok((
                    DeviceBuffer::new(device, bytes)?,
                    DeviceBuffer::new(device, bytes)?,
                ))
            })
            .transpose()?;

        let tensors = &resolved.tensors;
        let batch = dims.n;
        let act = |id: i32| {
            if id > 0 && tensors[id as usize].offset >= 0 {
                arena.at(tensors[id as usize].offset as usize * batch as usize)
            } else {
                ptr::null_mut()
            }
        };
        let wt = |offset: i32| {
            if offset >= 0 {
                session.weights.at(offset as usize)
            } else {
                ptr::null_mut()
            }
        };
        let channels = |id: i32| if id >= 0 { tensors[id as usize].c } else { 0 };
        let partial = arena.at(resolved.arena_bytes.next_multiple_of(256));
        let (rgb_in, rgb_out) = padded_io.as_ref().map_or_else(
            || (input.as_ptr(), output.as_ptr()),
            |(x, y)| (x.as_ptr(), y.as_ptr()),
        );
        let mut list = Launches::new(&session.module);

        if session.fp32 {
            let ops = &session.model.ops;
            let mut ops_buf = DeviceBuffer::new(
                device,
                (ops.len() * 2).max(1) * std::mem::size_of::<F32Op>(),
            )?;
            let mut host_ops: Vec<F32Op> = Vec::with_capacity(ops.len() * 2);
            let act = |id: i32| -> u64 {
                if id > 0 && tensors[id as usize].offset >= 0 {
                    arena.at(tensors[id as usize].offset as usize * batch as usize) as u64
                } else {
                    0
                }
            };
            let wt = |offset: i32| -> u64 {
                if offset >= 0 {
                    session.weights.at(offset as usize * 2) as u64
                } else {
                    0
                }
            };
            let channels = |id: i32| if id >= 0 { tensors[id as usize].c } else { 0 };
            let padded_rgb = batch * 3 * padded.h * padded.w;
            if padded_io.is_some() {
                list.push(
                    "pad_rgb",
                    [groups(padded_rgb, THREADS), 1, 1],
                    THREADS,
                    vec![
                        rgb_in.into(),
                        input.as_ptr().into(),
                        dims.h.into(),
                        dims.w.into(),
                        padded.h.into(),
                        padded.w.into(),
                        padded_rgb.into(),
                    ],
                )?;
            }
            for op in ops {
                let o = tensors[op.out as usize];
                let source = tensors[op.input[0] as usize];
                let mut data = F32Op {
                    out: act(op.out),
                    out_channels: o.c,
                    h: o.h,
                    w: o.w,
                    n: batch,
                    input_h: source.h,
                    input_w: source.w,
                    kind: op.kind as i32,
                    ..F32Op::default()
                };
                for slot in 0..4 {
                    let id = op.input[slot];
                    if id >= 0 {
                        data.input[slot] = act(id);
                        data.channels[slot] = channels(id);
                    }
                }
                for slot in 0..3 {
                    data.weights[slot] = wt(op.weight[slot]);
                }
                let total = (o.elements() as usize) * (batch as usize);
                match op.kind {
                    OpKind::Conv => {
                        let cin = source.c - op.y;
                        let w0 = wt(op.weight[0]) as *mut c_void;
                        let bias = if op.weight[1] >= 0 {
                            wt(op.weight[1]) as *mut c_void
                        } else {
                            ptr::null_mut()
                        };
                        if op.x == 3 && source.c == 32 && o.c == 32 && op.y == 0 {
                            let idx = host_ops.len();
                            host_ops.push(data);
                            let ptr = ops_buf.at(idx * std::mem::size_of::<F32Op>());
                            list.push(
                                "gaterv3_conv3x3_32_f32",
                                [
                                    ((o.w + 15) / 16) as u32,
                                    ((o.h + 31) / 32) as u32,
                                    batch as u32,
                                ],
                                256,
                                vec![ptr.into()],
                            )?;
                        } else {
                            let sites = (batch as usize) * (o.h as usize) * (o.w as usize);
                            list.push(
                                "pgrt_f32_conv_nhwc",
                                [
                                    sites.div_ceil(64).max(1) as u32,
                                    (o.c as usize).div_ceil(32).max(1) as u32,
                                    1,
                                ],
                                256,
                                vec![
                                    (act(op.out) as *mut c_void).into(),
                                    (act(op.input[0]) as *mut c_void).into(),
                                    w0.into(),
                                    bias.into(),
                                    batch.into(),
                                    o.h.into(),
                                    o.w.into(),
                                    cin.into(),
                                    o.c.into(),
                                    op.x.into(),
                                    op.x.into(),
                                    1i32.into(),
                                    source.c.into(),
                                    op.y.into(),
                                    o.c.into(),
                                    0i32.into(),
                                    0i32.into(),
                                ],
                            )?;
                        }
                    }
                    OpKind::Rms => {
                        let idx = host_ops.len();
                        host_ops.push(data);
                        let ptr = ops_buf.at(idx * std::mem::size_of::<F32Op>());
                        let grid = ((o.pixels() as usize * batch as usize * 32).div_ceil(256))
                            .max(1) as u32;
                        list.push("gaterv3_rms_f32", [grid, 1, 1], THREADS, vec![ptr.into()])?;
                    }
                    OpKind::MeanProject => {
                        let mut mean = data;
                        mean.out = partial as u64;
                        let idx = host_ops.len();
                        host_ops.push(mean);
                        let ptr = ops_buf.at(idx * std::mem::size_of::<F32Op>());
                        list.push(
                            "gaterv3_mean_f32",
                            [((o.c + 31) / 32) as u32, batch as u32, 1],
                            THREADS,
                            vec![ptr.into()],
                        )?;
                        let mut project = data;
                        project.input[0] = partial as u64;
                        let idx = host_ops.len();
                        host_ops.push(project);
                        let ptr = ops_buf.at(idx * std::mem::size_of::<F32Op>());
                        let grid = (batch as usize * o.c as usize * 32).div_ceil(256).max(1) as u32;
                        list.push(
                            "gaterv3_project_f32",
                            [grid, 1, 1],
                            THREADS,
                            vec![ptr.into()],
                        )?;
                    }
                    OpKind::Attention => {
                        let idx = host_ops.len();
                        host_ops.push(data);
                        let ptr = ops_buf.at(idx * std::mem::size_of::<F32Op>());
                        let query_blocks = (o.pixels() + 63) / 64;
                        let grid = batch * (o.c / 32) * query_blocks;
                        list.push(
                            "gaterv3_attention_f32",
                            [grid as u32, 1, 1],
                            64,
                            vec![ptr.into()],
                        )?;
                    }
                    OpKind::Pack => {
                        data.input[0] = rgb_in as u64;
                        data.channels[0] = 3;
                        let idx = host_ops.len();
                        host_ops.push(data);
                        let ptr = ops_buf.at(idx * std::mem::size_of::<F32Op>());
                        list.push(
                            "gaterv3_ops_f32",
                            [groups(total as i32, THREADS), 1, 1],
                            THREADS,
                            vec![ptr.into()],
                        )?;
                    }
                    OpKind::Rgb => {
                        data.out = rgb_out as u64;
                        data.input[1] = rgb_in as u64;
                        data.channels[1] = 3;
                        let idx = host_ops.len();
                        host_ops.push(data);
                        let ptr = ops_buf.at(idx * std::mem::size_of::<F32Op>());
                        list.push(
                            "gaterv3_ops_f32",
                            [groups(total as i32, THREADS), 1, 1],
                            THREADS,
                            vec![ptr.into()],
                        )?;
                    }
                    _ => {
                        let idx = host_ops.len();
                        host_ops.push(data);
                        let ptr = ops_buf.at(idx * std::mem::size_of::<F32Op>());
                        list.push(
                            "gaterv3_ops_f32",
                            [groups(total as i32, THREADS), 1, 1],
                            THREADS,
                            vec![ptr.into()],
                        )?;
                    }
                }
            }
            if padded_io.is_some() {
                let actual = batch * 3 * dims.h * dims.w;
                list.push(
                    "crop_rgb",
                    [groups(actual, THREADS), 1, 1],
                    THREADS,
                    vec![
                        output.as_ptr().into(),
                        rgb_out.into(),
                        dims.h.into(),
                        dims.w.into(),
                        padded.h.into(),
                        padded.w.into(),
                        actual.into(),
                    ],
                )?;
            }
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    host_ops.as_ptr().cast::<u8>(),
                    host_ops.len() * std::mem::size_of::<F32Op>(),
                )
            };
            ops_buf.upload(bytes)?;
            let graph = session.stream.capture(|stream| list.enqueue(stream))?;
            return Ok(Self {
                graph,
                input,
                output,
                _padded_io: padded_io,
                _fp32_ops: Some(ops_buf),
                device,
            });
        }

        macro_rules! launch {
            ($name:expr, $blocks:expr, $($args:expr),+ $(,)?) => {
                list.push($name, [$blocks, 1, 1], THREADS, vec![$(Arg::from($args)),+])?
            };
        }

        let padded_rgb = batch * 3 * padded.h * padded.w;
        if padded_io.is_some() {
            launch!(
                "pad_rgb",
                groups(padded_rgb, THREADS),
                rgb_in,
                input.as_ptr(),
                dims.h,
                dims.w,
                padded.h,
                padded.w,
                padded_rgb
            );
        }
        let ops = &session.model.ops;
        let mut uses = vec![0usize; tensors.len()];
        for op in ops {
            for &id in &op.input {
                if id >= 0 {
                    uses[id as usize] += 1;
                }
            }
        }

        let mut i = 0;
        while let Some(op) = ops.get(i) {
            let op_index = i;
            if resolved.fused_concat[op_index] {
                i += 1;
                continue;
            }
            let o = tensors[op.out as usize];
            let source = tensors[op.input[0] as usize];
            let pixels = o.pixels();
            let sites = pixels * batch;
            let total = sites * o.c;
            let pairs = total / 2;
            let channels2 = o.c / 2;
            let [a, b, c, d] = op.input.map(act);
            let [mut w0, w1, _] = op.weight.map(wt);
            let y = act(op.out);
            let norm_blocks = groups(sites, if o.c == 32 { 16 } else { 8 });
            i += 1;

            match op.kind {
                OpKind::Pack => launch!("pack", groups(total, THREADS), y, rgb_in, pixels, total),
                OpKind::Conv => {
                    if op_index > 0 && resolved.fused_concat[op_index - 1] {
                        let cat = ops[op_index - 1];
                        let x0 = act(cat.input[0]);
                        let x1 = act(cat.input[1]);
                        let x2 = act(cat.input[2]);
                        let x3 = act(cat.input[3]);
                        let px = sites as i32;
                        launch!(
                            "concat_conv1x1_32",
                            groups(px, 128),
                            y,
                            x0,
                            x1,
                            x2,
                            x3,
                            w0,
                            w1,
                            px
                        );
                        continue;
                    }
                    let spatial = op.x == 3;
                    let stride = source.c;
                    let cin = stride - op.y;
                    if !spatial && cin == 512 && o.c == 2560 && session.module.no_matmul() {
                        list.push(
                            "conv1x1_512_2560_lds",
                            [groups(sites, 128), groups(o.c, 32), 1],
                            256,
                            vec![
                                y.into(),
                                a.wrapping_byte_add(op.y as usize * 2).into(),
                                w0.into(),
                                w1.into(),
                                sites.into(),
                                stride.into(),
                            ],
                        )?;
                        continue;
                    }
                    let tiles = groups(sites, 16);
                    let mut out = y;
                    let mut skip = ptr::null_mut();
                    let mut extra: Option<(*mut c_void, i32)> = None;
                    let (mut name, tile_channels) = match (spatial, cin, o.c) {
                        (true, 32, 32) => {
                            let (plain, silu, span) = if o.h == 128 && o.w == 128 {
                                (
                                    "conv3x3_32_32_halo",
                                    "conv3x3_32_32_halo_silu",
                                    "conv3x3_32_32_halo_span",
                                )
                            } else if !session.module.no_matmul() {
                                (
                                    "conv3x3_32_32_halo_dynamic",
                                    "conv3x3_32_32_halo_silu_dynamic",
                                    "conv3x3_32_32_halo_span_dynamic",
                                )
                            } else {
                                ("conv3x3_32_32", "conv3x3_32_32_silu", "conv3x3_32_32_span")
                            };
                            let next = &ops[i];
                            let target = tensors[next.out as usize];
                            let fused = uses[op.out as usize] == 1
                                && next.input[0] == op.out
                                && !overlaps(source, target);
                            let name = if fused && next.kind == OpKind::Silu {
                                out = act(next.out);
                                i += 1;
                                silu
                            } else if fused
                                && next.kind == OpKind::Span
                                && !overlaps(tensors[next.input[1] as usize], target)
                            {
                                out = act(next.out);
                                skip = act(next.input[1]);
                                i += 1;
                                span
                            } else {
                                plain
                            };
                            (name, 32)
                        }
                        (true, cin, cout)
                            if !session.module.no_matmul()
                                && cin >= 32
                                && cin % 32 == 0
                                && !(cin == 32 && cout == 32)
                                && cout >= 128
                                && cout % 128 == 0
                                && (batch as u32)
                                    * ((o.w + 7) / 8) as u32
                                    * ((o.h + 7) / 8) as u32
                                    * (cout / 128) as u32
                                    >= 64 =>
                        {
                            ("conv3x3_halo8x8_128", 128)
                        }
                        (true, cin, cout)
                            if !session.module.no_matmul()
                                && cin >= 32
                                && cin % 32 == 0
                                && !(cin == 32 && cout == 32)
                                && cout >= 64
                                && cout % 64 == 0
                                && (batch as u32)
                                    * ((o.w + 7) / 8) as u32
                                    * ((o.h + 7) / 8) as u32
                                    * (cout / 64) as u32
                                    >= 48 =>
                        {
                            ("conv3x3_halo8x8_64", 64)
                        }
                        (true, _, cout) if cout % 32 == 0 => ("conv3x3_32", 32),
                        (true, _, _) => (
                            "conv3x3_16",
                            if session.module.no_matmul() { 8 } else { 16 },
                        ),
                        (false, 32, 96) => ("conv1x1_32_96", 96),
                        (false, 32, 64) if !session.module.no_matmul() => ("conv1x1_32_64", 64),
                        (false, 48, 32) if !session.module.no_matmul() => ("conv1x1_48_32_lds", 32),
                        (false, cin, cout)
                            if !session.module.no_matmul()
                                && cin >= 64
                                && cin % 16 == 0
                                && cout >= 128
                                && cout % 128 == 0
                                && groups(sites, 64) * groups(cout, 128) >= 96 =>
                        {
                            ("conv1x1_64x128_lds", 128)
                        }
                        (false, cin, cout)
                            if !session.module.no_matmul()
                                && cin >= 64
                                && cin % 16 == 0
                                && cout >= 64
                                && cout % 64 == 0
                                && groups(sites, 64) * groups(cout, 64) >= 48 =>
                        {
                            ("conv1x1_64x64_lds", 64)
                        }
                        (false, cin, cout) if cout % 32 == 0 && cin % 16 == 0 && cin >= 64 => {
                            ("conv1x1_32_lds", 32)
                        }
                        (false, _, cout) if cout % 32 == 0 => ("conv1x1_32", 32),
                        (false, _, _) => (
                            "conv1x1_16",
                            if session.module.no_matmul() { 8 } else { 16 },
                        ),
                    };
                    if !spatial && !session.module.no_matmul() && uses[op.out as usize] == 1 {
                        if let Some(next) = ops.get(i) {
                            let target = tensors[next.out as usize];
                            if cin == 512
                                && o.c == 512
                                && op.weight[1] < 0
                                && next.kind == OpKind::Gate
                                && next.input[1] == op.out
                                && matches!(name, "conv1x1_64x64_lds" | "conv1x1_32_lds")
                                && !overlaps(source, target)
                                && !overlaps(tensors[next.input[0] as usize], target)
                            {
                                out = act(next.out);
                                extra = Some((
                                    act(next.input[0]),
                                    tensors[next.input[0] as usize].c,
                                ));
                                name = if name == "conv1x1_64x64_lds" {
                                    "conv1x1_64x64_lds_gate"
                                } else {
                                    "conv1x1_32_lds_gate"
                                };
                                i += 1;
                            } else if next.kind == OpKind::GlobalSkip
                                && next.input[0] == op.out
                                && !ops
                                    .get(i + 1)
                                    .is_some_and(|n| n.kind == OpKind::Rms && n.input[1] >= 0)
                                && !overlaps(source, target)
                                && (next.input[1] < 0
                                    || !overlaps(tensors[next.input[1] as usize], target))
                                && matches!(
                                    name,
                                    "conv1x1_64x128_lds"
                                        | "conv1x1_64x64_lds"
                                        | "conv1x1_32_lds"
                                        | "conv1x1_48_32_lds"
                                )
                            {
                                out = act(next.out);
                                skip = act(next.input[1]);
                                extra = Some((wt(next.weight[0]), 0));
                                name = match name {
                                    "conv1x1_64x128_lds" => "conv1x1_64x128_lds_gskip",
                                    "conv1x1_64x64_lds" => "conv1x1_64x64_lds_gskip",
                                    "conv1x1_32_lds" => "conv1x1_32_lds_gskip",
                                    "conv1x1_48_32_lds" => "conv1x1_48_32_lds_gskip",
                                    _ => unreachable!(),
                                };
                                i += 1;
                            }
                        }
                    }
                    if spatial
                        && cin == 32
                        && o.c == 32
                        && session.module.no_matmul()
                        && let Some(&offset) = session.winograd_weights.get(&op.weight[0])
                    {
                        w0 = session.weights.at(offset);
                        name = match name {
                            "conv3x3_32_32_halo" | "conv3x3_32_32" => "winograd32",
                            "conv3x3_32_32_halo_silu" | "conv3x3_32_32_silu" => "winograd32_silu",
                            "conv3x3_32_32_halo_span" | "conv3x3_32_32_span" => "winograd32_span",
                            _ => name,
                        };
                    }
                    let a = a.wrapping_byte_add(op.y as usize * 2);
                    let (grid_blocks, threads) = if name.starts_with("winograd") {
                        (tiles.div_ceil(CONV_THREADS / 32), CONV_THREADS)
                    } else if name == "conv3x3_halo8x8_128" {
                        (
                            batch as u32 * ((o.w + 7) / 8) as u32 * ((o.h + 7) / 8) as u32,
                            256,
                        )
                    } else if name == "conv3x3_halo8x8_64" {
                        (
                            batch as u32 * ((o.w + 7) / 8) as u32 * ((o.h + 7) / 8) as u32,
                            CONV_THREADS,
                        )
                    } else if name.starts_with("conv1x1_64x128_lds") {
                        (groups(sites, 64), 256)
                    } else if name.starts_with("conv1x1_64x64_lds")
                        || name.starts_with("conv1x1_48_32_lds")
                    {
                        (groups(sites, 64), CONV_THREADS)
                    } else if name.contains("halo_") && name.ends_with("_dynamic") {
                        (
                            batch as u32 * ((o.w + 31) / 32) as u32 * ((o.h + 1) / 2) as u32,
                            CONV_THREADS,
                        )
                    } else if session.module.no_matmul() {
                        (groups(sites, 128), 256)
                    } else {
                        (tiles.div_ceil(CONV_THREADS / 32), CONV_THREADS)
                    };
                    let grid = [grid_blocks, groups(o.c, tile_channels), 1];
                    let mut args = vec![
                        out.into(),
                        a.into(),
                        w0.into(),
                        w1.into(),
                        o.h.into(),
                        o.w.into(),
                        stride.into(),
                        cin.into(),
                        o.c.into(),
                        batch.into(),
                        skip.into(),
                    ];
                    if let Some((extra_ptr, extra_stride)) = extra {
                        args.push(extra_ptr.into());
                        args.push(extra_stride.into());
                    }
                    list.push(name, grid, threads, args)?;
                }
                OpKind::Rms => launch!(&format!("rms{}", o.c), norm_blocks, y, a, w0, w1, sites),
                OpKind::Local => {
                    let pool_fused = ops.get(i).is_some_and(|next| {
                        next.kind == OpKind::MeanProject && next.input[0] == op.out
                    });
                    if o.c == 32 && pool_fused {
                        let chunks = groups(pixels, 64) as i32;
                        let blocks = (batch * chunks) as u32;
                        if o.h == 128 && o.w == 128 {
                            let kernel = if session.module.no_matmul() {
                                "gate_pool32"
                            } else {
                                "gate_pool32_hip"
                            };
                            launch!(kernel, blocks, y, partial, a, w0, w1);
                        } else {
                            launch!(
                                "gate_pool32_dynamic",
                                blocks,
                                y,
                                partial,
                                a,
                                w0,
                                w1,
                                o.h,
                                o.w,
                                chunks
                            );
                        }
                        let next = &ops[i];
                        i += 1;
                        push_mean_project(
                            &mut list,
                            batch,
                            o.c,
                            [
                                act(next.out),
                                partial,
                                wt(next.weight[0]),
                                wt(next.weight[1]),
                            ],
                            pixels,
                            chunks,
                        )?;
                    } else if !session.module.no_matmul()
                        && pool_fused
                        && matches!(o.c, 64 | 128 | 256)
                        && o.h == 4096 / o.c
                        && o.w == o.h
                    {
                        let chunk = match o.c {
                            64 => 64,
                            128 => 32,
                            256 => 16,
                            _ => unreachable!(),
                        };
                        let chunks = groups(pixels, chunk) as i32;
                        let blocks = (batch * chunks) as u32;
                        launch!(
                            &format!("gate_pool{}_hip", o.c),
                            blocks,
                            y,
                            partial,
                            a,
                            w0,
                            w1
                        );
                        let next = &ops[i];
                        i += 1;
                        push_mean_project(
                            &mut list,
                            batch,
                            o.c,
                            [
                                act(next.out),
                                partial,
                                wt(next.weight[0]),
                                wt(next.weight[1]),
                            ],
                            pixels,
                            chunks,
                        )?;
                    } else if o.h == 4096 / o.c && o.w == o.h {
                        launch!(
                            &format!("local_gate{}", o.c),
                            groups(pairs, THREADS),
                            y,
                            a,
                            w0,
                            w1,
                            pairs
                        );
                    } else {
                        launch!(
                            &format!("local_gate{}_dynamic", o.c),
                            groups(pairs, THREADS),
                            y,
                            a,
                            w0,
                            w1,
                            o.h,
                            o.w,
                            pairs
                        );
                    }
                }
                OpKind::MeanProject => {
                    let chunks = groups(source.pixels(), 256) as i32;
                    if o.c % 64 == 0 {
                        launch!(
                            "mean_partial_dynamic_hip",
                            (batch * (o.c / 64) * chunks) as u32,
                            partial,
                            a,
                            source.pixels(),
                            o.c,
                            chunks
                        );
                    } else {
                        launch!(
                            "mean_partial_dynamic",
                            (batch * (o.c / 32) * chunks) as u32,
                            partial,
                            a,
                            source.pixels(),
                            o.c,
                            chunks
                        );
                    }
                    push_mean_project(
                        &mut list,
                        batch,
                        o.c,
                        [y, partial, w0, w1],
                        source.pixels(),
                        chunks,
                    )?;
                }
                OpKind::LocalSkip | OpKind::GlobalSkip => {
                    let local = op.kind == OpKind::LocalSkip;
                    if let Some(next) = ops
                        .get(i)
                        .filter(|n| n.kind == OpKind::Rms && n.input[1] >= 0)
                    {
                        i += 1;
                        let prefix = if local { "local_norm" } else { "global_norm" };
                        launch!(
                            &format!("{prefix}{}", o.c),
                            norm_blocks,
                            y,
                            act(next.out),
                            a,
                            b,
                            c,
                            w0,
                            wt(next.weight[0]),
                            wt(next.weight[1]),
                            pixels,
                            sites
                        );
                    } else if local {
                        launch!(
                            "local_skip",
                            groups(pairs, THREADS),
                            y,
                            a,
                            b,
                            c,
                            w0,
                            pixels,
                            channels2,
                            pairs
                        );
                    } else {
                        launch!(
                            "global_skip",
                            groups(pairs, THREADS),
                            y,
                            a,
                            b,
                            w0,
                            channels2,
                            pairs
                        );
                    }
                }
                OpKind::Inception => {
                    let channels = 2 * o.c / 3;
                    if o.h == 4096 / channels && o.w == o.h {
                        let blocks = if !session.module.no_matmul() && channels == 32 {
                            (batch * 64) as u32
                        } else if !session.module.no_matmul() && channels == 64 {
                            (batch * 32) as u32
                        } else {
                            let band = channels / 16;
                            let identity = channels2 - 3 * band;
                            let band_blocks = if channels == 32 && session.module.no_matmul() {
                                groups(sites, THREADS)
                            } else {
                                3 * groups(sites * band, THREADS)
                            };
                            groups(sites * identity, THREADS) + band_blocks
                        };
                        launch!(
                            &format!("inception_bands{channels}"),
                            blocks,
                            y,
                            a,
                            w0,
                            w1,
                            sites
                        );
                    } else {
                        launch!(
                            &format!("inception{channels}_dynamic"),
                            groups(pairs, THREADS),
                            y,
                            a,
                            w0,
                            w1,
                            o.h,
                            o.w,
                            0,
                            pairs
                        );
                    }
                }
                OpKind::Shuffle => launch!(
                    "shuffle",
                    groups(total, THREADS),
                    y,
                    a,
                    o.h,
                    o.w,
                    o.c,
                    0,
                    total
                ),
                OpKind::Concat => launch!(
                    "concat",
                    groups(total / 8, THREADS),
                    y,
                    a,
                    b,
                    c,
                    d,
                    source.c / 8,
                    channels(op.input[1]) / 8,
                    channels(op.input[2]) / 8,
                    channels(op.input[3]) / 8,
                    o.c / 8,
                    total / 8
                ),
                OpKind::Silu => launch!("silu", groups(pairs, THREADS), y, a, pairs),
                OpKind::Span => launch!("span_gate", groups(pairs, THREADS), y, a, b, pairs),
                OpKind::Depthwise => {
                    if !session.module.no_matmul()
                        && o.h == 8
                        && o.w == 8
                        && uses[op.out as usize] == 1
                        && ops.get(i).is_some_and(|next| {
                            next.kind == OpKind::Attention
                                && next.input[0] == op.out
                                && !overlaps(source, tensors[next.out as usize])
                        })
                    {
                        let next = &ops[i];
                        i += 1;
                        launch!(
                            "depthwise_attention_hip",
                            (batch * 16) as u32,
                            act(next.out),
                            a,
                            w0,
                            w1,
                            source.c
                        );
                    } else if o.h == 8 && o.w == 8 {
                        launch!(
                            "depthwise_hip",
                            groups(total / 2, THREADS),
                            y,
                            a,
                            w0,
                            w1,
                            source.c,
                            total
                        );
                    } else {
                        launch!(
                            "depthwise_hip_dynamic",
                            groups(total / 2, THREADS),
                            y,
                            a,
                            w0,
                            w1,
                            source.c,
                            o.h,
                            o.w,
                            total
                        );
                    }
                }
                OpKind::Attention => {
                    // The exporter requires spatial attention. Legacy temperatures
                    // in the package are unused by this execution path.
                    let heads = (batch * 16) as u32;
                    if pixels == 64 {
                        launch!("attention", heads, y, a);
                    } else {
                        list.push(
                            "attention_dynamic",
                            [heads * groups(pixels, 4), 1, 1],
                            128,
                            vec![y.into(), a.into(), pixels.into()],
                        )?;
                    }
                }
                OpKind::Gate => launch!("gate", groups(total, THREADS), y, a, b, source.c, total),
                OpKind::Add => launch!("add", groups(total, THREADS), y, a, b, total),
                OpKind::Rgb => launch!(
                    "rgb",
                    groups(total, THREADS),
                    rgb_out,
                    a,
                    rgb_in,
                    w0,
                    pixels,
                    total
                ),
                OpKind::ShuffleConcat => launch!(
                    "shuffle_concat",
                    groups(pairs, THREADS),
                    y,
                    a,
                    b,
                    o.h,
                    o.w,
                    channels2,
                    pairs
                ),
            }
        }
        if padded_io.is_some() {
            let actual = batch * 3 * dims.h * dims.w;
            launch!(
                "crop_rgb",
                groups(actual, THREADS),
                output.as_ptr(),
                rgb_out,
                dims.h,
                dims.w,
                padded.h,
                padded.w,
                actual
            );
        }

        let graph = session.stream.capture(|stream| list.enqueue(stream))?;
        Ok(Self {
            graph,
            input,
            output,
            _padded_io: padded_io,
            _fp32_ops: None,
            device,
        })
    }

    pub(super) fn run(
        &mut self,
        stream: &Stream,
        input: &[u8],
        output: &mut [u8],
        staging: &mut HostStaging,
    ) -> Result<()> {
        self.device.select()?;
        // SAFETY: The graph and copies are on one stream. The preceding run drained
        // that stream, and the buffers and module outlive the submitted work.
        let (host_input, host_output) = staging.parts();
        unsafe {
            host_input.write(input);
            let status = stream
                .upload_at(&mut self.input, 0, host_input, 0, input.len())
                .and_then(|()| self.graph.launch(stream))
                .and_then(|()| stream.download_at(host_output, 0, &self.output, 0, output.len()));
            // Drain the stream even if submission failed partway through.
            let synchronized = stream.synchronize();
            status?;
            synchronized?;
            host_output.read(output);
        }
        Ok(())
    }
}

fn groups(count: i32, size: u32) -> u32 {
    (count as u32).div_ceil(size)
}

fn overlaps(a: TensorGeom, b: TensorGeom) -> bool {
    let a_base = a.offset as usize;
    let b_base = b.offset as usize;
    a_base < b_base + b.elements() as usize * 2 && b_base < a_base + a.elements() as usize * 2
}

fn push_mean_project(
    list: &mut Launches<'_>,
    batch: i32,
    channels: i32,
    buffers: [*mut c_void; 4],
    pixels: i32,
    chunks: i32,
) -> Result<()> {
    let (name, per_block) = if batch == 1 {
        ("mean_project_split_hip", 4)
    } else {
        ("mean_project_split8_hip", 8)
    };
    let blocks = (batch as u32) * groups(channels, per_block);
    let mut args = Vec::from(buffers.map(Arg::from));
    args.extend([pixels, channels, chunks].map(Arg::from));
    list.push(name, [blocks, 1, 1], 128, args)
}
