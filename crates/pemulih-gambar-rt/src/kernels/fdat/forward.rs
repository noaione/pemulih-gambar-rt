//! FDAT forward pass. The half modes fuse each linear layer with the LayerNorm, residual and
//! activation around it, FP32 runs cuBLASLt; dense convolutions are cuDNN NHWC plans.

use std::collections::hash_map::Entry;
use std::ffi::c_void;
use std::ops::Range;

use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::{
    GemmIo, PlanShape, bind_conv_variant, cudnn_backend_execute, launch_kernel, memset_d32_async,
};

use super::layout::Block;
use super::{FdatSession, FdatShape, RGB_LANES, UP1_LANES, gram_splits};
use crate::error::{InferError, Result};

/// Kernel names without their `_h{heads}_{precision}` suffix, and whether FP32 and the half modes
/// have them.
pub(super) const KERNELS: usize = 25;
pub(super) const KERNEL_NAMES: [(&str, [bool; 2]); KERNELS] = [
    ("pack", [true, true]),
    ("unpack", [true, true]),
    ("init", [true, true]),
    ("trunk_sum", [true, true]),
    ("body_sum", [true, true]),
    ("shuffle_gelu", [true, false]),
    ("shuffle", [true, false]),
    ("branch", [true, true]),
    ("smix", [true, false]),
    ("channel_map", [true, true]),
    ("channel_softmax", [true, true]),
    ("gram", [true, false]),
    ("channel_apply", [true, false]),
    ("spatial", [true, false]),
    ("norm", [true, false]),
    ("residual_spatial", [true, false]),
    ("residual_channel", [true, false]),
    ("ln_attn", [false, true]),
    ("proj_fc1_spatial", [false, true]),
    ("proj_fc1_channel", [false, true]),
    ("fc2", [false, true]),
    ("fc2_gram", [false, true]),
    ("fc2_attn", [false, true]),
    ("upsample_gelu", [false, true]),
    ("upsample_rgb", [false, true]),
];

/// Positions in `KERNEL_NAMES`.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum K {
    Pack,
    Unpack,
    Init,
    TrunkSum,
    BodySum,
    ShuffleGelu,
    Shuffle,
    Branch,
    Smix,
    ChannelMap,
    ChannelSoftmax,
    Gram,
    ChannelApply,
    Spatial,
    Norm,
    ResidualSpatial,
    ResidualChannel,
    LnAttn,
    ProjFc1Spatial,
    ProjFc1Channel,
    Fc2,
    Fc2Gram,
    Fc2Attn,
    UpsampleGelu,
    UpsampleRgb,
}

#[derive(Clone, Copy)]
enum Arg {
    Ptr(CUdeviceptr),
    I32(i32),
}
use Arg::{I32, Ptr};

#[derive(Clone, Copy)]
struct Ctx {
    stream: CUstream,
    n: i32,
    h: i32,
    w: i32,
    area: usize,
    tokens: usize,
    plane_bytes: u64,
    x: CUdeviceptr,
    res: CUdeviceptr,
    /// The Q, K, V and N planes in FP32. The half modes have the attention output or V, then `sides`.
    qkv: CUdeviceptr,
    /// Two planes of the half modes. The first holds N, the other the branch of a spatial block.
    sides: [CUdeviceptr; 2],
}

impl Ctx {
    const fn plane(&self, index: u64) -> CUdeviceptr {
        self.qkv + index * self.plane_bytes
    }

    /// 8x8 windows per row of windows, and rows of them per batch item.
    const fn windows(&self) -> [u32; 2] {
        [cdiv(self.w as usize, 8), cdiv(self.h as usize, 8)]
    }
}

const fn cdiv(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// How the half modes split the FFN and the upsampler into strips of window rows, to save two planes.
#[derive(Clone, Copy)]
pub(super) struct Strips {
    /// Window rows of hidden channels alive at once, or 0 for all: a strip, and one row on each side.
    /// Half of the rows make both planes of hidden channels fit in one.
    pub ffn: u32,
    /// Window rows per strip of the upsampler, or 0 for all.
    upsample: u32,
}

impl Strips {
    /// Small launches leave the GPU idle: strips cost 8% at 256 windows and 1% at 1024.
    // shortcut: tuned on 16 SMs, larger GPUs may want more windows before they split.
    pub(super) fn new(shape: FdatShape) -> Self {
        let [columns, rows] = [shape.fw, shape.fh].map(|side| cdiv(side as usize, 8));
        if rows < 8 || shape.n as u32 * columns * rows < 1024 {
            return Self {
                ffn: 0,
                upsample: 0,
            };
        }
        Self {
            ffn: rows / 2,
            upsample: rows * 3 / 4 - 1,
        }
    }

    /// Rows alive in the output of the first upsampling, or 0 for all. It has two window rows for each
    /// of its input.
    pub(super) const fn upsample_ring(self) -> u32 {
        if self.upsample == 0 {
            0
        } else {
            8 * (2 * self.upsample + 2)
        }
    }
}

/// Splits `rows` window rows into strips, or not if `strip` is 0.
fn split(rows: u32, strip: u32) -> impl Iterator<Item = (u32, u32)> {
    let strip = if strip == 0 { rows } else { strip };
    (0..rows)
        .step_by(strip as usize)
        .map(move |start| (start, rows.min(start + strip)))
}

impl FdatSession {
    fn launch(
        &self,
        k: K,
        stream: CUstream,
        grid: (u32, u32, u32),
        threads: u32,
        mut args: Vec<Arg>,
    ) -> Result<()> {
        let mut params: Vec<*mut c_void> = args
            .iter_mut()
            .map(|arg| match arg {
                Ptr(v) => std::ptr::from_mut(v).cast(),
                I32(v) => std::ptr::from_mut(v).cast(),
            })
            .collect();
        let block = (threads, 1, 1);
        launch_kernel(self.kernel(k), stream, grid, block, 0, &mut params)?;
        #[cfg(test)]
        self.mark(stream, KERNEL_NAMES[k as usize].0.into())?;
        Ok(())
    }

    fn conv(
        &mut self,
        stream: CUstream,
        key: PlanShape,
        input: CUdeviceptr,
        output: CUdeviceptr,
        weight: CUdeviceptr,
    ) -> Result<()> {
        let scratch = self.scratch.as_ptr();
        let cudnn = self.cudnn_raw();
        let variant = match self.variants.entry([output, input, weight, 0]) {
            Entry::Occupied(slot) => slot.into_mut(),
            Entry::Vacant(slot) => {
                slot.insert(bind_conv_variant(input, weight, output, scratch, 0)?)
            }
        };
        cudnn_backend_execute(cudnn, &self.plans[&key].plan, variant)?;
        #[cfg(test)]
        self.mark(
            stream,
            format!("conv {}x{} {}->{}", key[1], key[2], key[3], key[4]),
        )?;
        #[cfg(not(test))]
        let _ = stream;
        Ok(())
    }

    /// FP32 `out = weight x input` over one plane, or `out +=` with `accumulate`.
    fn gemm(
        &self,
        c: Ctx,
        input: CUdeviceptr,
        weight: CUdeviceptr,
        out: CUdeviceptr,
        accumulate: bool,
    ) -> Result<()> {
        let slots = self.net.slots as i32;
        let key: PlanShape = [slots, slots, c.tokens as i32, 0, 0];
        let plan = self.gemms.get(&key).ok_or_else(|| {
            InferError::InvalidArgument("FDAT FP32 GEMM plan was not prepared".into())
        })?;
        let io = GemmIo {
            out,
            input,
            weight,
            bias: None,
            accumulate,
        };
        Ok(plan.execute(self.blas.raw(), io, self.scratch.as_ptr(), c.stream)?)
    }

    /// Bytes of one `[slots][slots]` matrix.
    const fn square_bytes(&self) -> u64 {
        (self.net.slots * self.net.slots * if self.fp32 { 4 } else { 2 }) as u64
    }

    /// A fused half-precision kernel on some rows of 8x8 windows, one block each. `ring` is the
    /// number of token rows in the ring buffer that it uses, or 0.
    fn window(&self, k: K, c: Ctx, mut args: Vec<Arg>, rows: Range<u32>, ring: u32) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let columns = c.windows()[0];
        let mut blocks = columns * rows.len() as u32;
        args.extend([c.n, c.h, c.w, (columns * rows.start) as i32, ring as i32].map(I32));
        if matches!(k, K::Fc2Gram) {
            let splits = gram_splits(c.n as usize, self.fp32);
            args.extend([I32(blocks as i32), I32(splits as i32)]);
            blocks = splits as u32;
        }
        let heads = if matches!(k, K::UpsampleRgb) {
            4
        } else {
            self.net.spec.heads
        };
        self.launch(k, c.stream, (blocks, c.n as u32, 1), 64 * heads, args)
    }

    fn depthwise(&self, k: K, c: Ctx, planes: usize, buffers: [CUdeviceptr; 4]) -> Result<()> {
        let rows = if self.fp32 { 8 } else { 16 };
        let grid = (
            (planes * self.net.slots / 64) as u32,
            cdiv(c.w as usize, 16),
            c.n as u32 * cdiv(c.h as usize, rows),
        );
        let mut args = buffers.map(Ptr).to_vec();
        args.extend([c.n, c.h, c.w].map(I32));
        self.launch(k, c.stream, grid, 256, args)
    }

    /// `out = a + b + bias` over one plane; `b` and `bias` may be 0.
    fn sum(&self, k: K, c: Ctx, buffers: [CUdeviceptr; 4]) -> Result<()> {
        let count = c.tokens * self.net.slots;
        let mut args = buffers.map(Ptr).to_vec();
        args.push(I32(count as i32));
        self.launch(k, c.stream, (cdiv(count, 256), 1, 1), 256, args)
    }

    /// The first steps of a group's first block, which is spatial: N = LN(x), then Q, K and V, where
    /// the half modes already run the attention into Q. `conv` is the previous group's convolution
    /// output, or 0; the kernels first add it to `x`.
    fn start_group(&self, c: Ctx, block: &Block, x: CUdeviceptr, conv: CUdeviceptr) -> Result<()> {
        if self.fp32 {
            return self.norm_qkv(c, block, x, conv);
        }
        let mut args = [c.qkv, c.sides[0], x, conv].map(Ptr).to_vec();
        let [gamma, beta] = block.norm1;
        args.extend([gamma, beta, block.qkv, block.table].map(|at| Ptr(self.weight(at))));
        self.window(K::LnAttn, c, args, 0..c.windows()[1], 0)
    }

    /// FP32 N, Q, K and V of a block from `x`.
    fn norm_qkv(&self, c: Ctx, block: &Block, x: CUdeviceptr, conv: CUdeviceptr) -> Result<()> {
        let mut args = [c.plane(3), x, conv].map(Ptr).to_vec();
        args.extend(block.norm1.map(|offset| Ptr(self.weight(offset))));
        args.push(I32(c.tokens as i32));
        self.launch(K::Norm, c.stream, (cdiv(c.tokens, 8), 1, 1), 256, args)?;
        for part in 0..3 {
            let weight = self.weight(block.qkv) + part * self.square_bytes();
            self.gemm(c, c.plane(3), weight, c.plane(part), false)?;
        }
        Ok(())
    }

    /// Attention into the Q plane and the depthwise branch into the K plane. The half modes fuse most
    /// of this into other kernels: here they only finish the attention matrices of channel blocks and
    /// pool the branch of spatial ones. Returns the gate of the interaction that follows.
    fn attention(&self, c: Ctx, block: &Block) -> Result<CUdeviceptr> {
        let heads = self.net.spec.heads;
        let n = c.n as u32;
        let [gate0, gate1] = block.gate.map(|offset| self.weight(offset));
        let table = self.weight(block.table);
        let branch = |sums| {
            let [out, norm] = if self.fp32 {
                [c.plane(1), c.plane(3)]
            } else {
                [c.sides[1], c.sides[0]]
            };
            let buffers = [out, norm, self.weight(block.branch), sums];
            self.depthwise(K::Branch, c, 1, buffers)
        };
        if !block.spatial {
            let gram = self.arena_ptr(self.buffers.gram);
            let attn = self.arena_ptr(self.buffers.attn);
            let size = [I32(c.n), I32(c.area as i32)];
            let splits = gram_splits(c.n as usize, self.fp32) as i32;
            if self.fp32 {
                let grid = (splits as u32, heads, n);
                let args = [&[Ptr(gram), Ptr(c.qkv)], &size[..], &[I32(splits)]].concat();
                self.launch(K::Gram, c.stream, grid, 256, args)?;
            }
            let mut args = [attn, gram, table].map(Ptr).to_vec();
            args.push(I32(splits));
            self.launch(K::ChannelSoftmax, c.stream, (30 * heads, n, 1), 32, args)?;
            if self.fp32 {
                let grid = (cdiv(c.area, 128), heads, n);
                let args = [&[Ptr(c.qkv), Ptr(attn)], &size[..]].concat();
                self.launch(K::ChannelApply, c.stream, grid, 256, args)?;
                branch(0)?;
            }
            return Ok(gate0);
        }
        if self.fp32 {
            let args = vec![Ptr(c.qkv), Ptr(table), I32(c.n), I32(c.h), I32(c.w)];
            let [columns, rows] = c.windows();
            self.launch(K::Spatial, c.stream, (columns * rows, heads, n), 64, args)?;
        }
        let sums = self.arena_ptr(self.buffers.sums);
        let cmap = self.arena_ptr(self.buffers.cmap);
        memset_d32_async(sums, 0, c.n as usize * self.net.slots, c.stream)?;
        branch(sums)?;
        let mut args = [cmap, sums, gate0, gate1].map(Ptr).to_vec();
        args.extend([I32(c.area as i32), I32(self.net.spec.aim_dim as i32)]);
        self.launch(K::ChannelMap, c.stream, (n, 1, 1), 256, args)?;
        Ok(cmap)
    }

    /// One block after `start_group`. `x_in` is its input: the group's for the first block, `c.x`
    /// later. `next` is the following block of the group, whose first steps are included. The last
    /// block leaves the group convolution's input in `c.x` (FP32) or `c.qkv`.
    /// Swaps `c.sides` when N moves.
    fn block(
        &self,
        c: &mut Ctx,
        block: &Block,
        next: Option<&Block>,
        x_in: CUdeviceptr,
    ) -> Result<()> {
        let gate = self.attention(*c, block)?;
        if self.fp32 {
            return self.finish_f32(*c, block, next, x_in, gate);
        }
        let weight = |offset| Ptr(self.weight(offset));
        let k = if block.spatial {
            K::ProjFc1Spatial
        } else {
            K::ProjFc1Channel
        };
        let strips = Strips::new(self.shape);
        let side = c.sides[usize::from(block.spatial)];
        // With strips, one plane holds the hidden channels. For a spatial block that is the one of N, which
        // is dead, and the next N replaces the branch, whose rows `fc1` is past. Otherwise they take two
        // planes, and may replace the branch.
        if block.spatial && strips.ffn != 0 {
            c.sides.swap(0, 1);
        }
        let [norm, hidden] = c.sides;
        let c = *c;
        let mut fc1 = [c.x, x_in, c.qkv, side, hidden, gate].map(Ptr).to_vec();
        fc1.extend([block.branch, block.proj_w, block.proj_b].map(weight));
        fc1.extend(block.norm2.map(weight));
        fc1.push(weight(block.fc1));
        if !block.spatial {
            fc1.push(Ptr(self.arena_ptr(self.buffers.attn)));
        }

        let mut fc2 = [c.x, c.qkv, norm, hidden].map(Ptr).to_vec();
        let mut then = K::Fc2;
        if next.is_some_and(|next| !next.spatial) {
            fc2.push(Ptr(self.arena_ptr(self.buffers.gram)));
            then = K::Fc2Gram;
        }
        fc2.extend([block.smix, block.fc2].map(weight));
        if let Some(next) = next {
            fc2.extend(next.norm1.map(weight));
            fc2.push(weight(next.qkv));
            if next.spatial {
                fc2.push(weight(next.table));
                then = K::Fc2Attn;
            }
        }

        // `fc2` needs the hidden channels one row past its strip, so `fc1` runs one window row ahead.
        let rows = c.windows()[1];
        let ring = if strips.ffn == 0 {
            c.h as u32
        } else {
            8 * strips.ffn
        };
        for (start, end) in split(rows, strips.ffn.saturating_sub(2)) {
            let ahead = |row| if row == 0 { 0 } else { rows.min(row + 1) };
            self.window(k, c, fc1.clone(), ahead(start)..ahead(end), ring)?;
            self.window(then, c, fc2.clone(), start..end, ring)?;
        }
        Ok(())
    }

    /// The FP32 block after its attention and depthwise branch.
    fn finish_f32(
        &self,
        c: Ctx,
        block: &Block,
        next: Option<&Block>,
        x_in: CUdeviceptr,
        gate: CUdeviceptr,
    ) -> Result<()> {
        let square = self.square_bytes();
        let k = if block.spatial {
            K::ResidualSpatial
        } else {
            K::ResidualChannel
        };
        let proj = c.plane(2);
        self.gemm(c, c.qkv, self.weight(block.proj_w), proj, false)?;
        let proj_b = self.weight(block.proj_b);
        let mut args = [c.x, x_in, proj, proj_b, c.plane(1), gate, c.plane(3)]
            .map(Ptr)
            .to_vec();
        args.extend(block.norm2.map(|offset| Ptr(self.weight(offset))));
        args.extend([c.tokens as i32, c.area as i32].map(I32));
        self.launch(k, c.stream, (cdiv(c.tokens, 8), 1, 1), 256, args)?;
        for part in 0..2 {
            let fc1 = self.weight(block.fc1) + part * square;
            self.gemm(c, c.plane(3), fc1, c.plane(part), false)?;
        }
        let buffers = [c.plane(2), c.qkv, self.weight(block.smix), 0];
        self.depthwise(K::Smix, c, 2, buffers)?;
        for part in 0..2 {
            let fc2 = self.weight(block.fc2) + part * square;
            self.gemm(c, c.plane(2 + part), fc2, c.x, true)?;
        }
        next.map_or(Ok(()), |next| self.norm_qkv(c, next, c.x, 0))
    }

    pub(super) fn forward(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        let shape = self.shape;
        let b = self.buffers;
        let slots = self.net.slots;
        let elem = if self.fp32 { 4 } else { 2 };
        let mut c = Ctx {
            stream,
            n: shape.n,
            h: shape.fh,
            w: shape.fw,
            area: shape.area(),
            tokens: shape.tokens(),
            plane_bytes: (shape.tokens() * slots * elem) as u64,
            x: self.arena_ptr(b.x),
            res: self.arena_ptr(b.res),
            qkv: self.arena_ptr(b.qkv),
            sides: b.sides.map(|offset| self.arena_ptr(offset)),
        };
        let in_packed = self.arena_ptr(b.in_packed);
        let (lanes, pad) = (self.net.in_lanes as i32, slots as i32);
        let first = [c.n, c.h, c.w, lanes, pad];
        let dense = [c.n, c.h, c.w, pad, pad];
        let first_w = self.weight(self.net.first_w);
        let first_b = self.weight(self.net.first_b);

        let mut args = vec![Ptr(in_packed), Ptr(input)];
        args.extend([c.n, shape.h, shape.w, c.h, c.w].map(I32));
        args.extend([I32(self.net.spec.unshuffle as i32), I32(lanes)]);
        let count = c.tokens * self.net.in_lanes;
        self.launch(K::Pack, stream, (cdiv(count, 256), 1, 1), 256, args)?;
        // `x` is free until the first block writes it.
        self.conv(stream, first, in_packed, c.x, first_w)?;
        self.sum(K::Init, c, [c.res, c.x, 0, first_b])?;

        let conv_in = if self.fp32 { c.x } else { c.qkv };
        let conv_out = if self.fp32 { c.plane(1) } else { c.sides[0] };
        for index in 0..self.net.groups.len() {
            let group = &self.net.groups[index];
            let previous = if index == 0 { 0 } else { conv_out };
            self.start_group(c, &group.blocks[0], c.res, previous)?;
            for (i, block) in group.blocks.iter().enumerate() {
                let x_in = if i == 0 { c.res } else { c.x };
                self.block(&mut c, block, group.blocks.get(i + 1), x_in)?;
            }
            let weight = self.weight(group.conv);
            self.conv(stream, dense, conv_in, conv_out, weight)?;
        }
        self.sum(K::TrunkSum, c, [c.qkv, conv_out, c.res, 0])?;
        let after_w = self.weight(self.net.after_w);
        self.conv(stream, dense, c.qkv, conv_out, after_w)?;
        // Recomputing the shallow features costs less than holding them through the trunk.
        self.conv(stream, first, in_packed, c.x, first_w)?;
        self.sum(K::BodySum, c, [c.x, conv_out, c.x, first_b])?;
        self.upsample(c, output)
    }

    /// `size` is batch, height, width, and the channels per phase before and after.
    fn shuffle(&self, k: K, c: Ctx, buffers: [CUdeviceptr; 3], size: [i32; 5]) -> Result<()> {
        let [n, h, w, _, lanes] = size.map(|v| v as usize);
        let mut args = buffers.map(Ptr).to_vec();
        args.extend(size.map(I32));
        let grid = (cdiv(4 * n * h * w * lanes, 256), 1, 1);
        self.launch(k, c.stream, grid, 256, args)
    }

    /// Both transposed convolutions, the last convolution and the output, from `c.x`.
    fn upsample(&mut self, c: Ctx, output: CUdeviceptr) -> Result<()> {
        let b = self.buffers;
        let net = &self.net;
        let scale = net.spec.scale as i32;
        let pad = net.slots as i32;
        let [up0_w, up0_b, up1_w, up1_b, last_w, last_b] = [
            net.up0_w, net.up0_b, net.up1_w, net.up1_b, net.last_w, net.last_b,
        ]
        .map(|offset| self.weight(offset));
        let [up0, up0_raw, up1_raw, up1, last] =
            [b.up0, b.up0_raw, b.up1_raw, b.up1, b.last].map(|offset| self.arena_ptr(offset));
        let (n, lanes, rgb) = (c.n, UP1_LANES as i32, RGB_LANES as i32);

        let (h, w) = (2 * c.h, 2 * c.w);
        if self.fp32 {
            self.conv(c.stream, [n, c.h, c.w, pad, 4 * pad], c.x, up0_raw, up0_w)?;
            let size = [n, c.h, c.w, pad, pad];
            self.shuffle(K::ShuffleGelu, c, [up0, up0_raw, up0_b], size)?;
            self.conv(c.stream, [n, h, w, pad, 4 * lanes], up0, up1_raw, up1_w)?;
            let size = [n, h, w, lanes, rgb];
            self.shuffle(K::Shuffle, c, [up1, up1_raw, up1_b], size)?;
        } else {
            let up0_args = [up0, c.x, up0_w, up0_b].map(Ptr).to_vec();
            let up1_args = [up1, up0, up1_w, up1_b].map(Ptr).to_vec();
            let wide = Ctx { h, w, ..c };
            let (rows, wide_rows) = (c.windows()[1], wide.windows()[1]);
            let strips = Strips::new(self.shape);
            let ring = match strips.upsample_ring() {
                0 => h as u32,
                ring => ring,
            };
            for (start, end) in split(rows, strips.upsample) {
                self.window(K::UpsampleGelu, c, up0_args.clone(), start..end, ring)?;
                // The second convolution reads one row past its windows, so it stays one behind.
                let first = (2 * start).saturating_sub(1);
                let last = if end == rows { wide_rows } else { 2 * end - 1 };
                self.window(K::UpsampleRgb, wide, up1_args.clone(), first..last, ring)?;
            }
        }

        self.conv(c.stream, [n, 2 * h, 2 * w, rgb, rgb], up1, last, last_w)?;
        let (oh, ow) = (self.shape.h * scale, self.shape.w * scale);
        let mut args = [output, last, last_b].map(Ptr).to_vec();
        args.extend([n, 2 * h, 2 * w, oh, ow].map(I32));
        let pixels = n as usize * oh as usize * ow as usize;
        self.launch(K::Unpack, c.stream, (cdiv(pixels, 256), 1, 1), 256, args)
    }
}
