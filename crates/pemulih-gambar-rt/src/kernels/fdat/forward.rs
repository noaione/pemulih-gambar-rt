//! FDAT forward pass. The half modes fuse each linear layer with the LayerNorm, residual and
//! activation around it, FP32 runs cuBLASLt; dense convolutions are cuDNN NHWC plans.

use std::collections::hash_map::Entry;
use std::ffi::c_void;

use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::{
    GemmIo, PlanShape, bind_conv_variant, cudnn_backend_execute, launch_kernel, memset_d32_async,
};

use super::layout::Block;
use super::{FdatSession, GRAM_SPLITS, RGB_LANES, UP1_LANES};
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
    /// Bytes per plane; `kernels.cu` lists what the four planes hold.
    plane_bytes: u64,
    x: CUdeviceptr,
    res: CUdeviceptr,
    qkv: CUdeviceptr,
}

impl Ctx {
    const fn plane(&self, index: u64) -> CUdeviceptr {
        self.qkv + index * self.plane_bytes
    }

    /// 8x8 windows per batch item.
    const fn windows(&self) -> u32 {
        cdiv(self.h as usize, 8) * cdiv(self.w as usize, 8)
    }
}

const fn cdiv(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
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

    /// A fused half-precision kernel, which runs one block per 8x8 window.
    fn window(&self, k: K, c: Ctx, mut args: Vec<Arg>) -> Result<()> {
        args.extend([c.n, c.h, c.w].map(I32));
        let threads = 64 * self.net.spec.heads;
        self.launch(k, c.stream, (c.windows(), c.n as u32, 1), threads, args)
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
        let mut args = [c.qkv, x, conv].map(Ptr).to_vec();
        let [gamma, beta] = block.norm1;
        args.extend([gamma, beta, block.qkv, block.table].map(|at| Ptr(self.weight(at))));
        self.window(K::LnAttn, c, args)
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

    /// Attention into the Q plane and the depthwise branch into the K plane, except for what the half
    /// modes fuse: the attention of spatial blocks, and the branch and the product with V of channel
    /// blocks. Returns the
    /// gate of the interaction that follows.
    fn attention(&self, c: Ctx, block: &Block) -> Result<CUdeviceptr> {
        let heads = self.net.spec.heads;
        let n = c.n as u32;
        let [gate0, gate1] = block.gate.map(|offset| self.weight(offset));
        let table = self.weight(block.table);
        let branch = |sums| {
            let buffers = [c.plane(1), c.plane(3), self.weight(block.branch), sums];
            self.depthwise(K::Branch, c, 1, buffers)
        };
        if !block.spatial {
            let gram = self.arena_ptr(self.buffers.gram);
            let attn = self.arena_ptr(self.buffers.attn);
            let size = [I32(c.n), I32(c.area as i32)];
            if self.fp32 {
                let grid = (GRAM_SPLITS as u32, heads, n);
                let args = [&[Ptr(gram), Ptr(c.qkv)], &size[..]].concat();
                self.launch(K::Gram, c.stream, grid, 256, args)?;
            }
            let args = [attn, gram, table].map(Ptr).to_vec();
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
            self.launch(K::Spatial, c.stream, (c.windows(), heads, n), 64, args)?;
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
    /// block leaves the group convolution's input in `c.x` (FP32) or plane 2.
    fn block(&self, c: Ctx, block: &Block, next: Option<&Block>, x_in: CUdeviceptr) -> Result<()> {
        let gate = self.attention(c, block)?;
        if self.fp32 {
            return self.finish_f32(c, block, next, x_in, gate);
        }
        let weight = |offset| Ptr(self.weight(offset));
        let k = if block.spatial {
            K::ProjFc1Spatial
        } else {
            K::ProjFc1Channel
        };
        let mut args = [c.x, x_in, c.qkv, gate].map(Ptr).to_vec();
        args.extend([block.branch, block.proj_w, block.proj_b].map(weight));
        args.extend(block.norm2.map(weight));
        args.push(weight(block.fc1));
        if !block.spatial {
            args.push(Ptr(self.arena_ptr(self.buffers.attn)));
        }
        self.window(k, c, args)?;

        let mut args = [c.x, c.qkv].map(Ptr).to_vec();
        let ffn = [block.smix, block.fc2].map(weight);
        let Some(next) = next else {
            args.extend(ffn);
            return self.window(K::Fc2, c, args);
        };
        if !next.spatial {
            args.push(Ptr(self.arena_ptr(self.buffers.gram)));
        }
        args.extend(ffn);
        args.extend(next.norm1.map(weight));
        args.push(weight(next.qkv));
        if next.spatial {
            args.push(weight(next.table));
            return self.window(K::Fc2Attn, c, args);
        }
        args.extend([c.n, c.h, c.w].map(I32));
        let grid = (GRAM_SPLITS as u32, c.n as u32, 1);
        self.launch(K::Fc2Gram, c.stream, grid, 64 * self.net.spec.heads, args)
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
        let c = Ctx {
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

        let conv_in = if self.fp32 { c.x } else { c.plane(2) };
        let conv_out = c.plane(1);
        for index in 0..self.net.groups.len() {
            let group = &self.net.groups[index];
            let previous = if index == 0 { 0 } else { conv_out };
            self.start_group(c, &group.blocks[0], c.res, previous)?;
            for (i, block) in group.blocks.iter().enumerate() {
                let x_in = if i == 0 { c.res } else { c.x };
                self.block(c, block, group.blocks.get(i + 1), x_in)?;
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
            let args = [up0, c.x, up0_w, up0_b].map(Ptr).to_vec();
            self.window(K::UpsampleGelu, c, args)?;
            let args = [up1, up0, up1_w, up1_b].map(Ptr).to_vec();
            self.window(K::UpsampleRgb, Ctx { h, w, ..c }, args)?;
        }

        self.conv(c.stream, [n, 2 * h, 2 * w, rgb, rgb], up1, last, last_w)?;
        let (oh, ow) = (self.shape.h * scale, self.shape.w * scale);
        let mut args = [output, last, last_b].map(Ptr).to_vec();
        args.extend([n, 2 * h, 2 * w, oh, ow].map(I32));
        let pixels = n as usize * oh as usize * ow as usize;
        self.launch(K::Unpack, c.stream, (cdiv(pixels, 256), 1, 1), 256, args)
    }
}
