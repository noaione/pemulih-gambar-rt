//! DAT2 forward pass: mixed/FP16 use fused tensor-core linears while FP32
//! uses cuBLASLt; dense convolutions always run through cuDNN NHWC plans.

use std::collections::hash_map::Entry;
use std::ffi::c_void;

use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::{
    GemmIo, PlanShape, bind_conv_variant, cudnn_backend_execute, launch_kernel,
    memcpy_d_to_d_async, memset_d32_async,
};

use super::layout::{BlockLayout, PAD};
use super::{
    Dat2Session, GATE_FLOAT_SMEM, GRAM_SPLITS, K, SPATIAL_F32_SMEM, SPATIAL_HALF_SMEM, STRIP_HALO,
};
use crate::error::{InferError, Result};

/// Tokens and threads per block of the fused linears, as in `kernels.cu`.
const LIN_M: usize = 64;
const LIN_THREADS: u32 = 384;

enum Arg {
    Ptr(CUdeviceptr),
    I32(i32),
}

impl Arg {
    fn as_mut_ptr(&mut self) -> *mut c_void {
        match self {
            Arg::Ptr(v) => (v as *mut CUdeviceptr).cast(),
            Arg::I32(v) => (v as *mut i32).cast(),
        }
    }
}

#[derive(Clone, Copy)]
struct Ctx {
    n: i32,
    h: i32,
    w: i32,
    area: usize,
    tokens: usize,
    in_packed: CUdeviceptr,
    fea: CUdeviceptr,
    x: CUdeviceptr,
    res: CUdeviceptr,
    qkv: CUdeviceptr,
    att: CUdeviceptr,
    cv: CUdeviceptr,
    hidden: CUdeviceptr,
    gated: CUdeviceptr,
    conv_in: CUdeviceptr,
    conv_out: CUdeviceptr,
    sums: CUdeviceptr,
    cmap: CUdeviceptr,
    gram: CUdeviceptr,
    attn_mat: CUdeviceptr,
}

const fn cdiv(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

impl Dat2Session {
    fn launch(
        &self,
        k: K,
        stream: CUstream,
        grid: (u32, u32, u32),
        block: u32,
        shared: u32,
        mut args: Vec<Arg>,
    ) -> Result<()> {
        let mut params: Vec<*mut c_void> = args.iter_mut().map(Arg::as_mut_ptr).collect();
        launch_kernel(
            self.kernel(k),
            stream,
            grid,
            (block, 1, 1),
            shared,
            &mut params,
        )?;
        #[cfg(test)]
        self.mark(stream, super::KERNEL_NAMES[k as usize].into())?;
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
        let scratch_ptr = self.scratch.as_ptr();
        let binding = [output, input, weight, 0];
        let cudnn = self.cudnn_raw();
        let variant = match self.variants.entry(binding) {
            Entry::Occupied(slot) => slot.into_mut(),
            Entry::Vacant(slot) => {
                slot.insert(bind_conv_variant(input, weight, output, scratch_ptr, 0)?)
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

    #[allow(clippy::too_many_arguments)]
    fn gemm_f32(
        &self,
        stream: CUstream,
        n_out: i32,
        count: i32,
        input: CUdeviceptr,
        weight: CUdeviceptr,
        bias: CUdeviceptr,
        out: CUdeviceptr,
        accumulate: bool,
    ) -> Result<()> {
        let key: PlanShape = [192, n_out, count, 0, 0];
        let plan = self.gemms.get(&key).ok_or_else(|| {
            InferError::InvalidArgument("DAT2 FP32 GEMM plan was not prepared".into())
        })?;
        Ok(plan.execute(
            self.blas.raw(),
            GemmIo {
                out,
                input,
                weight,
                bias: Some(bias),
                accumulate,
            },
            self.scratch.as_ptr(),
            stream,
        )?)
    }

    fn forward_attention(&mut self, c: Ctx, block: BlockLayout, stream: CUstream) -> Result<()> {
        let count = i32::try_from(c.tokens)
            .map_err(|_| InferError::InvalidArgument("DAT2 token count is too large".into()))?;
        if self.fp32 {
            self.launch(
                K::LnBareF32,
                stream,
                (cdiv(c.tokens, 8), 1, 1),
                256,
                0,
                vec![Arg::Ptr(c.att), Arg::Ptr(c.x), Arg::I32(count)],
            )?;
            self.gemm_f32(
                stream,
                576,
                count,
                c.att,
                self.weight(block.qkv_w),
                self.weight(block.qkv_b),
                c.qkv,
                false,
            )?;
        }

        if block.spatial {
            let padded_h = (c.h + 31) / 32 * 32;
            let padded_w = (c.w + 31) / 32 * 32;
            let table0 = self.weight(block.pos0);
            let table1 = self.weight(block.pos1);
            let shifted = block.shifted;
            let k = match (self.fp32, self.fp16, shifted) {
                (true, _, false) => K::SpatialF32,
                (true, _, true) => K::SpatialF32Shifted,
                (_, true, false) => K::SpatialFp16,
                (_, true, true) => K::SpatialFp16Shifted,
                (_, _, false) => K::SpatialHalf,
                (_, _, true) => K::SpatialHalfShifted,
            };
            let shared = if self.fp32 {
                SPATIAL_F32_SMEM as u32
            } else {
                SPATIAL_HALF_SMEM as u32
            };
            let n = c.n;
            let (sy0, sx0, sy1, sx1) = if shifted {
                (4, 16, 16, 4)
            } else {
                (0, 0, 0, 0)
            };
            let windows0 = (padded_h / 8) as u32 * (padded_w / 32) as u32;
            let windows1 = (padded_h / 32) as u32 * (padded_w / 8) as u32;
            self.launch(
                k,
                stream,
                (windows0, 3, n as u32),
                256,
                shared,
                vec![
                    Arg::Ptr(c.att),
                    Arg::Ptr(c.qkv),
                    Arg::Ptr(table0),
                    Arg::I32(n),
                    Arg::I32(c.h),
                    Arg::I32(c.w),
                    Arg::I32(8),
                    Arg::I32(32),
                    Arg::I32(sy0),
                    Arg::I32(sx0),
                    Arg::I32(padded_h),
                    Arg::I32(padded_w),
                    Arg::I32(0),
                ],
            )?;
            self.launch(
                k,
                stream,
                (windows1, 3, n as u32),
                256,
                shared,
                vec![
                    Arg::Ptr(c.att),
                    Arg::Ptr(c.qkv),
                    Arg::Ptr(table1),
                    Arg::I32(n),
                    Arg::I32(c.h),
                    Arg::I32(c.w),
                    Arg::I32(32),
                    Arg::I32(8),
                    Arg::I32(sy1),
                    Arg::I32(sx1),
                    Arg::I32(padded_h),
                    Arg::I32(padded_w),
                    Arg::I32(3),
                ],
            )?;
            memset_d32_async(c.sums, 0, (c.n as usize) * 192, stream)?;
            let tiles_h = if self.fp32 { 8 } else { 16 };
            let dw = if self.fp32 {
                K::DepthwiseFloatSums
            } else {
                K::DepthwiseHalfSums
            };
            self.launch(
                dw,
                stream,
                (
                    3,
                    cdiv(c.w as usize, 16),
                    ((c.n as usize) * cdiv(c.h as usize, tiles_h) as usize) as u32,
                ),
                256,
                0,
                vec![
                    Arg::Ptr(c.cv),
                    Arg::Ptr(c.qkv),
                    Arg::Ptr(self.weight(block.dw_w)),
                    Arg::Ptr(self.weight(block.dw_b)),
                    Arg::Ptr(c.sums),
                    Arg::I32(c.n),
                    Arg::I32(c.h),
                    Arg::I32(c.w),
                ],
            )?;
            self.forward_channel_map(c, block, stream)?;
            if self.fp32 {
                self.launch(
                    K::InteractionFloatSpatial,
                    stream,
                    (cdiv(c.tokens, 8), 1, 1),
                    256,
                    0,
                    vec![
                        Arg::Ptr(c.qkv),
                        Arg::Ptr(c.att),
                        Arg::Ptr(c.cv),
                        Arg::Ptr(c.cmap),
                        Arg::Ptr(self.weight(block.si_w1)),
                        Arg::Ptr(self.weight(block.si_b1)),
                        Arg::Ptr(self.weight(block.si_w2)),
                        Arg::Ptr(self.weight(block.si_b2)),
                        Arg::I32(count),
                        Arg::I32(c.area as i32),
                    ],
                )?;
            }
        } else {
            memset_d32_async(c.sums, 0, (c.n as usize) * 192, stream)?;
            let k_gram = if self.fp32 {
                K::ChannelGramFloat
            } else {
                K::ChannelGramHalf
            };
            self.launch(
                k_gram,
                stream,
                (GRAM_SPLITS, 6, c.n as u32),
                if self.fp32 { 256 } else { 128 },
                0,
                vec![
                    Arg::Ptr(c.gram),
                    Arg::Ptr(c.qkv),
                    Arg::I32(c.n),
                    Arg::I32(c.area as i32),
                ],
            )?;
            self.launch(
                K::ChannelSoftmax,
                stream,
                (180, c.n as u32, 1),
                32,
                0,
                vec![
                    Arg::Ptr(c.attn_mat),
                    Arg::Ptr(c.gram),
                    Arg::Ptr(self.weight(block.temp)),
                    Arg::I32(c.n),
                ],
            )?;
            let k_apply = if self.fp32 {
                K::ChannelApplyFloat
            } else {
                K::ChannelApplyHalf
            };
            self.launch(
                k_apply,
                stream,
                (cdiv(c.area, 128), 6, c.n as u32),
                if self.fp32 { 256 } else { 128 },
                0,
                vec![
                    Arg::Ptr(c.att),
                    Arg::Ptr(c.qkv),
                    Arg::Ptr(c.attn_mat),
                    Arg::Ptr(c.sums),
                    Arg::I32(c.n),
                    Arg::I32(c.area as i32),
                ],
            )?;
            let tiles_h = if self.fp32 { 8 } else { 16 };
            let dw = if self.fp32 {
                K::DepthwiseFloatNoSums
            } else {
                K::DepthwiseHalfNoSums
            };
            self.launch(
                dw,
                stream,
                (
                    3,
                    cdiv(c.w as usize, 16),
                    ((c.n as usize) * cdiv(c.h as usize, tiles_h) as usize) as u32,
                ),
                256,
                0,
                vec![
                    Arg::Ptr(c.cv),
                    Arg::Ptr(c.qkv),
                    Arg::Ptr(self.weight(block.dw_w)),
                    Arg::Ptr(self.weight(block.dw_b)),
                    Arg::Ptr(c.sums),
                    Arg::I32(c.n),
                    Arg::I32(c.h),
                    Arg::I32(c.w),
                ],
            )?;
            self.forward_channel_map(c, block, stream)?;
            if self.fp32 {
                self.launch(
                    K::InteractionFloatChannel,
                    stream,
                    (cdiv(c.tokens, 8), 1, 1),
                    256,
                    0,
                    vec![
                        Arg::Ptr(c.qkv),
                        Arg::Ptr(c.att),
                        Arg::Ptr(c.cv),
                        Arg::Ptr(c.cmap),
                        Arg::Ptr(self.weight(block.si_w1)),
                        Arg::Ptr(self.weight(block.si_b1)),
                        Arg::Ptr(self.weight(block.si_w2)),
                        Arg::Ptr(self.weight(block.si_b2)),
                        Arg::I32(count),
                        Arg::I32(c.area as i32),
                    ],
                )?;
            }
        }

        if self.fp32 {
            self.gemm_f32(
                stream,
                192,
                count,
                c.qkv,
                self.weight(block.proj_w),
                self.weight(block.proj_b),
                c.x,
                true,
            )?;
        }
        Ok(())
    }

    /// Half modes: QKV of a group's first block from `c.res`, after adding the
    /// previous group's convolution output in `c.conv_out` and its bias.
    fn group_qkv(
        &self,
        c: Ctx,
        block: BlockLayout,
        conv_bias: Option<usize>,
        stream: CUstream,
    ) -> Result<()> {
        let count = i32::try_from(c.tokens)
            .map_err(|_| InferError::InvalidArgument("DAT2 token count is too large".into()))?;
        self.launch(
            if self.fp16 {
                K::LnQkvFp16
            } else {
                K::LnQkvMixed
            },
            stream,
            (cdiv(c.tokens, LIN_M), 1, 1),
            LIN_THREADS,
            0,
            vec![
                Arg::Ptr(c.qkv),
                Arg::Ptr(c.res),
                Arg::Ptr(self.weight(block.qkv_w)),
                Arg::Ptr(self.weight(block.qkv_b)),
                Arg::Ptr(conv_bias.map_or(0, |_| c.conv_out)),
                Arg::Ptr(conv_bias.map_or(0, |offset| self.weight(offset))),
                Arg::I32(count),
            ],
        )
    }

    fn forward_channel_map(&mut self, c: Ctx, block: BlockLayout, stream: CUstream) -> Result<()> {
        self.launch(
            K::ChannelMap,
            stream,
            (c.n as u32, 1, 1),
            256,
            0,
            vec![
                Arg::Ptr(c.cmap),
                Arg::Ptr(c.sums),
                Arg::Ptr(self.weight(block.ci_w1)),
                Arg::Ptr(self.weight(block.ci_b1)),
                Arg::Ptr(self.weight(block.ci_w2)),
                Arg::Ptr(self.weight(block.ci_b2)),
                Arg::I32(c.n),
                Arg::I32(c.area as i32),
            ],
        )
    }

    /// The half modes keep the group residual in `c.res`: the first block reads it,
    /// every later block reads `c.x`, and the last one emits the group convolution
    /// input in `c.conv_in`. `next` is the following block of the same group, whose QKV
    /// projection they fuse into this block's fc2.
    fn forward_block(
        &mut self,
        c: Ctx,
        block: BlockLayout,
        next: Option<BlockLayout>,
        first: bool,
        stream: CUstream,
    ) -> Result<()> {
        self.forward_attention(c, block, stream)?;
        let count = i32::try_from(c.tokens)
            .map_err(|_| InferError::InvalidArgument("DAT2 token count is too large".into()))?;
        if self.fp32 {
            self.launch(
                K::LnBareF32,
                stream,
                (cdiv(c.tokens, 8), 1, 1),
                256,
                0,
                vec![Arg::Ptr(c.att), Arg::Ptr(c.x), Arg::I32(count)],
            )?;
            self.gemm_f32(
                stream,
                384,
                count,
                c.att,
                self.weight(block.fc1_w),
                self.weight(block.fc1_b),
                c.hidden,
                false,
            )?;
        } else {
            let k = match (self.fp16, block.spatial) {
                (false, true) => K::ProjFc1MixedSpatial,
                (false, false) => K::ProjFc1MixedChannel,
                (true, true) => K::ProjFc1Fp16Spatial,
                (true, false) => K::ProjFc1Fp16Channel,
            };
            self.launch(
                k,
                stream,
                (cdiv(c.tokens, LIN_M), 1, 1),
                LIN_THREADS,
                0,
                vec![
                    Arg::Ptr(c.x),
                    Arg::Ptr(if first { c.res } else { c.x }),
                    Arg::Ptr(c.att),
                    Arg::Ptr(c.cv),
                    Arg::Ptr(c.cmap),
                    Arg::Ptr(self.weight(block.si_w1)),
                    Arg::Ptr(self.weight(block.si_b1)),
                    Arg::Ptr(self.weight(block.si_w2)),
                    Arg::Ptr(self.weight(block.si_b2)),
                    Arg::Ptr(self.weight(block.proj_w)),
                    Arg::Ptr(self.weight(block.proj_b)),
                    Arg::Ptr(c.hidden),
                    Arg::Ptr(self.weight(block.fc1_w)),
                    Arg::Ptr(self.weight(block.fc1_b)),
                    Arg::Ptr(self.weight(block.sg_norm_g)),
                    Arg::Ptr(self.weight(block.sg_norm_b)),
                    Arg::I32(count),
                    Arg::I32(c.area as i32),
                ],
            )?;
        }
        if self.fp32 {
            let tiles_h = cdiv(c.h as usize, 8) as usize;
            self.launch(
                K::GateFloat,
                stream,
                (1, cdiv(c.w as usize, 8), (c.n as usize * tiles_h) as u32),
                256,
                GATE_FLOAT_SMEM as u32,
                vec![
                    Arg::Ptr(c.gated),
                    Arg::Ptr(c.hidden),
                    Arg::Ptr(self.weight(block.sg_norm_g)),
                    Arg::Ptr(self.weight(block.sg_norm_b)),
                    Arg::Ptr(self.weight(block.sg_conv_w)),
                    Arg::Ptr(self.weight(block.sg_conv_b)),
                    Arg::I32(c.n),
                    Arg::I32(c.h),
                    Arg::I32(c.w),
                ],
            )?;
        } else {
            let tiles_h = cdiv(c.h as usize, 16) as usize;
            self.launch(
                K::GateHalf,
                stream,
                (3, cdiv(c.w as usize, 16), (c.n as usize * tiles_h) as u32),
                256,
                0,
                vec![
                    Arg::Ptr(c.gated),
                    Arg::Ptr(c.hidden),
                    Arg::Ptr(self.weight(block.sg_conv_w)),
                    Arg::Ptr(self.weight(block.sg_conv_b)),
                    Arg::I32(c.n),
                    Arg::I32(c.h),
                    Arg::I32(c.w),
                ],
            )?;
        }
        if self.fp32 {
            self.gemm_f32(
                stream,
                192,
                count,
                c.gated,
                self.weight(block.fc2_w),
                self.weight(block.fc2_b),
                c.x,
                true,
            )?;
        } else {
            let mut args = vec![Arg::Ptr(c.x)];
            if next.is_none() {
                args.insert(0, Arg::Ptr(c.conv_in));
            }
            args.extend([
                Arg::Ptr(c.gated),
                Arg::Ptr(self.weight(block.fc2_w)),
                Arg::Ptr(self.weight(block.fc2_b)),
            ]);
            let k = if let Some(next) = next {
                args.extend([
                    Arg::Ptr(c.qkv),
                    Arg::Ptr(self.weight(next.qkv_w)),
                    Arg::Ptr(self.weight(next.qkv_b)),
                ]);
                if self.fp16 {
                    K::Fc2LnQkvFp16
                } else {
                    K::Fc2LnQkvMixed
                }
            } else if self.fp16 {
                K::Fc2Fp16
            } else {
                K::Fc2Mixed
            };
            args.push(Arg::I32(count));
            self.launch(
                k,
                stream,
                (cdiv(c.tokens, LIN_M), 1, 1),
                LIN_THREADS,
                0,
                args,
            )?;
        }
        Ok(())
    }

    pub(super) fn forward(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        let shape = self.shape;
        let n = shape.n;
        let h = shape.h;
        let w = shape.w;
        let area = shape.area();
        let tokens = shape.tokens();
        let arena = self.arena.as_ptr();
        let b = self.buffers;
        let c = Ctx {
            n,
            h,
            w,
            area,
            tokens,
            in_packed: arena + b.in_packed as u64,
            fea: arena + b.fea as u64,
            x: arena + b.x as u64,
            res: arena + b.res as u64,
            qkv: arena + b.qkv as u64,
            att: arena + b.att as u64,
            cv: arena + b.cv as u64,
            hidden: arena + b.hidden as u64,
            gated: arena + b.gated as u64,
            conv_in: arena + b.conv_in as u64,
            conv_out: arena + b.conv_out as u64,
            sums: arena + b.sums as u64,
            cmap: arena + b.cmap as u64,
            gram: arena + b.gram as u64,
            attn_mat: arena + b.attn_mat as u64,
        };

        let total_pixels = area * n as usize;
        if self.fp32 {
            self.launch(
                K::PackInputFp32,
                stream,
                (cdiv(total_pixels * 8, 256), 1, 1),
                256,
                0,
                vec![
                    Arg::Ptr(input),
                    Arg::Ptr(c.in_packed),
                    Arg::I32(n),
                    Arg::I32(h),
                    Arg::I32(w),
                ],
            )?;
        } else if self.fp16 {
            self.launch(
                K::PackInputF16,
                stream,
                (cdiv(total_pixels * 8, 256), 1, 1),
                256,
                0,
                vec![
                    Arg::Ptr(input),
                    Arg::Ptr(c.in_packed),
                    Arg::I32(n),
                    Arg::I32(h),
                    Arg::I32(w),
                ],
            )?;
        } else {
            self.launch(
                K::PackInputF32,
                stream,
                (cdiv(total_pixels * 8, 256), 1, 1),
                256,
                0,
                vec![
                    Arg::Ptr(input),
                    Arg::Ptr(c.in_packed),
                    Arg::I32(n),
                    Arg::I32(h),
                    Arg::I32(w),
                ],
            )?;
        }
        self.conv(
            stream,
            [n, h, w, 8, PAD as i32],
            c.in_packed,
            c.fea,
            self.weight(self.layout.conv_first_w),
        )?;
        let tk = i32::try_from(tokens)
            .map_err(|_| InferError::InvalidArgument("DAT2 token count is too large".into()))?;
        let ln_init = if self.fp32 {
            K::LnInitFloat
        } else if self.fp16 {
            K::LnInitFp16
        } else {
            K::LnInitHalf
        };
        self.launch(
            ln_init,
            stream,
            (cdiv(tokens, 8), 1, 1),
            256,
            0,
            vec![
                Arg::Ptr(if self.fp32 { c.x } else { c.res }),
                Arg::Ptr(c.fea),
                Arg::Ptr(self.weight(self.layout.conv_first_b)),
                Arg::Ptr(self.weight(self.layout.before_rg_g)),
                Arg::Ptr(self.weight(self.layout.before_rg_b)),
                Arg::I32(tk),
            ],
        )?;

        for group_idx in 0..self.layout.groups.len() {
            let blocks = self.layout.groups[group_idx].blocks;
            let group_w = self.layout.groups[group_idx].conv_w;
            let group_b = self.layout.groups[group_idx].conv_b;
            if self.fp32 {
                memcpy_d_to_d_async(c.res, c.x, tokens * 192 * 4, stream)?;
            } else {
                let conv_bias = group_idx
                    .checked_sub(1)
                    .map(|previous| self.layout.groups[previous].conv_b);
                self.group_qkv(c, blocks[0], conv_bias, stream)?;
            }
            for (i, block) in blocks.iter().enumerate() {
                self.forward_block(c, *block, blocks.get(i + 1).copied(), i == 0, stream)?;
            }
            if self.fp32 {
                self.launch(
                    K::ConvertXFloat,
                    stream,
                    (cdiv(tokens * 192, 256), 1, 1),
                    256,
                    0,
                    vec![
                        Arg::Ptr(c.conv_in),
                        Arg::Ptr(c.x),
                        Arg::I32(i32::try_from(tokens * 192).unwrap_or(i32::MAX)),
                    ],
                )?;
            }
            self.conv(
                stream,
                [n, h, w, PAD as i32, PAD as i32],
                c.conv_in,
                c.conv_out,
                self.weight(group_w),
            )?;
            if !self.fp32 && group_idx + 1 < self.layout.groups.len() {
                continue; // The next group's QKV kernel adds this residual.
            }
            let grad = if self.fp32 {
                K::GroupResidualFloat
            } else if self.fp16 {
                K::GroupResidualFp16
            } else {
                K::GroupResidualHalf
            };
            self.launch(
                grad,
                stream,
                (cdiv(tokens * 192, 256), 1, 1),
                256,
                0,
                vec![
                    Arg::Ptr(c.x),
                    Arg::Ptr(c.res),
                    Arg::Ptr(c.conv_out),
                    Arg::Ptr(self.weight(group_b)),
                    Arg::I32(i32::try_from(tokens * 192).unwrap_or(i32::MAX)),
                ],
            )?;
        }

        let up0_out = arena + b.up0_out as u64;
        let up_in = arena + b.up_in as u64;
        let ln_final = if self.fp32 {
            K::LnAffineF32
        } else if self.fp16 {
            K::LnAffineFp16
        } else {
            K::LnAffineToHalf
        };
        self.launch(
            ln_final,
            stream,
            (cdiv(tokens, 8), 1, 1),
            256,
            0,
            vec![
                Arg::Ptr(c.conv_in),
                Arg::Ptr(c.x),
                Arg::Ptr(self.weight(self.layout.final_norm_g)),
                Arg::Ptr(self.weight(self.layout.final_norm_b)),
                Arg::I32(tk),
            ],
        )?;
        self.conv(
            stream,
            [n, h, w, PAD as i32, PAD as i32],
            c.conv_in,
            c.conv_out,
            self.weight(self.layout.conv_after_w),
        )?;
        // Recomputing the shallow features costs less than holding them through the trunk.
        self.conv(
            stream,
            [n, h, w, 8, PAD as i32],
            c.in_packed,
            c.fea,
            self.weight(self.layout.conv_first_w),
        )?;
        let body = if self.fp32 {
            K::BodyOutputFloat
        } else {
            K::BodyOutputHalf
        };
        self.launch(
            body,
            stream,
            (cdiv(tokens * 192, 256), 1, 1),
            256,
            0,
            vec![
                Arg::Ptr(c.conv_in),
                Arg::Ptr(c.conv_out),
                Arg::Ptr(self.weight(self.layout.conv_after_b)),
                Arg::Ptr(c.fea),
                Arg::Ptr(self.weight(self.layout.conv_first_b)),
                Arg::I32(i32::try_from(tokens * 192).unwrap_or(i32::MAX)),
            ],
        )?;
        self.conv(
            stream,
            [n, h, w, PAD as i32, 64],
            c.conv_in,
            c.conv_out,
            self.weight(self.layout.before_up_w),
        )?;
        let leaky = if self.fp32 {
            K::BiasLeakyFloat
        } else {
            K::BiasLeakyHalf
        };
        self.launch(
            leaky,
            stream,
            (cdiv(tokens * 64, 256), 1, 1),
            256,
            0,
            vec![
                Arg::Ptr(c.conv_out),
                Arg::Ptr(self.weight(self.layout.before_up_b)),
                Arg::I32(i32::try_from(tokens * 64).unwrap_or(i32::MAX)),
            ],
        )?;
        self.conv(
            stream,
            [n, h, w, 64, 256],
            c.conv_out,
            up0_out,
            self.weight(self.layout.up0_w),
        )?;
        let shuffle = if self.fp32 {
            K::ShuffleFloat
        } else {
            K::ShuffleHalf
        };
        self.launch(
            shuffle,
            stream,
            (cdiv(total_pixels * 64, 256), 1, 1),
            256,
            0,
            vec![
                Arg::Ptr(up_in),
                Arg::Ptr(up0_out),
                Arg::Ptr(self.weight(self.layout.up0_b)),
                Arg::I32(n),
                Arg::I32(h),
                Arg::I32(w),
            ],
        )?;
        self.forward_strips(up_in, output, stream)
    }

    /// Last two upsampler stages and the output, one batch item and strip at a time.
    fn forward_strips(
        &mut self,
        up_in: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        let shape = self.shape;
        let (shuffle, unpack) = if self.fp32 {
            (K::ShuffleFloat, K::UnpackFloatToFloat)
        } else if self.fp16 {
            (K::ShuffleHalf, K::UnpackHalfToHalf)
        } else {
            (K::ShuffleHalf, K::UnpackHalfToFloat)
        };
        let elem = if self.fp32 { 4 } else { 2 };
        let up_big = self.arena_ptr(self.buffers.up_big);
        let up_out = self.arena_ptr(self.buffers.up_out);
        let up_last = self.arena_ptr(self.buffers.up_last);
        // Strip coordinates are rows and columns at twice the input size.
        let (rows, cols) = (2 * shape.h as usize, 2 * shape.w as usize);
        let (core, height) = shape.strip_rows();
        let pixels = height * cols;
        let plane = 4 * rows * cols;
        for item in 0..shape.n as usize {
            for first in (0..rows).step_by(core) {
                let last = (first + core).min(rows);
                let top = first.saturating_sub(STRIP_HALO).min(rows - height);
                let input = up_in + ((item * rows + top) * cols * 64 * elem) as u64;
                self.conv(
                    stream,
                    [1, height as i32, cols as i32, 64, 256],
                    input,
                    up_big,
                    self.weight(self.layout.up1_w),
                )?;
                self.launch(
                    shuffle,
                    stream,
                    (cdiv(pixels * 64, 256), 1, 1),
                    256,
                    0,
                    vec![
                        Arg::Ptr(up_out),
                        Arg::Ptr(up_big),
                        Arg::Ptr(self.weight(self.layout.up1_b)),
                        Arg::I32(1),
                        Arg::I32(height as i32),
                        Arg::I32(cols as i32),
                    ],
                )?;
                self.conv(
                    stream,
                    [1, 2 * height as i32, 2 * cols as i32, 64, 8],
                    up_out,
                    up_last,
                    self.weight(self.layout.last_w),
                )?;
                let count = 4 * (last - first) * cols;
                let written = item * 3 * plane + 4 * first * cols;
                self.launch(
                    unpack,
                    stream,
                    (cdiv(count, 256), 1, 1),
                    256,
                    0,
                    vec![
                        Arg::Ptr(output + (written * self.io_elem()) as u64),
                        Arg::Ptr(up_last + (4 * (first - top) * cols * 8 * elem) as u64),
                        Arg::Ptr(self.weight(self.layout.last_b)),
                        Arg::I32(plane as i32),
                        Arg::I32(count as i32),
                    ],
                )?;
            }
        }
        Ok(())
    }
}
