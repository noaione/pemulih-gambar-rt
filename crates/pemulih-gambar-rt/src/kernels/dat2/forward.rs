//! DAT2 forward pass: mixed/FP16 use fused tensor-core linears while FP32
//! uses cuBLASLt; dense convolutions always run through cuDNN NHWC plans.

use std::collections::hash_map::Entry;
use std::ffi::c_void;

use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::{
    GemmIo, PlanShape, bind_conv_variant, cudnn_backend_execute, launch_kernel,
    memcpy_d_to_d_async, memset_d32_async,
};

use super::layout::{BlockLayout, HEAD_SLOT, PAD};
use super::{Dat2Session, GATE_FLOAT_SMEM, GRAM_SPLITS, K, SPATIAL_F32_SMEM, SPATIAL_HALF_SMEM};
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
    a: CUdeviceptr,
    up_big: CUdeviceptr,
    up_out: CUdeviceptr,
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

    #[allow(clippy::too_many_arguments)]
    fn conv(
        &mut self,
        stream: CUstream,
        h: i32,
        w: i32,
        cin: usize,
        cout: usize,
        input: CUdeviceptr,
        output: CUdeviceptr,
        weight: CUdeviceptr,
    ) -> Result<()> {
        let key: PlanShape = [h, w, cin as i32, cout as i32, 0];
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
        self.mark(stream, format!("conv {h}x{w} {cin}->{cout}"))?;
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
                vec![Arg::Ptr(c.a), Arg::Ptr(c.x), Arg::I32(count)],
            )?;
            self.gemm_f32(
                stream,
                576,
                count,
                c.a,
                self.weight32(block.qkv_w),
                self.weight32(block.qkv_b),
                c.qkv,
                false,
            )?;
        }

        if block.spatial {
            let padded_h = (c.h + 31) / 32 * 32;
            let padded_w = (c.w + 31) / 32 * 32;
            let table0 = self.weight32(block.pos0);
            let table1 = self.weight32(block.pos1);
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
                    Arg::Ptr(self.weight32(block.dw_w)),
                    Arg::Ptr(self.weight32(block.dw_b)),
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
                        Arg::Ptr(self.weight32(block.si_w1)),
                        Arg::Ptr(self.weight32(block.si_b1)),
                        Arg::Ptr(self.weight32(block.si_w2)),
                        Arg::Ptr(self.weight32(block.si_b2)),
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
                    Arg::Ptr(self.weight32(block.temp)),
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
                    Arg::Ptr(self.weight32(block.dw_w)),
                    Arg::Ptr(self.weight32(block.dw_b)),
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
                        Arg::Ptr(self.weight32(block.si_w1)),
                        Arg::Ptr(self.weight32(block.si_b1)),
                        Arg::Ptr(self.weight32(block.si_w2)),
                        Arg::Ptr(self.weight32(block.si_b2)),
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
                self.weight32(block.proj_w),
                self.weight32(block.proj_b),
                c.x,
                true,
            )?;
        }
        Ok(())
    }

    /// Half modes: QKV of a group's first block from `c.res`, after adding the
    /// previous group's convolution output in `c.att` and its bias.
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
                Arg::Ptr(self.weight_half(block.qkv_w)),
                Arg::Ptr(self.weight32(block.qkv_b)),
                Arg::Ptr(conv_bias.map_or(0, |_| c.att)),
                Arg::Ptr(conv_bias.map_or(0, |offset| self.weight32(offset))),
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
                Arg::Ptr(self.weight32(block.ci_w1)),
                Arg::Ptr(self.weight32(block.ci_b1)),
                Arg::Ptr(self.weight32(block.ci_w2)),
                Arg::Ptr(self.weight32(block.ci_b2)),
                Arg::I32(c.n),
                Arg::I32(c.area as i32),
            ],
        )
    }

    /// The half modes keep the group residual in `c.res`: the first block reads it,
    /// every later block reads `c.x`, and the last one emits the group convolution
    /// input in `c.cv`. `next` is the following block of the same group, whose QKV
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
                vec![Arg::Ptr(c.a), Arg::Ptr(c.x), Arg::I32(count)],
            )?;
            self.gemm_f32(
                stream,
                384,
                count,
                c.a,
                self.weight32(block.fc1_w),
                self.weight32(block.fc1_b),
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
                    Arg::Ptr(self.weight32(block.si_w1)),
                    Arg::Ptr(self.weight32(block.si_b1)),
                    Arg::Ptr(self.weight32(block.si_w2)),
                    Arg::Ptr(self.weight32(block.si_b2)),
                    Arg::Ptr(self.weight_half(block.proj_w)),
                    Arg::Ptr(self.weight32(block.proj_b)),
                    Arg::Ptr(c.hidden),
                    Arg::Ptr(self.weight_half(block.fc1_w)),
                    Arg::Ptr(self.weight32(block.fc1_b)),
                    Arg::Ptr(self.weight32(block.sg_norm_g)),
                    Arg::Ptr(self.weight32(block.sg_norm_b)),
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
                    Arg::Ptr(c.att),
                    Arg::Ptr(c.hidden),
                    Arg::Ptr(self.weight32(block.sg_norm_g)),
                    Arg::Ptr(self.weight32(block.sg_norm_b)),
                    Arg::Ptr(self.weight32(block.sg_conv_w)),
                    Arg::Ptr(self.weight32(block.sg_conv_b)),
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
                    Arg::Ptr(c.att),
                    Arg::Ptr(c.hidden),
                    Arg::Ptr(self.weight32(block.sg_conv_w)),
                    Arg::Ptr(self.weight32(block.sg_conv_b)),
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
                c.att,
                self.weight32(block.fc2_w),
                self.weight32(block.fc2_b),
                c.x,
                true,
            )?;
        } else {
            let mut args = vec![Arg::Ptr(c.x)];
            if next.is_none() {
                args.insert(0, Arg::Ptr(c.cv));
            }
            args.extend([
                Arg::Ptr(c.att),
                Arg::Ptr(self.weight_half(block.fc2_w)),
                Arg::Ptr(self.weight32(block.fc2_b)),
            ]);
            let k = if let Some(next) = next {
                args.extend([
                    Arg::Ptr(c.qkv),
                    Arg::Ptr(self.weight_half(next.qkv_w)),
                    Arg::Ptr(self.weight32(next.qkv_b)),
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
            a: arena + b.a as u64,
            up_big: arena + b.up_big as u64,
            up_out: arena + b.up_out as u64,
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
            h,
            w,
            8,
            PAD,
            c.in_packed,
            c.fea,
            self.conv_weight(self.layout.conv_first_w),
        )?;
        let tk = i32::try_from(tokens)
            .map_err(|_| InferError::InvalidArgument("DAT2 token count is too large".into()))?;
        let ln_init = if self.fp32 {
            K::LnInitFloat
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
                Arg::Ptr(self.weight32(self.layout.conv_first_b)),
                Arg::Ptr(self.weight32(self.layout.before_rg_g)),
                Arg::Ptr(self.weight32(self.layout.before_rg_b)),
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
                        Arg::Ptr(c.cv),
                        Arg::Ptr(c.x),
                        Arg::I32(i32::try_from(tokens * 192).unwrap_or(i32::MAX)),
                    ],
                )?;
            }
            self.conv(
                stream,
                h,
                w,
                PAD,
                PAD,
                c.cv,
                c.att,
                self.conv_weight(group_w),
            )?;
            if !self.fp32 && group_idx + 1 < self.layout.groups.len() {
                continue; // The next group's QKV kernel adds this residual.
            }
            let grad = if self.fp32 {
                K::GroupResidualFloat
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
                    Arg::Ptr(c.att),
                    Arg::Ptr(self.weight32(group_b)),
                    Arg::I32(i32::try_from(tokens * 192).unwrap_or(i32::MAX)),
                ],
            )?;
        }

        let ln_final = if self.fp32 {
            K::LnAffineF32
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
                Arg::Ptr(c.cv),
                Arg::Ptr(c.x),
                Arg::Ptr(self.weight32(self.layout.final_norm_g)),
                Arg::Ptr(self.weight32(self.layout.final_norm_b)),
                Arg::I32(tk),
            ],
        )?;
        self.conv(
            stream,
            h,
            w,
            PAD,
            PAD,
            c.cv,
            c.att,
            self.conv_weight(self.layout.conv_after_w),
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
                Arg::Ptr(c.cv),
                Arg::Ptr(c.att),
                Arg::Ptr(self.weight32(self.layout.conv_after_b)),
                Arg::Ptr(c.fea),
                Arg::Ptr(self.weight32(self.layout.conv_first_b)),
                Arg::I32(i32::try_from(tokens * 192).unwrap_or(i32::MAX)),
            ],
        )?;
        self.conv(
            stream,
            h,
            w,
            PAD,
            64,
            c.cv,
            c.att,
            self.conv_weight(self.layout.before_up_w),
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
                Arg::Ptr(c.att),
                Arg::Ptr(self.weight32(self.layout.before_up_b)),
                Arg::I32(i32::try_from(tokens * 64).unwrap_or(i32::MAX)),
            ],
        )?;
        self.conv(
            stream,
            h,
            w,
            64,
            256,
            c.att,
            c.hidden,
            self.conv_weight(self.layout.up0_w),
        )?;
        let shuffle0 = if self.fp32 {
            K::ShuffleFloat
        } else {
            K::ShuffleHalf
        };
        self.launch(
            shuffle0,
            stream,
            (cdiv(total_pixels * 64, 256), 1, 1),
            256,
            0,
            vec![
                Arg::Ptr(c.qkv),
                Arg::Ptr(c.hidden),
                Arg::Ptr(self.weight32(self.layout.up0_b)),
                Arg::I32(n),
                Arg::I32(h),
                Arg::I32(w),
            ],
        )?;
        self.conv(
            stream,
            2 * h,
            2 * w,
            64,
            256,
            c.qkv,
            c.up_big,
            self.conv_weight(self.layout.up1_w),
        )?;
        let shuffle1 = if self.fp32 {
            K::ShuffleFloat
        } else {
            K::ShuffleHalf
        };
        self.launch(
            shuffle1,
            stream,
            (cdiv(total_pixels * 4 * 64, 256), 1, 1),
            256,
            0,
            vec![
                Arg::Ptr(c.up_out),
                Arg::Ptr(c.up_big),
                Arg::Ptr(self.weight32(self.layout.up1_b)),
                Arg::I32(n),
                Arg::I32(2 * h),
                Arg::I32(2 * w),
            ],
        )?;
        self.conv(
            stream,
            4 * h,
            4 * w,
            64,
            8,
            c.up_out,
            c.att,
            self.conv_weight(self.layout.last_w),
        )?;
        let unpack = if self.fp32 {
            K::UnpackFloatToFloat
        } else if self.fp16 {
            K::UnpackHalfToHalf
        } else {
            K::UnpackHalfToFloat
        };
        self.launch(
            unpack,
            stream,
            (cdiv(total_pixels * 16, 256), 1, 1),
            256,
            0,
            vec![
                Arg::Ptr(output),
                Arg::Ptr(c.att),
                Arg::Ptr(self.weight32(self.layout.last_b)),
                Arg::I32(n),
                Arg::I32(4 * h),
                Arg::I32(4 * w),
            ],
        )?;
        let _ = HEAD_SLOT;
        Ok(())
    }
}
