//! Byte offsets of every packed tensor, both in the all-FP32 `.ummodel` weight
//! section (mirroring `pemulih_gambar_common::schema::dat2_parameter_sizes`) and
//! in the device copy, where the half modes store the large matrices as FP16.

use crate::error::{InferError, Result};

pub const GROUPS: usize = 6;
pub const DEPTH: usize = 6;
pub const PAD: usize = 192;
pub const QKV: usize = 576;
pub const HIDDEN: usize = 384;
pub const POS_FLOATS: usize = 945 * 3;

#[derive(Clone, Copy)]
pub struct BlockLayout {
    pub spatial: bool,
    pub shifted: bool,
    pub qkv_w: usize,
    pub qkv_b: usize,
    pub pos0: usize,
    pub pos1: usize,
    pub temp: usize,
    pub dw_w: usize,
    pub dw_b: usize,
    pub ci_w1: usize,
    pub ci_b1: usize,
    pub ci_w2: usize,
    pub ci_b2: usize,
    pub si_w1: usize,
    pub si_b1: usize,
    pub si_w2: usize,
    pub si_b2: usize,
    pub proj_w: usize,
    pub proj_b: usize,
    pub fc1_w: usize,
    pub fc1_b: usize,
    pub sg_norm_g: usize,
    pub sg_norm_b: usize,
    pub sg_conv_w: usize,
    pub sg_conv_b: usize,
    pub fc2_w: usize,
    pub fc2_b: usize,
}

#[derive(Clone)]
pub struct GroupLayout {
    pub blocks: [BlockLayout; DEPTH],
    pub conv_w: usize,
    pub conv_b: usize,
}

#[derive(Clone)]
pub struct NetworkLayout {
    pub conv_first_w: usize,
    pub conv_first_b: usize,
    pub before_rg_g: usize,
    pub before_rg_b: usize,
    pub groups: [GroupLayout; GROUPS],
    pub final_norm_g: usize,
    pub final_norm_b: usize,
    pub conv_after_w: usize,
    pub conv_after_b: usize,
    pub before_up_w: usize,
    pub before_up_b: usize,
    pub up0_w: usize,
    pub up0_b: usize,
    pub up1_w: usize,
    pub up1_b: usize,
    pub last_w: usize,
    pub last_b: usize,
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    /// Every tensor in package order.
    pub tensors: Vec<Tensor>,
    pub bytes: usize,
}

#[derive(Clone, Copy)]
pub struct Tensor {
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    pub offset: usize,
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    pub floats: usize,
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    pub half: bool,
}

pub const fn shifted_block(group: usize, block: usize) -> bool {
    (group.is_multiple_of(2) && block == 2) || (group % 2 == 1 && (block == 0 || block == 4))
}

struct Builder {
    half: bool,
    tensors: Vec<Tensor>,
    bytes: usize,
}

impl Builder {
    fn push(&mut self, floats: usize, half: bool) -> usize {
        let offset = self.bytes.next_multiple_of(256);
        self.bytes = offset + floats * if half { 2 } else { 4 };
        self.tensors.push(Tensor {
            offset,
            floats,
            half,
        });
        offset
    }

    fn take(&mut self, floats: usize) -> usize {
        self.push(floats, false)
    }

    /// A linear or dense convolution weight, which the half modes use in FP16.
    fn matrix(&mut self, floats: usize) -> usize {
        self.push(floats, self.half)
    }
}

impl NetworkLayout {
    pub fn build(half: bool) -> Result<Self> {
        let mut b = Builder {
            half,
            tensors: Vec::new(),
            bytes: 0,
        };
        let conv_first_w = b.matrix(PAD * 9 * 8);
        let conv_first_b = b.take(PAD);
        let before_rg_g = b.take(PAD);
        let before_rg_b = b.take(PAD);
        let mut groups = Vec::with_capacity(GROUPS);
        for group in 0..GROUPS {
            let mut blocks = Vec::with_capacity(DEPTH);
            for block in 0..DEPTH {
                let spatial = block % 2 == 0;
                let qkv_w = b.matrix(QKV * PAD);
                let qkv_b = b.take(QKV);
                let (pos0, pos1, temp) = if spatial {
                    (b.take(POS_FLOATS), b.take(POS_FLOATS), 0)
                } else {
                    (0, 0, b.take(6))
                };
                let dw_w = b.take(9 * PAD);
                let dw_b = b.take(PAD);
                let ci_w1 = b.take(22 * PAD);
                let ci_b1 = b.take(22);
                let ci_w2 = b.take(PAD * 22);
                let ci_b2 = b.take(PAD);
                let si_w1 = b.take(11 * PAD);
                let si_b1 = b.take(11);
                let si_w2 = b.take(11);
                let si_b2 = b.take(1);
                let proj_w = b.matrix(PAD * PAD);
                let proj_b = b.take(PAD);
                let fc1_w = b.matrix(HIDDEN * PAD);
                let fc1_b = b.take(HIDDEN);
                let sg_norm_g = b.take(PAD);
                let sg_norm_b = b.take(PAD);
                let sg_conv_w = b.take(9 * PAD);
                let sg_conv_b = b.take(PAD);
                let fc2_w = b.matrix(PAD * PAD);
                let fc2_b = b.take(PAD);
                blocks.push(BlockLayout {
                    spatial,
                    shifted: shifted_block(group, block),
                    qkv_w,
                    qkv_b,
                    pos0,
                    pos1,
                    temp,
                    dw_w,
                    dw_b,
                    ci_w1,
                    ci_b1,
                    ci_w2,
                    ci_b2,
                    si_w1,
                    si_b1,
                    si_w2,
                    si_b2,
                    proj_w,
                    proj_b,
                    fc1_w,
                    fc1_b,
                    sg_norm_g,
                    sg_norm_b,
                    sg_conv_w,
                    sg_conv_b,
                    fc2_w,
                    fc2_b,
                });
            }
            let conv_w = b.matrix(PAD * 9 * PAD);
            let conv_b = b.take(PAD);
            groups.push(GroupLayout {
                blocks: blocks
                    .try_into()
                    .map_err(|_| InferError::InvalidArgument("Invalid DAT2 block count".into()))?,
                conv_w,
                conv_b,
            });
        }
        let final_norm_g = b.take(PAD);
        let final_norm_b = b.take(PAD);
        let conv_after_w = b.matrix(PAD * 9 * PAD);
        let conv_after_b = b.take(PAD);
        let before_up_w = b.matrix(64 * 9 * PAD);
        let before_up_b = b.take(64);
        let up0_w = b.matrix(256 * 9 * 64);
        let up0_b = b.take(256);
        let up1_w = b.matrix(256 * 9 * 64);
        let up1_b = b.take(256);
        let last_w = b.matrix(8 * 9 * 64);
        let last_b = b.take(8);
        Ok(Self {
            conv_first_w,
            conv_first_b,
            before_rg_g,
            before_rg_b,
            groups: groups
                .try_into()
                .map_err(|_| InferError::InvalidArgument("Invalid DAT2 group count".into()))?,
            final_norm_g,
            final_norm_b,
            conv_after_w,
            conv_after_b,
            before_up_w,
            before_up_b,
            up0_w,
            up0_b,
            up1_w,
            up1_b,
            last_w,
            last_b,
            bytes: b.bytes,
            tensors: b.tensors,
        })
    }
}
