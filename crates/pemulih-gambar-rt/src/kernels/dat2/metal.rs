//! Native Metal runtime for DAT2 (FP32, Mixed, and FP16, plus opt-in Metal 4 MPP).
//!
//! Shares `shaders/common/token_ops.metal` with FDAT, uses `shaders/dat2/ops.metal` for
//! 8x32/32x8 shifted window attention, spatial/channel interaction, and gating, and reuses
//! `gaterv3_gemm_direct_*` / `moesr_winograd_*` (plus MPP variants when `tensor_ops=1`).

use std::time::Instant;

use half::f16;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelFamily, ModelInfo, ModelPackage, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_metal::{
    Buffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLComputePipelineState, MetalContext, MetalError, ProtocolObject, Retained,
};

use super::Dat2Shape;
use super::layout::{BlockLayout, NetworkLayout, PAD, POS_FLOATS};
use crate::error::{InferError, Result, narrow};
use crate::kernel::KernelSession;
use crate::kernels::metal::winograd::{
    append_ohwi_winograd_f16, append_ohwi_winograd_f32, check_tensor_ops, parse_tensor_ops,
};
use crate::kernels::metal::{MetalPrecision, Push, ensure_buffer, ensure_private_buffer};
use crate::metal_tiler::{MetalModelBatch, MetalTiler};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

const S: i32 = PAD as i32; // 192
const HEADS: i32 = S / 32; // 6
const RGB_MEAN: [f32; 3] = [0.4488, 0.4371, 0.4040];
const RESIDUAL_SCALE: f32 = 64.0;
const EPSILON: f32 = 1e-5;
const RESIDUAL_EPSILON: f32 = EPSILON / (RESIDUAL_SCALE * RESIDUAL_SCALE);
const MAP_HIDDEN: usize = 22;
const GRAM_SPLITS: usize = 128;
const GRAM_PARTIAL: usize = 1088;

fn read_f32(data: &[u8], byte_offset: usize, count: usize) -> Vec<f32> {
    data[byte_offset..byte_offset + count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn push_f32_slice(out: &mut Vec<u8>, values: &[f32]) -> Result<usize> {
    let start = out.len().next_multiple_of(16);
    out.resize(start, 0);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    narrow(start, "DAT2 Metal FP32 weight offset")
}

fn push_conv_weights(
    out: &mut Vec<u8>,
    values: &[f32],
    precision: MetalPrecision,
) -> Result<usize> {
    let start = out.len().next_multiple_of(16);
    out.resize(start, 0);
    if precision == MetalPrecision::Fp32 {
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    } else {
        for &v in values {
            out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
    }
    narrow(start, "DAT2 Metal conv weight offset")
}

fn push_bias(
    out: &mut Vec<u8>,
    values: &[f32],
    precision: MetalPrecision,
) -> Result<usize> {
    let start = out.len().next_multiple_of(16);
    out.resize(start, 0);
    if precision == MetalPrecision::Fp16 {
        for &v in values {
            out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
    } else {
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    narrow(start, "DAT2 Metal bias offset")
}

fn push_wino_3x3(
    out: &mut Vec<u8>,
    ohwi: &[f32],
    cin: usize,
    cout: usize,
    precision: MetalPrecision,
) -> Result<Option<i32>> {
    if !cin.is_multiple_of(16) || !cout.is_multiple_of(8) {
        return Ok(None);
    }
    if precision == MetalPrecision::Fp32 {
        let mut raw = Vec::with_capacity(ohwi.len() * 4);
        for &v in ohwi {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        Ok(Some(append_ohwi_winograd_f32(&raw, 0, cin, cout, out)?))
    } else {
        let mut raw = Vec::with_capacity(ohwi.len() * 2);
        for &v in ohwi {
            raw.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        append_ohwi_winograd_f16(&raw, 0, cin, cout, out)
    }
}

#[derive(Clone, Copy)]
struct ConvW {
    w: usize,
    wino: Option<i32>,
    b: Option<usize>,
}

struct BlockW {
    spatial: bool,
    shifted: bool,
    tables: [usize; 2],
    temperature: usize,
    channel_map: [usize; 2],
    qkv: [ConvW; 3], // [V, K, Q]
    branch: [usize; 2],
    spatial_map: [usize; 2],
    proj: ConvW,
    norm: [usize; 2],
    fc1: [ConvW; 2],
    gate: [usize; 2],
    fc2: ConvW,
}

struct PackedWeights {
    mean: usize,
    identity: [usize; 2],
    first: ConvW,
    first_norm: [usize; 2],
    groups: Vec<(Vec<BlockW>, ConvW)>,
    last_norm: [usize; 2],
    after: ConvW,
    before_up: ConvW,
    up: [ConvW; 2],
    last: ConvW,
    bytes: Vec<u8>,
}

struct Source<'a> {
    data: &'a [u8],
    out: Vec<u8>,
    precision: MetalPrecision,
}

impl Source<'_> {
    fn read(&self, at: usize, count: usize) -> Vec<f32> {
        read_f32(self.data, at, count)
    }

    fn floats(&mut self, at: usize, count: usize) -> Result<usize> {
        let v = self.read(at, count);
        push_f32_slice(&mut self.out, &v)
    }

    fn linear(&mut self, w_at: usize, b_at: usize, part: usize) -> Result<ConvW> {
        let w = self.read(w_at + part * PAD * PAD * 4, PAD * PAD);
        let b = self.read(b_at + part * PAD * 4, PAD);
        Ok(ConvW {
            w: push_conv_weights(&mut self.out, &w, self.precision)?,
            wino: None,
            b: Some(push_bias(&mut self.out, &b, self.precision)?),
        })
    }

    fn conv_3x3(
        &mut self,
        w_at: usize,
        b_at: usize,
        cin: usize,
        cout: usize,
        bias_scale: f32,
        try_wino: bool,
    ) -> Result<ConvW> {
        let w = self.read(w_at, cout * 9 * cin);
        let b: Vec<f32> = self.read(b_at, cout).iter().map(|v| v * bias_scale).collect();
        let wino = if try_wino {
            push_wino_3x3(&mut self.out, &w, cin, cout, self.precision)?
        } else {
            None
        };
        let w_off = if wino.is_none() {
            push_conv_weights(&mut self.out, &w, self.precision)?
        } else {
            0
        };
        let b_off = Some(push_bias(&mut self.out, &b, self.precision)?);
        Ok(ConvW {
            w: w_off,
            wino,
            b: b_off,
        })
    }

    fn channel_map(&mut self, b: &BlockLayout) -> Result<[usize; 2]> {
        let w1 = self.read(b.ci_w1, MAP_HIDDEN * PAD);
        let b1 = self.read(b.ci_b1, MAP_HIDDEN);
        let w2 = self.read(b.ci_w2, PAD * MAP_HIDDEN);
        let b2 = self.read(b.ci_b2, PAD);
        let mut first = w1;
        first.resize((MAP_HIDDEN + 1) * PAD, 0.0);
        for (row, &bias) in b1.iter().enumerate() {
            first[row * PAD + 30] = bias;
        }
        first[MAP_HIDDEN * PAD + 30] = 10.0;
        let wide = (MAP_HIDDEN + 1).next_multiple_of(4);
        let mut second = vec![0.0; PAD * wide];
        for (row, (wrow, &bias)) in second
            .chunks_exact_mut(wide)
            .zip(w2.as_chunks::<MAP_HIDDEN>().0.iter().zip(&b2))
        {
            row[..MAP_HIDDEN].copy_from_slice(wrow);
            row[MAP_HIDDEN] = bias / 10.0;
        }
        Ok([
            push_f32_slice(&mut self.out, &first)?,
            push_f32_slice(&mut self.out, &second)?,
        ])
    }

    fn block(&mut self, b: &BlockLayout) -> Result<BlockW> {
        let channel_map = self.channel_map(b)?;
        let (tables, temperature) = if b.spatial {
            (
                [
                    self.floats(b.pos0, POS_FLOATS)?,
                    self.floats(b.pos1, POS_FLOATS)?,
                ],
                0,
            )
        } else {
            ([0, 0], self.floats(b.temp, HEADS as usize)?)
        };
        let qkv = [
            self.linear(b.qkv_w, b.qkv_b, 2)?,
            self.linear(b.qkv_w, b.qkv_b, 1)?,
            self.linear(b.qkv_w, b.qkv_b, 0)?,
        ];
        let branch = [self.floats(b.dw_w, 9 * PAD)?, self.floats(b.dw_b, PAD)?];
        let mut hidden = [
            self.read(b.si_b1, 11),
            self.read(b.si_w2, 11),
            self.read(b.si_b2, 1),
        ]
        .concat();
        hidden.resize(32, 0.0);
        let spatial_map = [
            self.floats(b.si_w1, 11 * PAD)?,
            push_f32_slice(&mut self.out, &hidden)?,
        ];
        let proj = self.linear(b.proj_w, b.proj_b, 0)?;
        let norm = [
            self.floats(b.sg_norm_g, PAD)?,
            self.floats(b.sg_norm_b, PAD)?,
        ];
        let fc1 = [
            self.linear(b.fc1_w, b.fc1_b, 0)?,
            self.linear(b.fc1_w, b.fc1_b, 1)?,
        ];
        let gate = [
            self.floats(b.sg_conv_w, 9 * PAD)?,
            self.floats(b.sg_conv_b, PAD)?,
        ];
        let fc2 = self.linear(b.fc2_w, b.fc2_b, 0)?;
        Ok(BlockW {
            spatial: b.spatial,
            shifted: b.shifted,
            tables,
            temperature,
            channel_map,
            qkv,
            branch,
            spatial_map,
            proj,
            norm,
            fc1,
            gate,
            fc2,
        })
    }
}

fn pack_weights(
    data: &[u8],
    net: &NetworkLayout,
    precision: MetalPrecision,
) -> Result<PackedWeights> {
    let mut src = Source {
        data,
        out: Vec::new(),
        precision,
    };
    let mean = push_f32_slice(&mut src.out, &RGB_MEAN)?;
    let identity = [
        push_f32_slice(&mut src.out, &[1.0; PAD])?,
        push_f32_slice(&mut src.out, &[0.0; PAD])?,
    ];
    let first = src.conv_3x3(net.conv_first_w, net.conv_first_b, 8, PAD, 1.0, false)?;
    let g0: Vec<f32> = src
        .read(net.before_rg_g, PAD)
        .iter()
        .map(|v| v / RESIDUAL_SCALE)
        .collect();
    let b0: Vec<f32> = src
        .read(net.before_rg_b, PAD)
        .iter()
        .map(|v| v / RESIDUAL_SCALE)
        .collect();
    let first_norm = [
        push_f32_slice(&mut src.out, &g0)?,
        push_f32_slice(&mut src.out, &b0)?,
    ];
    let mut groups = Vec::with_capacity(net.groups.len());
    for g in &net.groups {
        let mut blocks = Vec::with_capacity(g.blocks.len());
        for blk in &g.blocks {
            blocks.push(src.block(blk)?);
        }
        let conv = src.conv_3x3(g.conv_w, g.conv_b, PAD, PAD, 1.0 / RESIDUAL_SCALE, true)?;
        groups.push((blocks, conv));
    }
    let last_norm = [
        src.floats(net.final_norm_g, PAD)?,
        src.floats(net.final_norm_b, PAD)?,
    ];
    let after = src.conv_3x3(net.conv_after_w, net.conv_after_b, PAD, PAD, 1.0, true)?;
    let before_up = src.conv_3x3(net.before_up_w, net.before_up_b, PAD, 64, 1.0, true)?;
    let up = [
        src.conv_3x3(net.up0_w, net.up0_b, 64, 256, 1.0, true)?,
        src.conv_3x3(net.up1_w, net.up1_b, 64, 256, 1.0, true)?,
    ];
    let last = src.conv_3x3(net.last_w, net.last_b, 64, 8, 1.0, true)?;
    Ok(PackedWeights {
        mean,
        identity,
        first,
        first_norm,
        groups,
        last_norm,
        after,
        before_up,
        up,
        last,
        bytes: src.out,
    })
}

#[derive(Clone, Copy)]
enum OpMode {
    Standard,
    RgbOut,
}

struct DispatchOp {
    kernel: &'static str,
    mode: OpMode,
    push: Push,
    groups: [usize; 3],
    threads: [usize; 3],
}

struct CompiledGraph {
    n: i32,
    h: i32,
    w: i32,
    ops: Vec<DispatchOp>,
    arena_bytes: usize,
    fp32_bytes: usize,
}

struct Builder {
    precision: MetalPrecision,
    use_tensor_ops: bool,
    n: i32,
    mixed: i32,
    arena_elems: usize,
    fp32_elems: usize,
    ops: Vec<DispatchOp>,
}

impl Builder {
    fn k(&self, f16_name: &'static str, f32_name: &'static str) -> &'static str {
        if self.precision == MetalPrecision::Fp32 {
            f32_name
        } else {
            f16_name
        }
    }

    fn alloc(&mut self, count: usize) -> Result<i32> {
        let off = self.arena_elems;
        self.arena_elems += count.next_multiple_of(16);
        narrow(off, "DAT2 Metal arena offset")
    }

    fn alloc_f32(&mut self, count: usize) -> Result<i32> {
        let off = self.fp32_elems;
        self.fp32_elems += count.next_multiple_of(16);
        narrow(off, "DAT2 Metal FP32 offset")
    }

    #[allow(clippy::too_many_arguments)]
    fn push_conv(
        &mut self,
        x_off: i32,
        cin: i32,
        out_off: i32,
        cout: i32,
        h: i32,
        w: i32,
        ksize: i32,
        cw: ConvW,
    ) {
        self.push_conv_fused(x_off, cin, out_off, cout, h, w, ksize, cw, 0, 0.0);
    }

    fn can_fuse_gemm(&self, h: i32, w: i32, cin: i32, cout: i32) -> bool {
        let m = (self.n as usize) * (h as usize) * (w as usize);
        let is_f32 = self.precision == MetalPrecision::Fp32;
        let bm = if is_f32 { 64 } else { 128 };
        (!self.use_tensor_ops || is_f32)
            && (cin as usize).is_multiple_of(8)
            && (((cout as usize).is_multiple_of(64) && m.is_multiple_of(64))
                || ((cout as usize).is_multiple_of(32) && m.is_multiple_of(bm)))
    }

    #[allow(clippy::too_many_arguments)]
    fn push_conv_fused(
        &mut self,
        x_off: i32,
        cin: i32,
        out_off: i32,
        cout: i32,
        h: i32,
        w: i32,
        ksize: i32,
        cw: ConvW,
        fused_scratch: i32,
        res_scale: f32,
    ) -> bool {
        let m = (self.n as usize) * (h as usize) * (w as usize);
        let is_f32 = self.precision == MetalPrecision::Fp32;
        let bm32 = if is_f32 || self.use_tensor_ops { 64 } else { 128 };
        let (kernel, w_off, groups, threads, did_fuse) = if ksize == 3 && let Some(wino) = cw.wino {
            let k = match (self.precision, self.use_tensor_ops) {
                (MetalPrecision::Fp32, _) => "moesr_winograd_k16_f32",
                (MetalPrecision::Mixed, true) if cin % 32 == 0 => "moesr_mpp_winograd_k32_mixed",
                (MetalPrecision::Mixed, true) => "moesr_mpp_winograd_k16_mixed",
                (MetalPrecision::Mixed, false) if cin % 32 == 0 => "moesr_winograd_k32_mixed",
                (MetalPrecision::Mixed, false) => "moesr_winograd_k16_mixed",
                (MetalPrecision::Fp16, true) if cin % 32 == 0 => "moesr_mpp_winograd_k32_f16",
                (MetalPrecision::Fp16, true) => "moesr_mpp_winograd_k16_f16",
                (MetalPrecision::Fp16, false) if cin % 32 == 0 => "moesr_winograd_k32_f16",
                (MetalPrecision::Fp16, false) => "moesr_winograd_k16_f16",
            };
            let tx = ((w + 1) / 2 + 3) / 4;
            let ty = ((h + 1) / 2 + 3) / 4;
            (
                k,
                wino,
                [(self.n * tx * ty) as usize, (cout as usize).div_ceil(32), 1],
                [128, 1, 1],
                false,
            )
        } else if ksize == 1
            && self.use_tensor_ops
            && !is_f32
            && (cout as usize).is_multiple_of(128)
            && m.is_multiple_of(64)
            && (cin as usize).is_multiple_of(8)
        {
            let k = match self.precision {
                MetalPrecision::Mixed => "gaterv3_mpp_gemm_64x128_mixed",
                MetalPrecision::Fp16 => "gaterv3_mpp_gemm_64x128_f16",
                MetalPrecision::Fp32 => unreachable!(),
            };
            (
                k,
                cw.w as i32,
                [((cout as usize) / 128) * (m / 64), 1, 1],
                [128, 1, 1],
                false,
            )
        } else if ksize == 1
            && (cout as usize).is_multiple_of(64)
            && m.is_multiple_of(64)
            && (cin as usize).is_multiple_of(8)
        {
            let k = match (self.precision, self.use_tensor_ops) {
                (MetalPrecision::Fp32, _) => "gaterv3_gemm_direct_f32_n64",
                (MetalPrecision::Mixed, true) => "gaterv3_mpp_gemm_64x64_mixed",
                (MetalPrecision::Mixed, false) => "gaterv3_gemm_direct_n64_mixed",
                (MetalPrecision::Fp16, true) => "gaterv3_mpp_gemm_64x64_f16",
                (MetalPrecision::Fp16, false) => "gaterv3_gemm_direct_n64_f16",
            };
            (
                k,
                cw.w as i32,
                [((cout as usize) / 64) * (m / 64), 1, 1],
                [128, 1, 1],
                !self.use_tensor_ops || is_f32,
            )
        } else if ksize == 1
            && (cout as usize).is_multiple_of(32)
            && m.is_multiple_of(bm32)
            && (cin as usize).is_multiple_of(8)
        {
            let (k, th) = match (self.precision, self.use_tensor_ops) {
                (MetalPrecision::Fp32, _) => ("gaterv3_gemm_direct_f32_n32", 64),
                (MetalPrecision::Mixed, true) => ("gaterv3_mpp_gemm_64x32_mixed", 128),
                (MetalPrecision::Mixed, false) => ("gaterv3_gemm_direct_n32_mixed", 128),
                (MetalPrecision::Fp16, true) => ("gaterv3_mpp_gemm_64x32_f16", 128),
                (MetalPrecision::Fp16, false) => ("gaterv3_gemm_direct_n32_f16", 128),
            };
            (
                k,
                cw.w as i32,
                [((cout as usize) / 32) * (m / bm32), 1, 1],
                [th, 1, 1],
                !self.use_tensor_ops || is_f32,
            )
        } else {
            let k = match self.precision {
                MetalPrecision::Fp32 => "gaterv3_conv_f32",
                MetalPrecision::Mixed => "gaterv3_conv_mixed",
                MetalPrecision::Fp16 => "gaterv3_conv_f16",
            };
            (
                k,
                cw.w as i32,
                [m.div_ceil(32) * (cout as usize).div_ceil(32), 1, 1],
                [8, 8, 1],
                false,
            )
        };
        let mut more = [0i32; 8];
        let scratch = if did_fuse && fused_scratch != 0 {
            if fused_scratch == 3 {
                more[0] = res_scale.to_bits() as i32;
            }
            fused_scratch
        } else {
            0
        };
        self.ops.push(DispatchOp {
            kernel,
            mode: OpMode::Standard,
            push: Push {
                offsets: [x_off, -1, -1, -1],
                channels: [cin, 0, 0, 0],
                weights: [w_off, cw.b.map_or(-1, |b| b as i32), 0, 0],
                output_offset: out_off,
                output_channels: cout,
                h,
                w,
                batch: self.n,
                kernel_size: ksize,
                mixed: self.mixed,
                scratch,
                more,
                ..Push::default()
            },
            groups,
            threads,
        });
        did_fuse && fused_scratch != 0
    }

    #[allow(clippy::too_many_arguments)]
    fn push_norm(
        &mut self,
        x_off: i32,
        out_off: i32,
        h: i32,
        w: i32,
        nw: [usize; 2],
        eps: f32,
    ) {
        let tokens = (self.n * h * w) as usize;
        self.ops.push(DispatchOp {
            kernel: self.k("token_norm_f16", "token_norm_f32"),
            mode: OpMode::Standard,
            push: Push {
                offsets: [x_off, -1, -1, -1],
                channels: [S, 0, 0, 0],
                weights: [nw[0] as i32, nw[1] as i32, 0, 0],
                output_offset: out_off,
                output_channels: S,
                h,
                w,
                batch: self.n,
                scratch: eps.to_bits() as i32,
                mixed: self.mixed,
                ..Push::default()
            },
            groups: [tokens.div_ceil(4), 1, 1],
            threads: [128, 1, 1],
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn push_dw(
        &mut self,
        x_off: i32,
        mul_off: i32,
        out_off: i32,
        h: i32,
        w: i32,
        dw: [usize; 2],
        gelu: bool,
    ) {
        let qt = if self.precision == MetalPrecision::Fp32 { 4 } else { 8 };
        let q_groups = ((S / 4) / qt) as usize;
        self.ops.push(DispatchOp {
            kernel: self.k("token_depthwise_f16", "token_depthwise_f32"),
            mode: OpMode::Standard,
            push: Push {
                offsets: [x_off, mul_off, -1, -1],
                channels: [S, 0, 0, 0],
                weights: [dw[0] as i32, dw[1] as i32, 0, 0],
                output_offset: out_off,
                output_channels: S,
                h,
                w,
                batch: self.n,
                kernel_size: i32::from(gelu),
                mixed: self.mixed,
                ..Push::default()
            },
            groups: [
                (w as usize).div_ceil(16),
                (h as usize).div_ceil(8),
                (self.n as usize) * q_groups,
            ],
            threads: [256, 1, 1],
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn push_add_scaled(&mut self, a: i32, scale: f32, b: i32, out: i32, h: i32, w: i32) {
        let quads = (self.n * h * w * (S / 4)) as usize;
        self.ops.push(DispatchOp {
            kernel: self.k("token_add_scaled_f16", "token_add_scaled_f32"),
            mode: OpMode::Standard,
            push: Push {
                offsets: [a, b, -1, -1],
                channels: [S, S, 0, 0],
                output_offset: out,
                output_channels: S,
                h,
                w,
                batch: self.n,
                scratch: scale.to_bits() as i32,
                mixed: self.mixed,
                ..Push::default()
            },
            groups: [quads.div_ceil(64), 1, 1],
            threads: [64, 1, 1],
        });
    }

    fn push_gelu(&mut self, x: i32, h: i32, w: i32) {
        let quads = (self.n * h * w * (S / 4)) as usize;
        self.ops.push(DispatchOp {
            kernel: self.k("token_gelu_f16", "token_gelu_f32"),
            mode: OpMode::Standard,
            push: Push {
                offsets: [x, -1, -1, -1],
                channels: [S, 0, 0, 0],
                output_offset: x,
                output_channels: S,
                h,
                w,
                batch: self.n,
                mixed: self.mixed,
                ..Push::default()
            },
            groups: [quads.div_ceil(64), 1, 1],
            threads: [64, 1, 1],
        });
    }

    fn push_shuffle(&mut self, x: i32, out: i32, c_out: i32, h_in: i32, w_in: i32) {
        let (h_out, w_out) = (h_in * 2, w_in * 2);
        let quads = (self.n * h_out * w_out * (c_out / 4)) as usize;
        self.ops.push(DispatchOp {
            kernel: self.k("token_shuffle_f16", "token_shuffle_f32"),
            mode: OpMode::Standard,
            push: Push {
                offsets: [x, -1, -1, -1],
                channels: [c_out * 4, 0, 0, 0],
                output_offset: out,
                output_channels: c_out,
                h: h_out,
                w: w_out,
                batch: self.n,
                input_h: h_in,
                input_w: w_in,
                mixed: self.mixed,
                ..Push::default()
            },
            groups: [quads.div_ceil(64), 1, 1],
            threads: [64, 1, 1],
        });
    }

    fn push_channel_map(&mut self, sums: i32, out: i32, h: i32, w: i32, cm: [usize; 2], in_h: i32) {
        let hidden = (MAP_HIDDEN + 1) as i32;
        self.ops.push(DispatchOp {
            kernel: "token_channel_map",
            mode: OpMode::Standard,
            push: Push {
                offsets: [sums, -1, -1, -1],
                weights: [cm[0] as i32, cm[1] as i32, (hidden + 3) / 4, 0],
                output_offset: out,
                output_channels: S,
                h: 1,
                w: 1,
                batch: self.n,
                input_h: in_h,
                input_w: 1,
                kernel_size: hidden,
                scratch: h * w,
                ..Push::default()
            },
            groups: [self.n as usize, 1, 1],
            threads: [64, 1, 1],
        });
    }
}

fn build_graph(
    p: &PackedWeights,
    precision: MetalPrecision,
    use_tensor_ops: bool,
    shape: Dat2Shape,
) -> Result<CompiledGraph> {
    let Dat2Shape { n, h, w } = shape;
    let tokens = (n as usize) * (h as usize) * (w as usize);
    let plane = tokens * PAD;

    let mut b = Builder {
        precision,
        use_tensor_ops,
        n,
        mixed: precision.mixed_flag(),
        arena_elems: 0,
        fp32_elems: 0,
        ops: Vec::new(),
    };

    let in_packed = b.alloc(tokens * 8)?;
    let first_buf = b.alloc(plane)?;
    let x = b.alloc(plane)?;
    let shortcut = b.alloc(plane)?;
    let norm_buf = b.alloc(plane)?;
    let q = b.alloc(plane)?;
    let k = b.alloc(plane)?;
    let v = b.alloc(plane)?;
    let branch = b.alloc(plane)?;
    let a = b.alloc(plane)?;
    let fc1_a = b.alloc(plane)?;
    let fc1_b = b.alloc(plane)?;
    let attn_mat = b.alloc((n as usize) * (HEADS as usize) * 1024)?;

    // Upsampler buffers overlap dead trunk space starting at `x`.
    let trunk_end = b.arena_elems;
    let up_b64 = x;
    let up_after_off = (x as usize) + plane;
    let up_after = narrow(up_after_off, "DAT2 up_after")?;
    let up_buf0_off = up_after_off + (tokens * 64).next_multiple_of(16);
    let up_buf1_off = up_buf0_off + (tokens * 256).next_multiple_of(16);
    let up_big0_off = up_buf1_off + (tokens * 4 * 64).next_multiple_of(16);
    let up_big1_off = up_big0_off + (tokens * 4 * 256).next_multiple_of(16);
    let up_big_shuf_off = up_big1_off + (tokens * 16 * 64).next_multiple_of(16);
    let up_last_off = up_big_shuf_off + (tokens * 16 * 8).next_multiple_of(16);
    b.arena_elems = trunk_end.max(up_last_off);
    let up_buf0 = narrow(up_buf0_off, "DAT2 up_buf0")?;
    let up_buf1 = narrow(up_buf1_off, "DAT2 up_buf1")?;
    let up_big0 = narrow(up_big0_off, "DAT2 up_big0")?;
    let up_big1 = narrow(up_big1_off, "DAT2 up_big1")?;
    let up_last = narrow(up_big_shuf_off, "DAT2 up_last")?;
    let _ = up_b64;

    let row_sums = b.alloc_f32((n as usize) * (h as usize) * PAD)?;
    let v_sums = b.alloc_f32((n as usize) * PAD)?;
    let cmap = b.alloc_f32((n as usize) * PAD)?;
    let gram = b.alloc_f32((n as usize) * (HEADS as usize) * GRAM_SPLITS * GRAM_PARTIAL)?;

    // Pack RGB with mean subtraction
    let pack_quads = (n * h * w * 2) as usize;
    b.ops.push(DispatchOp {
        kernel: b.k("token_pack_f16", "token_pack_f32"),
        mode: OpMode::Standard,
        push: Push {
            offsets: [0, -1, -1, -1],
            weights: [p.mean as i32, -1, 0, 0],
            output_offset: in_packed,
            output_channels: 8,
            h,
            w,
            batch: n,
            input_h: h,
            input_w: w,
            kernel_size: 1,
            mixed: b.mixed,
            ..Push::default()
        },
        groups: [pack_quads.div_ceil(64), 1, 1],
        threads: [64, 1, 1],
    });

    // First conv + scaled norm -> `shortcut`
    b.push_conv(in_packed, 8, first_buf, S, h, w, 3, p.first);
    b.push_norm(first_buf, shortcut, h, w, p.first_norm, EPSILON);

    let win_cnt = ((h + 31) / 32) * ((w + 31) / 32) * 4;
    let inv_res = 1.0 / RESIDUAL_SCALE;

    for (blocks, gconv) in &p.groups {
        let mut bx = shortcut;
        for (bi, blk) in blocks.iter().enumerate() {
            // Keep `shortcut` intact during the group for the group tail residual.
            let block_out = if bi == 0 { x } else { bx };
            b.push_norm(bx, norm_buf, h, w, p.identity, RESIDUAL_EPSILON);
            b.push_conv(norm_buf, S, v, S, h, w, 1, blk.qkv[0]);
            b.push_conv(norm_buf, S, k, S, h, w, 1, blk.qkv[1]);
            b.push_conv(norm_buf, S, q, S, h, w, 1, blk.qkv[2]);
            b.push_dw(v, -1, branch, h, w, blk.branch, true);

            let (in0, in1) = if blk.spatial {
                for (half, width) in [(0i32, 32i32), (1i32, 8i32)] {
                    b.ops.push(DispatchOp {
                        kernel: b.k("dat2_window_attn_f16", "dat2_window_attn_f32"),
                        mode: OpMode::Standard,
                        push: Push {
                            offsets: [q, k, v, -1],
                            channels: [S, S, S, 0],
                            weights: [blk.tables[half as usize] as i32, 0, 0, 0],
                            output_offset: a,
                            output_channels: S,
                            h,
                            w,
                            batch: n,
                            kernel_size: width,
                            channel_offset: half * (HEADS / 2),
                            scratch: i32::from(blk.shifted),
                            mixed: b.mixed,
                            ..Push::default()
                        },
                        groups: [(n * win_cnt * 12) as usize, 1, 1],
                        threads: [128, 1, 1],
                    });
                }
                let rs_quads = (n * h * (S / 4)) as usize;
                b.ops.push(DispatchOp {
                    kernel: b.k("token_row_sum_f16", "token_row_sum_f32"),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [branch, -1, -1, -1],
                        channels: [S, 0, 0, 0],
                        output_offset: row_sums,
                        output_channels: S,
                        h,
                        w: 1,
                        batch: n,
                        input_h: h,
                        input_w: w,
                        ..Push::default()
                    },
                    groups: [rs_quads.div_ceil(64), 1, 1],
                    threads: [64, 1, 1],
                });
                b.push_channel_map(row_sums, cmap, h, w, blk.channel_map, h);
                (a, branch)
            } else {
                b.ops.push(DispatchOp {
                    kernel: b.k("token_gram_f16", "token_gram_f32"),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [q, k, v, -1],
                        channels: [S, S, S, 0],
                        output_offset: gram,
                        output_channels: (HEADS as usize * GRAM_SPLITS * GRAM_PARTIAL) as i32,
                        h: 1,
                        w: 1,
                        batch: n,
                        input_h: h,
                        input_w: w,
                        ..Push::default()
                    },
                    groups: [(n * HEADS) as usize * GRAM_SPLITS, 1, 1],
                    threads: [128, 1, 1],
                });
                b.ops.push(DispatchOp {
                    kernel: b.k("token_softmax_f16", "token_softmax_f32"),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [gram, -1, -1, v_sums],
                        weights: [blk.temperature as i32, 0, 0, 0],
                        output_offset: attn_mat,
                        output_channels: HEADS * 1024,
                        h: 1,
                        w: 1,
                        batch: n,
                        kernel_size: HEADS,
                        mixed: b.mixed,
                        ..Push::default()
                    },
                    groups: [(n * HEADS) as usize, 1, 1],
                    threads: [64, 1, 1],
                });
                let quads = (n * h * w * (S / 4)) as usize;
                b.ops.push(DispatchOp {
                    kernel: b.k("token_apply_f16", "token_apply_f32"),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [v, attn_mat, -1, -1],
                        channels: [S, 0, 0, 0],
                        output_offset: a,
                        output_channels: S,
                        h,
                        w,
                        batch: n,
                        mixed: b.mixed,
                        ..Push::default()
                    },
                    groups: [quads.div_ceil(64), 1, 1],
                    threads: [64, 1, 1],
                });
                b.push_channel_map(v_sums, cmap, h, w, blk.channel_map, 1);
                (branch, a)
            };

            b.ops.push(DispatchOp {
                kernel: b.k("dat2_interact_f16", "dat2_interact_f32"),
                mode: OpMode::Standard,
                push: Push {
                    offsets: [in0, in1, cmap, -1],
                    channels: [S, S, 0, 0],
                    weights: [blk.spatial_map[0] as i32, blk.spatial_map[1] as i32, 0, 0],
                    output_offset: norm_buf,
                    output_channels: S,
                    h,
                    w,
                    batch: n,
                    mixed: b.mixed,
                    ..Push::default()
                },
                groups: [tokens.div_ceil(4), 1, 1],
                threads: [128, 1, 1],
            });
            // Fuse scaled residual add into proj when direct GEMM is selected and bi > 0
            // (bi == 0 preserves `shortcut` in `block_out != bx`!).
            if bi > 0 && b.can_fuse_gemm(h, w, S, S) {
                b.push_conv_fused(norm_buf, S, bx, S, h, w, 1, blk.proj, 3, inv_res);
            } else {
                b.push_conv(norm_buf, S, q, S, h, w, 1, blk.proj);
                b.push_add_scaled(q, inv_res, bx, block_out, h, w);
            }
            bx = block_out;

            // FFN (fuse GELU into fc1, dat2_gate into dw, and scaled residual add into fc2)
            b.push_norm(bx, norm_buf, h, w, p.identity, RESIDUAL_EPSILON);
            if !b.push_conv_fused(norm_buf, S, fc1_a, S, h, w, 1, blk.fc1[0], 2, 0.0) {
                b.push_gelu(fc1_a, h, w);
            }
            if !b.push_conv_fused(norm_buf, S, fc1_b, S, h, w, 1, blk.fc1[1], 2, 0.0) {
                b.push_gelu(fc1_b, h, w);
            }
            b.push_norm(fc1_b, norm_buf, h, w, blk.norm, EPSILON);
            b.push_dw(norm_buf, fc1_a, fc1_b, h, w, blk.gate, false);
            if b.can_fuse_gemm(h, w, S, S) {
                b.push_conv_fused(fc1_b, S, bx, S, h, w, 1, blk.fc2, 3, inv_res);
            } else {
                b.push_conv(fc1_b, S, q, S, h, w, 1, blk.fc2);
                b.push_add_scaled(q, inv_res, bx, bx, h, w);
            }
        }
        b.push_conv(bx, S, norm_buf, S, h, w, 3, *gconv);
        b.push_add_scaled(norm_buf, 1.0, shortcut, shortcut, h, w);
    }

    // Final norm + after conv + global residual (`first_buf`)
    b.push_norm(shortcut, norm_buf, h, w, p.last_norm, RESIDUAL_EPSILON);
    b.push_conv(norm_buf, S, x, S, h, w, 3, p.after);
    b.push_add_scaled(x, 1.0, first_buf, first_buf, h, w);

    // Upsampler (`first_buf` -> `before_up` -> leaky -> up0 -> shuf -> up1 -> shuf -> last -> unpack)
    b.push_conv(first_buf, S, up_after, 64, h, w, 3, p.before_up);
    let lk_quads = (n * h * w * 16) as usize;
    b.ops.push(DispatchOp {
        kernel: b.k("token_leaky_f16", "token_leaky_f32"),
        mode: OpMode::Standard,
        push: Push {
            offsets: [up_after, -1, -1, -1],
            channels: [64, 0, 0, 0],
            output_offset: up_after,
            output_channels: 64,
            h,
            w,
            batch: n,
            scratch: 0.01f32.to_bits() as i32,
            mixed: b.mixed,
            ..Push::default()
        },
        groups: [lk_quads.div_ceil(64), 1, 1],
        threads: [64, 1, 1],
    });
    b.push_conv(up_after, 64, up_buf0, 256, h, w, 3, p.up[0]);
    b.push_shuffle(up_buf0, up_buf1, 64, h, w);
    b.push_conv(up_buf1, 64, up_big0, 256, 2 * h, 2 * w, 3, p.up[1]);
    b.push_shuffle(up_big0, up_big1, 64, 2 * h, 2 * w);
    b.push_conv(up_big1, 64, up_last, 8, 4 * h, 4 * w, 3, p.last);

    let out_px = (n * 3 * 4 * h * 4 * w) as usize;
    b.ops.push(DispatchOp {
        kernel: b.k("token_unpack_f16", "token_unpack_f32"),
        mode: OpMode::RgbOut,
        push: Push {
            offsets: [up_last, -1, -1, -1],
            channels: [8, 0, 0, 0],
            weights: [p.mean as i32, 0, 0, 0],
            output_offset: 0,
            output_channels: 3,
            h: 4 * h,
            w: 4 * w,
            batch: n,
            input_h: 4 * h,
            input_w: 4 * w,
            kernel_size: 1,
            ..Push::default()
        },
        groups: [out_px.div_ceil(64), 1, 1],
        threads: [64, 1, 1],
    });

    let elem = precision.element_bytes();
    Ok(CompiledGraph {
        n,
        h,
        w,
        ops: b.ops,
        arena_bytes: b.arena_elems.max(16) * elem,
        fp32_bytes: b.fp32_elems.max(16) * 4,
    })
}

pub(in crate::kernels) struct MetalDat2Session {
    context: MetalContext,
    tiler: MetalTiler,
    weights: PackedWeights,
    weights_buf: Buffer,
    precision: MetalPrecision,
    use_tensor_ops: bool,
    active: Option<CompiledGraph>,
    active_pipelines: Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    arena: Option<Buffer>,
    fp32_arena: Option<Buffer>,
    io_buf: Option<Buffer>,
    setup_ms: f64,
}

impl MetalDat2Session {
    fn ensure_compiled(&mut self, shape: Dat2Shape) -> Result<()> {
        if self
            .active
            .as_ref()
            .is_some_and(|g| g.n == shape.n && g.h == shape.h && g.w == shape.w)
        {
            return Ok(());
        }
        let start = Instant::now();
        let graph = build_graph(&self.weights, self.precision, self.use_tensor_ops, shape)?;
        let mut pipes = Vec::with_capacity(graph.ops.len());
        for op in &graph.ops {
            pipes.push(Retained::from(self.context.pipeline(op.kernel)?));
        }
        ensure_private_buffer(&self.context, &mut self.arena, graph.arena_bytes)?;
        ensure_private_buffer(&self.context, &mut self.fp32_arena, graph.fp32_bytes)?;
        self.active = Some(graph);
        self.active_pipelines = pipes;
        self.setup_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_graph(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        graph: &CompiledGraph,
        pipes: &[Retained<ProtocolObject<dyn MTLComputePipelineState>>],
        arena: &Buffer,
        fp32_arena: &Buffer,
        io_buf: &Buffer,
        out_byte_offset: u64,
    ) {
        let out_elem_off = (out_byte_offset / 4) as i32;
        for (op, pipe) in graph.ops.iter().zip(pipes) {
            let mut push = op.push;
            match op.mode {
                OpMode::Standard => unsafe {
                    MetalContext::dispatch_with_bytes(
                        enc,
                        pipe,
                        &[
                            arena.raw(),
                            self.weights_buf.raw(),
                            io_buf.raw(),
                            fp32_arena.raw(),
                        ],
                        &push,
                        op.groups,
                        op.threads,
                    );
                },
                OpMode::RgbOut => {
                    push.output_offset = out_elem_off;
                    unsafe {
                        MetalContext::dispatch_with_bytes(
                            enc,
                            pipe,
                            &[
                                arena.raw(),
                                self.weights_buf.raw(),
                                io_buf.raw(),
                                io_buf.raw(),
                            ],
                            &push,
                            op.groups,
                            op.threads,
                        );
                    }
                }
            }
        }
    }
}

impl KernelSession for MetalDat2Session {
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
        IoDesc {
            input: TensorDesc {
                name: "input",
                shape: Shape {
                    rank: 4,
                    dimensions: [0, 3, 0, 0],
                },
                dtype: Dtype::Float32,
                bytes: 0,
            },
            output: TensorDesc {
                name: "output",
                shape: Shape {
                    rank: 4,
                    dimensions: [0, 3, 0, 0],
                },
                dtype: Dtype::Float32,
                bytes: 0,
            },
        }
    }

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        let s = Dat2Shape::from_shape(shape)?;
        let [n, _, h, w] = shape.dimensions;
        let mut io = self.tensors();
        io.input.shape = shape;
        io.input.bytes = (s.tokens() * 3 * 4) as u64;
        io.output.shape = Shape::nchw(n, 3, h * 4, w * 4);
        io.output.bytes = (s.tokens() * 16 * 3 * 4) as u64;
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let s = Dat2Shape::from_shape(shape)?;
        let graph = build_graph(&self.weights, self.precision, self.use_tensor_ops, s)?;
        let in_b = s.tokens() * 3 * 4;
        let out_b = in_b * 16;
        let vram = self.context.vram_info();
        Ok(MemoryInfo {
            buffer_bytes: [
                self.weights_buf.len() as u64,
                (graph.arena_bytes + graph.fp32_bytes) as u64,
                0,
                (in_b + out_b) as u64,
            ],
            device_free: vram.free_bytes,
            device_total: vram.total_bytes,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        let s = Dat2Shape::from_shape(shape)?;
        self.ensure_compiled(s)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let s = Dat2Shape::from_shape(shape)?;
        self.ensure_compiled(s)?;
        let in_bytes = s.tokens() * 3 * 4;
        let out_bytes = in_bytes * 16;
        let out_off = in_bytes.next_multiple_of(256);
        ensure_buffer(&self.context, &mut self.io_buf, out_off + out_bytes)?;
        self.io_buf.as_mut().expect("allocated above").contents_mut()[..in_bytes]
            .copy_from_slice(&input[..in_bytes]);
        let io = self.io_buf.as_ref().expect("allocated above");
        let graph = self.active.as_ref().expect("compiled above");
        let arena = self.arena.as_ref().expect("allocated above");
        let fp32 = self.fp32_arena.as_ref().expect("allocated above");
        self.context.submit_and_wait(|cmd| {
            let enc = cmd
                .computeCommandEncoder()
                .ok_or_else(|| MetalError::Runtime("Failed to create compute encoder".into()))?;
            self.dispatch_graph(
                &enc,
                graph,
                &self.active_pipelines,
                arena,
                fp32,
                io,
                out_off as u64,
            );
            enc.endEncoding();
            Ok(())
        })?;
        output[..out_bytes].copy_from_slice(&io.contents()[out_off..out_off + out_bytes]);
        Ok(())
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
        let mut graphs = Vec::with_capacity(plan.plan.groups.len());
        let mut graph_pipes = Vec::with_capacity(plan.plan.groups.len());
        let mut batches = Vec::with_capacity(plan.plan.groups.len());
        let mut io_bufs = Vec::with_capacity(plan.plan.groups.len());
        let mut max_arena = 0usize;
        let mut max_fp32 = 16usize;

        for group in &plan.plan.groups {
            if batches.iter().any(|b: &MetalModelBatch| b.shape == group.shape) {
                continue;
            }
            let s = Dat2Shape::from_shape(group.shape)?;
            let graph = build_graph(&self.weights, self.precision, self.use_tensor_ops, s)?;
            let mut pipes = Vec::with_capacity(graph.ops.len());
            for op in &graph.ops {
                pipes.push(Retained::from(self.context.pipeline(op.kernel)?));
            }
            let in_bytes = s.tokens() * 3 * 4;
            let out_bytes = in_bytes * 16;
            let out_off = in_bytes.next_multiple_of(256);
            let io_buf = self.context.new_private_buffer(out_off + out_bytes)?;
            max_arena = max_arena.max(graph.arena_bytes);
            max_fp32 = max_fp32.max(graph.fp32_bytes);
            batches.push(MetalModelBatch {
                shape: group.shape,
                input_offset: 0,
                output_offset: out_off as u64,
                tile_h: s.h,
                tile_w: s.w,
            });
            io_bufs.push(io_buf);
            graphs.push(graph);
            graph_pipes.push(pipes);
        }

        ensure_private_buffer(&self.context, &mut self.arena, max_arena)?;
        ensure_private_buffer(&self.context, &mut self.fp32_arena, max_fp32)?;
        let arena = self.arena.as_ref().expect("allocated above");
        let fp32 = self.fp32_arena.as_ref().expect("allocated above");
        let weights_buf = &self.weights_buf;
        let io_refs: Vec<&Buffer> = io_bufs.iter().collect();
        let profile = std::env::var_os("PGRT_METAL_PROFILE").is_some_and(|v| v == "1");
        let mut profiled = false;

        self.tiler.run(
            &mut self.context,
            &plan,
            &batches,
            &io_refs,
            page.input,
            page.output,
            |ctx, _cmd, enc, model_idx| {
                let batch = &batches[model_idx];
                let out_elem_off = (batch.output_offset / 4) as i32;
                if profile && !profiled && model_idx == 0 {
                    profiled = true;
                    let mut by_key: std::collections::BTreeMap<String, (usize, f64)> =
                        std::collections::BTreeMap::new();
                    let mut total_ms = 0.0;
                    for (op, pipe) in graphs[model_idx].ops.iter().zip(&graph_pipes[model_idx]) {
                        let mut push = op.push;
                        let ms = ctx.submit_and_time(|pcmd| {
                            let penc = pcmd.computeCommandEncoder().ok_or_else(|| {
                                MetalError::Runtime("Failed to create compute encoder".into())
                            })?;
                            match op.mode {
                                OpMode::Standard => unsafe {
                                    MetalContext::dispatch_with_bytes(
                                        &penc,
                                        pipe,
                                        &[
                                            arena.raw(),
                                            weights_buf.raw(),
                                            io_bufs[model_idx].raw(),
                                            fp32.raw(),
                                        ],
                                        &push,
                                        op.groups,
                                        op.threads,
                                    );
                                },
                                OpMode::RgbOut => {
                                    push.output_offset = out_elem_off;
                                    unsafe {
                                        MetalContext::dispatch_with_bytes(
                                            &penc,
                                            pipe,
                                            &[
                                                arena.raw(),
                                                weights_buf.raw(),
                                                io_bufs[model_idx].raw(),
                                                io_bufs[model_idx].raw(),
                                            ],
                                            &push,
                                            op.groups,
                                            op.threads,
                                        );
                                    }
                                }
                            }
                            penc.endEncoding();
                            Ok(())
                        })?;
                        total_ms += ms;
                        let key = if op.kernel.contains("gemm") || op.kernel.contains("winograd") {
                            format!(
                                "{} k{} {}->{} ({}x{})",
                                op.kernel,
                                op.push.kernel_size,
                                op.push.channels[0],
                                op.push.output_channels,
                                op.push.w,
                                op.push.h
                            )
                        } else {
                            op.kernel.to_string()
                        };
                        let entry = by_key.entry(key).or_insert((0, 0.0));
                        entry.0 += 1;
                        entry.1 += ms;
                    }
                    let mut rows: Vec<_> = by_key.into_iter().collect();
                    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
                    eprintln!(
                        "[dat2 profile {}x{} {:?}] tile total={:.2} ms",
                        batch.tile_w, batch.tile_h, self.precision, total_ms
                    );
                    for (k, (cnt, ms)) in rows.into_iter().take(16) {
                        eprintln!(
                            "  {k:<48} x{cnt:>2}  {ms:>7.2} ms  ({:>5.1}%)",
                            ms / total_ms.max(1e-6) * 100.0
                        );
                    }
                }
                for (op, pipe) in graphs[model_idx].ops.iter().zip(&graph_pipes[model_idx]) {
                    let mut push = op.push;
                    match op.mode {
                        OpMode::Standard => unsafe {
                            MetalContext::dispatch_with_bytes(
                                enc,
                                pipe,
                                &[
                                    arena.raw(),
                                    weights_buf.raw(),
                                    io_bufs[model_idx].raw(),
                                    fp32.raw(),
                                ],
                                &push,
                                op.groups,
                                op.threads,
                            );
                        },
                        OpMode::RgbOut => {
                            push.output_offset = out_elem_off;
                            unsafe {
                                MetalContext::dispatch_with_bytes(
                                    enc,
                                    pipe,
                                    &[
                                        arena.raw(),
                                        weights_buf.raw(),
                                        io_bufs[model_idx].raw(),
                                        io_bufs[model_idx].raw(),
                                    ],
                                    &push,
                                    op.groups,
                                    op.threads,
                                );
                            }
                        }
                    }
                }
                Ok(())
            },
        )
    }

    #[cfg(feature = "cuda")]
    fn enqueue_device(
        &mut self,
        _: Shape,
        _: u64,
        _: u64,
        _: pemulih_gambar_cuda::sys::cuda::CUstream,
    ) -> Result<()> {
        Err(InferError::Unimplemented(
            "CUDA device pointers on a Metal session; use host input",
        ))
    }

    fn session_info(&self) -> SessionInfo {
        SessionInfo {
            cache_status: CacheStatus::Disabled,
            prepared_input: self
                .active
                .as_ref()
                .map(|g| Shape::nchw(g.n as u32, 3, g.h as u32, g.w as u32)),
            buffer_bytes: [
                self.weights_buf.len() as u64,
                self.arena.as_ref().map_or(0, |b| b.len() as u64)
                    + self.fp32_arena.as_ref().map_or(0, |b| b.len() as u64),
                0,
                self.io_buf.as_ref().map_or(0, |b| b.len() as u64),
            ],
            startup_device_used_bytes: [self.context.current_allocated_size(), 0, 0, 0],
            model_load_ms: 0.0,
            shape_setup_ms: [self.setup_ms, 0.0, 0.0, 0.0],
        }
    }

    fn kernel_message(&self) -> String {
        format!(
            "{} (Metal, {:?}{}, Apple{:?}, Metal4={})",
            self.context.info.device_name,
            self.precision,
            if self.use_tensor_ops {
                ", tensor_ops=1"
            } else {
                ""
            },
            self.context.info.apple_family,
            self.context.info.supports_metal4
        )
    }
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    let invalid = |text: &str| Err(InferError::InvalidArgument(text.into()));
    if package.schema != ModelFamily::DAT2.expected_schema() {
        return invalid("Unsupported DAT2 model payload version");
    }
    let net = NetworkLayout::build(false)?;
    let data = package.section(3);
    if !package.section(2).is_empty() || package.section(4).len() != 32 || data.len() != net.bytes {
        return invalid("Invalid DAT2 metadata or weight layout");
    }
    let use_tensor_ops = parse_tensor_ops(options)?;
    let precision = MetalPrecision::from_precision(options.precision);
    let weights = pack_weights(data, &net, precision)?;
    let context = MetalContext::open(options.device_id)?;
    check_tensor_ops(&context, use_tensor_ops)?;
    let weights_buf = context.new_private_buffer_with_data(&weights.bytes)?;
    Ok(Box::new(MetalDat2Session {
        context,
        tiler: MetalTiler::default(),
        weights,
        weights_buf,
        precision,
        use_tensor_ops,
        active: None,
        active_pipelines: Vec::new(),
        arena: None,
        fp32_arena: None,
        io_buf: None,
        setup_ms: 0.0,
    }))
}
