//! Native Metal runtime for FDAT (FP32, Mixed, and FP16, plus opt-in Metal 4 MPP).
//!
//! Uses `shaders/common/token_ops.metal` for pack/unpack/shuffle/GELU/LayerNorm/depthwise/
//! row_sum/channel_map/gram/softmax/apply/interact/window_attn, reuses `gaterv3_gemm_direct_*`
//! for 1x1 convs and `moesr_winograd_*` for 3x3 convs (including folded transposed `up0`/`up1`).

use std::time::Instant;

use half::f16;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::schema::{FDAT_HEAD_DIM, FDAT_WINDOW, FdatLayoutSpec};
use pemulih_gambar_common::{
    ModelFamily, ModelInfo, ModelPackage, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_metal::{
    Buffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLComputePipelineState, MetalContext, MetalError, ProtocolObject, Retained,
};

use super::{FdatShape, SUPPORTED_HEADS, minimum_size};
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

const EPSILON: f32 = 1e-5;
const GRAM_SPLITS: usize = 128;
const GRAM_PARTIAL: usize = 1088;

#[inline]
const fn slot(channel: usize) -> usize {
    let hd = FDAT_HEAD_DIM as usize;
    (channel / hd) * 32 + (channel % hd)
}

#[inline]
const fn same(i: usize) -> usize {
    i
}

type Lanes = (usize, fn(usize) -> usize);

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
    narrow(start, "FDAT Metal FP32 weight offset")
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
    narrow(start, "FDAT Metal conv weight offset")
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
    narrow(start, "FDAT Metal bias offset")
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

/// The 4x4 tap of a transposed conv that output `phase` (0..4) applies at 3x3 position `tap`.
fn transposed_tap(phase: usize, tap: usize) -> Option<usize> {
    let row = (phase / 2 + 3).checked_sub(2 * (tap / 3))?;
    let col = (phase % 2 + 3).checked_sub(2 * (tap % 3))?;
    (row < 4 && col < 4).then_some(row * 4 + col)
}

#[derive(Clone, Copy)]
struct ConvW {
    w: usize,
    wino: Option<i32>,
    b: Option<usize>,
}

struct BlockW {
    spatial: bool,
    norm1: [usize; 2],
    qkv: [ConvW; 3],
    table: usize,
    proj: ConvW,
    branch: usize,
    gate: [usize; 2],
    norm2: [usize; 2],
    fc1: ConvW,
    smix: usize,
    fc2: ConvW,
}

struct PackedWeights {
    spec: FdatLayoutSpec,
    slots: usize,
    cin_pad: usize,
    first: ConvW,
    groups: Vec<(Vec<BlockW>, ConvW)>,
    after: ConvW,
    up0: ConvW,
    up1: ConvW,
    last: ConvW,
    bytes: Vec<u8>,
}

struct Source<'a> {
    data: &'a [u8],
    at: usize,
    out: Vec<u8>,
    precision: MetalPrecision,
    slots: usize,
}

impl Source<'_> {
    fn next(&mut self, count: usize) -> Vec<f32> {
        let start = self.at.next_multiple_of(256);
        self.at = start + count * 4;
        read_f32(self.data, start, count)
    }

    fn place(&mut self, [rows, taps, cols]: [usize; 3], to: Lanes, from: Lanes) -> Vec<f32> {
        let mut out = vec![0.0; to.0 * taps * from.0];
        let src = self.next(rows * taps * cols);
        for (i, val) in src.into_iter().enumerate() {
            let (row, tap, col) = (i / (taps * cols), i / cols % taps, i % cols);
            out[((to.1)(row) * taps + tap) * from.0 + (from.1)(col)] = val;
        }
        out
    }

    fn vector(&mut self, count: usize, lanes: Lanes) -> Vec<f32> {
        self.place([1, 1, count], (1, same), lanes)
    }

    fn depthwise(&mut self, channels: usize, lanes: Lanes) -> Vec<f32> {
        let mut out = vec![0.0; 9 * lanes.0];
        for (i, val) in self.next(channels * 9).into_iter().enumerate() {
            out[(i % 9) * lanes.0 + (lanes.1)(i / 9)] = val;
        }
        out
    }

    fn conv_1x1(&mut self, weight: &[f32], bias: Option<&[f32]>) -> Result<ConvW> {
        let w = push_conv_weights(&mut self.out, weight, self.precision)?;
        let b = match bias {
            Some(bv) => Some(push_bias(&mut self.out, bv, self.precision)?),
            None => None,
        };
        Ok(ConvW { w, wino: None, b })
    }

    fn conv_3x3(
        &mut self,
        ohwi: &[f32],
        cin: usize,
        cout: usize,
        bias: Option<&[f32]>,
        try_wino: bool,
    ) -> Result<ConvW> {
        let wino = if try_wino {
            push_wino_3x3(&mut self.out, ohwi, cin, cout, self.precision)?
        } else {
            None
        };
        let w = if wino.is_none() {
            push_conv_weights(&mut self.out, ohwi, self.precision)?
        } else {
            0
        };
        let b = match bias {
            Some(bv) => Some(push_bias(&mut self.out, bv, self.precision)?),
            None => None,
        };
        Ok(ConvW { w, wino, b })
    }

    fn transposed(&mut self, [cin, cout]: [usize; 2], lanes: Lanes) -> Result<ConvW> {
        let s = self.slots;
        let src = self.next(cin * cout * 16);
        let bias = self.vector(cout, lanes);
        let mut weight = vec![0.0; 4 * lanes.0 * 9 * s];
        for (phase, tap) in (0..36usize).map(|i| (i / 9, i % 9)) {
            let Some(from) = transposed_tap(phase, tap) else {
                continue;
            };
            for (c, i) in (0..cout * cin).map(|at| (at / cin, at % cin)) {
                weight[(((lanes.1)(c) * 4 + phase) * 9 + tap) * s + slot(i)] =
                    src[(i * cout + c) * 16 + from];
            }
        }
        let bias_out: Vec<f32> = (0..4 * lanes.0).map(|o| bias[o / 4]).collect();
        self.conv_3x3(&weight, s, 4 * lanes.0, Some(&bias_out), true)
    }

    fn block(&mut self, spec: &FdatLayoutSpec, spatial: bool) -> Result<BlockW> {
        let [d, heads, ffn, aim] =
            [spec.embed_dim, spec.heads, spec.ffn_dim, spec.aim_dim].map(|v| v as usize);
        let s = self.slots;
        let (tokens, hidden): (Lanes, Lanes) = ((s, slot), (2 * s, same));
        let n1g = self.vector(d, tokens);
        let n1b = self.vector(d, tokens);
        let norm1 = [
            push_f32_slice(&mut self.out, &n1g)?,
            push_f32_slice(&mut self.out, &n1b)?,
        ];
        let qkv_raw = self.place([3 * d, 1, d], (3 * s, slot), tokens);
        let qkv = [
            self.conv_1x1(&qkv_raw[0..s * s], None)?,
            self.conv_1x1(&qkv_raw[s * s..2 * s * s], None)?,
            self.conv_1x1(&qkv_raw[2 * s * s..3 * s * s], None)?,
        ];
        let win = (FDAT_WINDOW * FDAT_WINDOW) as usize;
        let tlen = heads * if spatial { win * win } else { 1 };
        let table_v = self.vector(tlen, (tlen, same));
        let table = push_f32_slice(&mut self.out, &table_v)?;
        let proj_w = self.place([d, 1, d], tokens, tokens);
        let proj_b = self.vector(d, tokens);
        let proj = self.conv_1x1(&proj_w, Some(&proj_b))?;
        let branch_v = self.depthwise(d, tokens);
        let branch = push_f32_slice(&mut self.out, &branch_v)?;
        let gate = if spatial {
            let aim_lanes: Lanes = (aim.next_multiple_of(4), same);
            let w1 = self.place([aim, 1, d], (aim, same), tokens);
            let w2 = self.place([d, 1, aim], tokens, aim_lanes);
            [
                push_f32_slice(&mut self.out, &w1)?,
                push_f32_slice(&mut self.out, &w2)?,
            ]
        } else {
            let g = self.vector(d, tokens);
            [push_f32_slice(&mut self.out, &g)?, 0]
        };
        let n2g = self.vector(d, tokens);
        let n2b = self.vector(d, tokens);
        let norm2 = [
            push_f32_slice(&mut self.out, &n2g)?,
            push_f32_slice(&mut self.out, &n2b)?,
        ];
        let fc1_w = self.place([ffn, 1, d], hidden, tokens);
        let fc1 = self.conv_1x1(&fc1_w, None)?;
        let smix_v = self.depthwise(ffn, hidden);
        let smix = push_f32_slice(&mut self.out, &smix_v)?;
        let fc2_w = self.place([d, 1, ffn], tokens, hidden);
        let fc2 = self.conv_1x1(&fc2_w, None)?;
        Ok(BlockW {
            spatial,
            norm1,
            qkv,
            table,
            proj,
            branch,
            gate,
            norm2,
            fc1,
            smix,
            fc2,
        })
    }
}

fn pack_weights(
    data: &[u8],
    spec: &FdatLayoutSpec,
    precision: MetalPrecision,
) -> Result<PackedWeights> {
    let d = spec.embed_dim as usize;
    let slots = 32 * spec.heads as usize;
    let cin = (3 * spec.unshuffle * spec.unshuffle) as usize;
    let cin_pad = cin.next_multiple_of(4);
    let mut src = Source {
        data,
        at: 0,
        out: Vec::new(),
        precision,
        slots,
    };
    let rgb: Lanes = (4, same);
    let fw = src.place([d, 9, cin], (slots, slot), (cin_pad, same));
    let fb = src.vector(d, (slots, slot));
    let first = src.conv_3x3(&fw, cin_pad, slots, Some(&fb), false)?;

    let mut groups = Vec::with_capacity(spec.groups as usize);
    for _ in 0..spec.groups {
        let mut blocks = Vec::with_capacity(spec.depth as usize);
        for i in 0..spec.depth {
            blocks.push(src.block(spec, i % 2 == 0)?);
        }
        let gw = src.place([d, 9, d], (slots, slot), (slots, slot));
        let gc = src.conv_3x3(&gw, slots, slots, None, true)?;
        groups.push((blocks, gc));
    }
    let aw = src.place([d, 9, d], (slots, slot), (slots, slot));
    let after = src.conv_3x3(&aw, slots, slots, None, true)?;
    let up0 = src.transposed([d, d], (slots, slot))?;
    let up1 = src.transposed([d, 3], rgb)?;
    let lw = src.place([3, 9, 3], rgb, rgb);
    let lb = src.vector(3, rgb);
    let last = src.conv_3x3(&lw, 4, 4, Some(&lb), false)?;

    Ok(PackedWeights {
        spec: *spec,
        slots,
        cin_pad,
        first,
        groups,
        after,
        up0,
        up1,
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
        narrow(off, "FDAT Metal arena offset")
    }

    fn alloc_f32(&mut self, count: usize) -> Result<i32> {
        let off = self.fp32_elems;
        self.fp32_elems += count.next_multiple_of(16);
        narrow(off, "FDAT Metal FP32 offset")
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
        (!self.use_tensor_ops || is_f32)
            && (cin as usize).is_multiple_of(8)
            && (cout as usize).is_multiple_of(128)
            && m.is_multiple_of(64)
            || {
                let bm = if is_f32 { 64 } else { 128 };
                (!self.use_tensor_ops || is_f32)
                    && (cin as usize).is_multiple_of(8)
                    && (((cout as usize).is_multiple_of(64) && m.is_multiple_of(64))
                        || ((cout as usize).is_multiple_of(32) && m.is_multiple_of(bm)))
            }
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
            && !is_f32
            && (cout as usize).is_multiple_of(128)
            && m.is_multiple_of(64)
            && (cin as usize).is_multiple_of(8)
        {
            let (k, th) = match (self.precision, self.use_tensor_ops) {
                (MetalPrecision::Mixed, true) => ("gaterv3_mpp_gemm_64x128_mixed", 128),
                (MetalPrecision::Fp16, true) => ("gaterv3_mpp_gemm_64x128_f16", 128),
                (MetalPrecision::Mixed, false) => ("gaterv3_gemm_direct_n128_mixed", 256),
                (MetalPrecision::Fp16, false) => ("gaterv3_gemm_direct_n128_f16", 256),
                (MetalPrecision::Fp32, _) => unreachable!(),
            };
            (
                k,
                cw.w as i32,
                [((cout as usize) / 128) * (m / 64), 1, 1],
                [th, 1, 1],
                !self.use_tensor_ops,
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

    fn push_norm(&mut self, x_off: i32, out_off: i32, c: i32, h: i32, w: i32, nw: [usize; 2]) {
        let tokens = (self.n * h * w) as usize;
        self.ops.push(DispatchOp {
            kernel: self.k("token_norm_f16", "token_norm_f32"),
            mode: OpMode::Standard,
            push: Push {
                offsets: [x_off, -1, -1, -1],
                channels: [c, 0, 0, 0],
                weights: [nw[0] as i32, nw[1] as i32, 0, 0],
                output_offset: out_off,
                output_channels: c,
                h,
                w,
                batch: self.n,
                scratch: EPSILON.to_bits() as i32,
                mixed: self.mixed,
                ..Push::default()
            },
            groups: [tokens.div_ceil(4), 1, 1],
            threads: [128, 1, 1],
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn push_dw(&mut self, x_off: i32, out_off: i32, c: i32, h: i32, w: i32, dw: usize, gelu: bool) {
        let qt = if self.precision == MetalPrecision::Fp32 { 4 } else { 8 };
        let q_groups = ((c / 4) / qt) as usize;
        self.ops.push(DispatchOp {
            kernel: self.k("token_depthwise_f16", "token_depthwise_f32"),
            mode: OpMode::Standard,
            push: Push {
                offsets: [x_off, -1, -1, -1],
                channels: [c, 0, 0, 0],
                weights: [dw as i32, -1, 0, 0],
                output_offset: out_off,
                output_channels: c,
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

    fn push_add(&mut self, a: i32, b: i32, out: i32, c: i32, h: i32, w: i32) {
        let quads = (self.n * h * w * (c / 4)) as usize;
        self.ops.push(DispatchOp {
            kernel: self.k("token_add_scaled_f16", "token_add_scaled_f32"),
            mode: OpMode::Standard,
            push: Push {
                offsets: [a, b, -1, -1],
                channels: [c, c, 0, 0],
                output_offset: out,
                output_channels: c,
                h,
                w,
                batch: self.n,
                scratch: 1.0f32.to_bits() as i32,
                mixed: self.mixed,
                ..Push::default()
            },
            groups: [quads.div_ceil(64), 1, 1],
            threads: [64, 1, 1],
        });
    }

    fn push_gelu(&mut self, x: i32, c: i32, h: i32, w: i32) {
        let quads = (self.n * h * w * (c / 4)) as usize;
        self.ops.push(DispatchOp {
            kernel: self.k("token_gelu_f16", "token_gelu_f32"),
            mode: OpMode::Standard,
            push: Push {
                offsets: [x, -1, -1, -1],
                channels: [c, 0, 0, 0],
                output_offset: x,
                output_channels: c,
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
}

fn build_graph(
    p: &PackedWeights,
    precision: MetalPrecision,
    use_tensor_ops: bool,
    shape: FdatShape,
) -> Result<CompiledGraph> {
    let FdatShape { n, h, w, fh, fw } = shape;
    let s = p.slots as i32;
    let heads = p.spec.heads as i32;
    let tokens = (n as usize) * (fh as usize) * (fw as usize);
    let plane = tokens * p.slots;
    let scale = p.spec.scale as i32;

    let mut b = Builder {
        precision,
        use_tensor_ops,
        n,
        mixed: precision.mixed_flag(),
        arena_elems: 0,
        fp32_elems: 0,
        ops: Vec::new(),
    };

    let in_packed = b.alloc(tokens * p.cin_pad)?;
    let x = b.alloc(plane)?;
    let first_buf = b.alloc(plane)?;
    let shortcut = b.alloc(plane)?;
    let norm_buf = b.alloc(plane)?;
    let q = b.alloc(plane)?;
    let k = b.alloc(plane)?;
    let v = b.alloc(plane)?;
    let side = b.alloc(plane)?;
    let a = b.alloc(plane)?;
    let attn_mat = b.alloc((n as usize) * (heads as usize) * 1024)?;
    let hidden = b.alloc(2 * plane)?;
    let hidden2 = b.alloc(2 * plane)?;

    // Reuse dead trunk buffers past `x` for upsampler stages (`first_buf` is dead after `after`).
    let up_base = b.arena_elems.max(first_buf as usize);
    let up0_out = first_buf;
    let up_need = 4 * plane;
    let up_end = (first_buf as usize) + up_need.next_multiple_of(16);
    let up1_raw_off = up_end;
    let up1_need = 4 * tokens * 16;
    let up1_shuf_off = up1_raw_off + up1_need.next_multiple_of(16);
    let rgb_need = 16 * tokens * 4;
    let up_last_off = up1_shuf_off + rgb_need.next_multiple_of(16);
    let up_total_end = up_last_off + rgb_need.next_multiple_of(16);
    b.arena_elems = up_base.max(up_total_end);
    let up1_raw = narrow(up1_raw_off, "FDAT up1_raw")?;
    let up1_shuf = narrow(up1_shuf_off, "FDAT up1_shuf")?;
    let up_last = narrow(up_last_off, "FDAT up_last")?;
    let up0_shuf_buf = b.alloc(4 * plane)?;

    let row_sums = b.alloc_f32((n as usize) * (fh as usize) * p.slots)?;
    let cmap = b.alloc_f32((n as usize) * p.slots)?;
    let gram = b.alloc_f32((n as usize) * (heads as usize) * GRAM_SPLITS * GRAM_PARTIAL)?;

    // Pack RGB -> NHWC unshuffled input
    let pack_quads = (n * fh * fw * (p.cin_pad as i32 / 4)) as usize;
    b.ops.push(DispatchOp {
        kernel: b.k("token_pack_f16", "token_pack_f32"),
        mode: OpMode::Standard,
        push: Push {
            offsets: [0, -1, -1, -1],
            weights: [-1, -1, 0, 0],
            output_offset: in_packed,
            output_channels: p.cin_pad as i32,
            h: fh,
            w: fw,
            batch: n,
            input_h: h,
            input_w: w,
            kernel_size: p.spec.unshuffle as i32,
            mixed: b.mixed,
            ..Push::default()
        },
        groups: [pack_quads.div_ceil(64), 1, 1],
        threads: [64, 1, 1],
    });

    // First conv
    b.push_conv(in_packed, p.cin_pad as i32, first_buf, s, fh, fw, 3, p.first);
    let mut cur_in = first_buf;

    let win = FDAT_WINDOW as i32;
    let windows = ((fh + win - 1) / win) * ((fw + win - 1) / win);
    let aim = p.spec.aim_dim as i32;
    let aim_quads = (aim + 3) / 4;

    for (gi, (blocks, gconv)) in p.groups.iter().enumerate() {
        let group_res = if gi == 0 { first_buf } else { shortcut };
        // Copy group shortcut only if needed? First group keeps `first_buf` intact; subsequent groups
        // write their residual directly into `shortcut` (or toggle between `x` and `shortcut`).
        if gi > 0 {
            // `cur_in` is already in `shortcut`, save into `x` or vice versa:
            cur_in = group_res;
        }
        let mut bx = cur_in;
        for (bi, blk) in blocks.iter().enumerate() {
            // Keep `group_res` (`first_buf` or `shortcut`) untouched for the group tail residual.
            let block_out = if bi == 0 { x } else { bx };
            b.push_norm(bx, norm_buf, s, fh, fw, blk.norm1);
            b.push_conv(norm_buf, s, q, s, fh, fw, 1, blk.qkv[0]);
            b.push_conv(norm_buf, s, k, s, fh, fw, 1, blk.qkv[1]);
            b.push_conv(norm_buf, s, v, s, fh, fw, 1, blk.qkv[2]);
            b.push_dw(norm_buf, side, s, fh, fw, blk.branch, true);

            if blk.spatial {
                b.ops.push(DispatchOp {
                    kernel: b.k("fdat_window_attn_f16", "fdat_window_attn_f32"),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [q, k, v, -1],
                        channels: [s, s, s, 0],
                        weights: [blk.table as i32, 0, 0, 0],
                        output_offset: a,
                        output_channels: s,
                        h: fh,
                        w: fw,
                        batch: n,
                        mixed: b.mixed,
                        ..Push::default()
                    },
                    groups: [(n * windows * heads) as usize, 1, 1],
                    threads: [128, 1, 1],
                });
                b.push_conv(a, s, q, s, fh, fw, 1, blk.proj);
                let rs_quads = (n * fh * (s / 4)) as usize;
                b.ops.push(DispatchOp {
                    kernel: b.k("token_row_sum_f16", "token_row_sum_f32"),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [side, -1, -1, -1],
                        channels: [s, 0, 0, 0],
                        output_offset: row_sums,
                        output_channels: s,
                        h: fh,
                        w: 1,
                        batch: n,
                        input_h: fh,
                        input_w: fw,
                        ..Push::default()
                    },
                    groups: [rs_quads.div_ceil(64), 1, 1],
                    threads: [64, 1, 1],
                });
                b.ops.push(DispatchOp {
                    kernel: "token_channel_map",
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [row_sums, -1, -1, -1],
                        weights: [blk.gate[0] as i32, blk.gate[1] as i32, aim_quads, 0],
                        output_offset: cmap,
                        output_channels: s,
                        h: 1,
                        w: 1,
                        batch: n,
                        input_h: fh,
                        input_w: 1,
                        kernel_size: aim,
                        scratch: fh * fw,
                        ..Push::default()
                    },
                    groups: [n as usize, 1, 1],
                    threads: [64, 1, 1],
                });
                let quads = (n * fh * fw * (s / 4)) as usize;
                b.ops.push(DispatchOp {
                    kernel: b.k("token_interact_spatial_f16", "token_interact_spatial_f32"),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [bx, q, side, cmap],
                        channels: [s, s, s, 0],
                        output_offset: block_out,
                        output_channels: s,
                        h: fh,
                        w: fw,
                        batch: n,
                        mixed: b.mixed,
                        ..Push::default()
                    },
                    groups: [quads.div_ceil(64), 1, 1],
                    threads: [64, 1, 1],
                });
            } else {
                b.ops.push(DispatchOp {
                    kernel: b.k("token_gram_f16", "token_gram_f32"),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [q, k, -1, -1],
                        channels: [s, s, 0, 0],
                        output_offset: gram,
                        output_channels: (heads as usize * GRAM_SPLITS * GRAM_PARTIAL) as i32,
                        h: 1,
                        w: 1,
                        batch: n,
                        input_h: fh,
                        input_w: fw,
                        ..Push::default()
                    },
                    groups: [(n * heads) as usize * GRAM_SPLITS, 1, 1],
                    threads: [128, 1, 1],
                });
                b.ops.push(DispatchOp {
                    kernel: b.k("token_softmax_f16", "token_softmax_f32"),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [gram, -1, -1, -1],
                        weights: [blk.table as i32, 0, 0, 0],
                        output_offset: attn_mat,
                        output_channels: heads * 1024,
                        h: 1,
                        w: 1,
                        batch: n,
                        kernel_size: heads,
                        mixed: b.mixed,
                        ..Push::default()
                    },
                    groups: [(n * heads) as usize, 1, 1],
                    threads: [64, 1, 1],
                });
                let quads = (n * fh * fw * (s / 4)) as usize;
                b.ops.push(DispatchOp {
                    kernel: b.k("token_apply_f16", "token_apply_f32"),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [v, attn_mat, -1, -1],
                        channels: [s, 0, 0, 0],
                        output_offset: a,
                        output_channels: s,
                        h: fh,
                        w: fw,
                        batch: n,
                        mixed: b.mixed,
                        ..Push::default()
                    },
                    groups: [quads.div_ceil(64), 1, 1],
                    threads: [64, 1, 1],
                });
                b.push_conv(a, s, q, s, fh, fw, 1, blk.proj);
                let toks = (n * fh * fw) as usize;
                b.ops.push(DispatchOp {
                    kernel: b.k("token_interact_channel_f16", "token_interact_channel_f32"),
                    mode: OpMode::Standard,
                    push: Push {
                        offsets: [bx, q, side, -1],
                        channels: [s, s, s, 0],
                        weights: [blk.gate[0] as i32, 0, 0, 0],
                        output_offset: block_out,
                        output_channels: s,
                        h: fh,
                        w: fw,
                        batch: n,
                        mixed: b.mixed,
                        ..Push::default()
                    },
                    groups: [toks.div_ceil(4), 1, 1],
                    threads: [128, 1, 1],
                });
            }
            bx = block_out;

            // FFN (fuse GELU into fc1 and residual add into fc2 when direct GEMM is selected)
            b.push_norm(bx, norm_buf, s, fh, fw, blk.norm2);
            if !b.push_conv_fused(norm_buf, s, hidden, 2 * s, fh, fw, 1, blk.fc1, 2, 0.0) {
                b.push_gelu(hidden, 2 * s, fh, fw);
            }
            b.push_dw(hidden, hidden2, 2 * s, fh, fw, blk.smix, false);
            if b.can_fuse_gemm(fh, fw, 2 * s, s) {
                b.push_conv_fused(hidden2, 2 * s, bx, s, fh, fw, 1, blk.fc2, 3, 1.0);
            } else {
                b.push_conv(hidden2, 2 * s, norm_buf, s, fh, fw, 1, blk.fc2);
                b.push_add(norm_buf, bx, bx, s, fh, fw);
            }
        }
        // Group tail conv + residual into `shortcut`
        b.push_conv(bx, s, norm_buf, s, fh, fw, 3, *gconv);
        b.push_add(norm_buf, group_res, shortcut, s, fh, fw);
        cur_in = shortcut;
    }

    // After conv + residual with `first_buf` -> `x`
    b.push_conv(cur_in, s, norm_buf, s, fh, fw, 3, p.after);
    b.push_add(norm_buf, first_buf, x, s, fh, fw);

    b.push_conv(x, s, up0_out, 4 * s, fh, fw, 3, p.up0);
    b.push_shuffle(up0_out, up0_shuf_buf, s, fh, fw);
    b.push_gelu(up0_shuf_buf, s, 2 * fh, 2 * fw);
    b.push_conv(up0_shuf_buf, s, up1_raw, 16, 2 * fh, 2 * fw, 3, p.up1);
    b.push_shuffle(up1_raw, up1_shuf, 4, 2 * fh, 2 * fw);
    b.push_conv(up1_shuf, 4, up_last, 4, 4 * fh, 4 * fw, 3, p.last);

    let out_h = h * scale;
    let out_w = w * scale;
    let out_px = (n * 3 * out_h * out_w) as usize;
    b.ops.push(DispatchOp {
        kernel: b.k("token_unpack_f16", "token_unpack_f32"),
        mode: OpMode::RgbOut,
        push: Push {
            offsets: [up_last, -1, -1, -1],
            channels: [4, 0, 0, 0],
            weights: [-1, 0, 0, 0],
            output_offset: 0,
            output_channels: 3,
            h: out_h,
            w: out_w,
            batch: n,
            input_h: 4 * fh,
            input_w: 4 * fw,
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

pub(in crate::kernels) struct MetalFdatSession {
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

impl MetalFdatSession {
    fn ensure_compiled(&mut self, shape: FdatShape) -> Result<()> {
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

impl KernelSession for MetalFdatSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "fdat",
            scale: self.weights.spec.scale,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 1,
            minimum: minimum_size(&self.weights.spec) as i32,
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
        let s = FdatShape::from_shape(shape, &self.weights.spec)?;
        let scale = self.weights.spec.scale;
        let [n, _, h, w] = shape.dimensions;
        let mut io = self.tensors();
        io.input.shape = shape;
        io.input.bytes = (s.pixels() * 3 * 4) as u64;
        io.output.shape = Shape::nchw(n, 3, h * scale, w * scale);
        io.output.bytes = (s.pixels() * (scale as usize).pow(2) * 3 * 4) as u64;
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let s = FdatShape::from_shape(shape, &self.weights.spec)?;
        let graph = build_graph(&self.weights, self.precision, self.use_tensor_ops, s)?;
        let scale = self.weights.spec.scale as usize;
        let in_b = s.pixels() * 3 * 4;
        let out_b = in_b * scale * scale;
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
        let s = FdatShape::from_shape(shape, &self.weights.spec)?;
        self.ensure_compiled(s)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let s = FdatShape::from_shape(shape, &self.weights.spec)?;
        self.ensure_compiled(s)?;
        let scale = self.weights.spec.scale as usize;
        let in_bytes = s.pixels() * 3 * 4;
        let out_bytes = in_bytes * scale * scale;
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
        let scale = self.weights.spec.scale as usize;

        for group in &plan.plan.groups {
            if batches.iter().any(|b: &MetalModelBatch| b.shape == group.shape) {
                continue;
            }
            let s = FdatShape::from_shape(group.shape, &self.weights.spec)?;
            let graph = build_graph(&self.weights, self.precision, self.use_tensor_ops, s)?;
            let mut pipes = Vec::with_capacity(graph.ops.len());
            for op in &graph.ops {
                pipes.push(Retained::from(self.context.pipeline(op.kernel)?));
            }
            let in_bytes = s.pixels() * 3 * 4;
            let out_bytes = in_bytes * scale * scale;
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
                        "[fdat profile {}x{} {:?}] tile total={:.2} ms",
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
    let invalid = |msg: String| Err(InferError::InvalidArgument(msg));
    if package.schema != ModelFamily::FDAT.expected_schema() {
        return invalid("Unsupported FDAT model payload version".into());
    }
    let Some(spec) = FdatLayoutSpec::parse(package.section(1)) else {
        return invalid("Unsupported FDAT model architecture".into());
    };
    if !SUPPORTED_HEADS.contains(&spec.heads) || spec.ffn_dim > 64 * spec.heads {
        return invalid(format!(
            "FDAT models with {} channels and {} hidden channels are not supported yet",
            spec.embed_dim, spec.ffn_dim
        ));
    }
    let data = package.section(3);
    let counts = spec.parameter_counts();
    let expected = counts
        .iter()
        .fold(0usize, |end, count| end.next_multiple_of(256) + count * 4);
    if !package.section(2).is_empty() || package.section(4).len() != 32 || data.len() != expected {
        return invalid("Invalid FDAT metadata or weight layout".into());
    }
    let use_tensor_ops = parse_tensor_ops(options)?;
    let precision = MetalPrecision::from_precision(options.precision);
    let weights = pack_weights(data, &spec, precision)?;
    let context = MetalContext::open(options.device_id)?;
    check_tensor_ops(&context, use_tensor_ops)?;
    let weights_buf = context.new_private_buffer_with_data(&weights.bytes)?;
    Ok(Box::new(MetalFdatSession {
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
