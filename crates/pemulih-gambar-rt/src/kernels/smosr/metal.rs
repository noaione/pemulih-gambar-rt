//! Native Metal runtime for SMoSR (FP32, Mixed, and FP16).

use std::time::Instant;

use half::f16;
use pemulih_gambar_common::binary::BinaryReader;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelInfo, ModelPackage, Precision, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_metal::{
    Buffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLComputePipelineState, MetalContext, MetalError, ProtocolObject, Retained,
};

use super::memory::checked_shape;
use super::network::{Filter, Network};
use super::{CONFIGURATION, CONTEXT_PIXELS, FEATURES, SCALE};
use crate::error::{InferError, Result, narrow};
use crate::kernel::KernelSession;
use crate::metal_tiler::{MetalModelBatch, MetalTiler};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

const OP_PACK_REFLECT: i32 = 1;
const OP_TANH_GATE: i32 = 3;
const OP_JOIN: i32 = 4;
const OP_SHUFFLE_CROP: i32 = 5;

/// Push constants matching `Push` in `pemulih-gambar-metal/shaders/common/math.h` (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Push {
    offsets: [i32; 4],
    channels: [i32; 4],
    weights: [i32; 4],
    output_offset: i32,
    output_channels: i32,
    h: i32,
    w: i32,
    batch: i32,
    kind: i32,
    input_h: i32,
    input_w: i32,
    kernel_size: i32,
    channel_offset: i32,
    mixed: i32,
    scratch: i32,
    more: [i32; 8],
}

const _: () = assert!(size_of::<Push>() == 128);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetalPrecision {
    Fp32,
    Mixed,
    Fp16,
}

impl MetalPrecision {
    fn from_precision(precision: Precision) -> Self {
        match precision {
            Precision::Fp32 => Self::Fp32,
            Precision::Mixed => Self::Mixed,
            Precision::Fp16 => Self::Fp16,
        }
    }

    fn element_bytes(self) -> usize {
        match self {
            Self::Fp32 => 4,
            Self::Mixed | Self::Fp16 => 2,
        }
    }

    fn mixed_flag(self) -> i32 {
        match self {
            Self::Fp32 => 0,
            Self::Mixed | Self::Fp16 => 1,
        }
    }

    fn ops_kernel(self) -> &'static str {
        match self {
            Self::Fp32 => "smosr_ops_f32",
            Self::Mixed | Self::Fp16 => "smosr_ops_f16",
        }
    }
}

fn validate_package(package: &ModelPackage) -> Result<Network> {
    if package.schema != 1 && package.schema != 2 {
        return Err(InferError::InvalidArgument(
            "Unsupported SMoSR model payload version".into(),
        ));
    }
    let mut arch = BinaryReader::new(package.section(1));
    for expected in CONFIGURATION {
        if arch.read_u32()? != expected {
            return Err(InferError::InvalidArgument(
                "Unsupported SMoSR architecture".into(),
            ));
        }
    }
    let source = Network::new(if package.schema == 1 { 2 } else { 4 });
    if !arch.is_empty()
        || !package.section(2).is_empty()
        || package.section(4).len() != 32
        || package.section(3).len() != source.bytes
    {
        return Err(InferError::InvalidArgument(
            "Invalid SMoSR metadata or weights".into(),
        ));
    }
    Ok(source)
}

fn pack_weights(
    data: &[u8],
    schema: u32,
    source: &Network,
    dst: &Network,
    precision: MetalPrecision,
) -> Result<Vec<u8>> {
    let mut out = vec![0u8; dst.bytes];
    let dst_half_weights = precision != MetalPrecision::Fp32;
    let dst_half_bias = precision == MetalPrecision::Fp16;

    let mut copy_filter = |from: Filter, to: Filter| -> Result<()> {
        let count = to.elements();
        match (schema == 1, dst_half_weights) {
            (true, true) => {
                let bytes = count * 2;
                out[to.weight..to.weight + bytes]
                    .copy_from_slice(&data[from.weight..from.weight + bytes]);
            }
            (false, false) => {
                let bytes = count * 4;
                out[to.weight..to.weight + bytes]
                    .copy_from_slice(&data[from.weight..from.weight + bytes]);
            }
            (false, true) => {
                for i in 0..count {
                    let s = from.weight + i * 4;
                    let v = f32::from_le_bytes(data[s..s + 4].try_into().unwrap());
                    let h = f16::from_f32(v);
                    if v.is_finite() && h.is_infinite() {
                        return Err(InferError::InvalidArgument(
                            "SMoSR weights exceed the finite FP16 range".into(),
                        ));
                    }
                    let d = to.weight + i * 2;
                    out[d..d + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            (true, false) => {
                for i in 0..count {
                    let s = from.weight + i * 2;
                    let v = f16::from_le_bytes([data[s], data[s + 1]]).to_f32();
                    let d = to.weight + i * 4;
                    out[d..d + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        let bias_count = to.cout as usize;
        if dst_half_bias {
            for i in 0..bias_count {
                let s = from.bias + i * 4;
                let v = f32::from_le_bytes(data[s..s + 4].try_into().unwrap());
                let h = f16::from_f32(v);
                if v.is_finite() && h.is_infinite() {
                    return Err(InferError::InvalidArgument(
                        "SMoSR biases exceed the finite FP16 range".into(),
                    ));
                }
                let d = to.bias + i * 2;
                out[d..d + 2].copy_from_slice(&h.to_le_bytes());
            }
        } else {
            let bytes = bias_count * 4;
            out[to.bias..to.bias + bytes].copy_from_slice(&data[from.bias..from.bias + bytes]);
        }
        Ok(())
    };

    copy_filter(source.rgb, dst.rgb)?;
    copy_filter(source.first_skip, dst.first_skip)?;
    for (s_block, d_block) in source.blocks.iter().zip(dst.blocks.iter()) {
        for (&sf, &df) in s_block.iter().zip(d_block.iter()) {
            copy_filter(sf, df)?;
        }
    }
    copy_filter(source.end, dst.end)?;
    copy_filter(source.tail, dst.tail)?;
    Ok(out)
}

#[derive(Clone, Copy)]
struct TensorInfo {
    h: i32,
    w: i32,
    c: i32,
    offset: i32,
}

struct DispatchOp {
    kernel: &'static str,
    push: Push,
    groups: usize,
    threads: [usize; 3],
}

struct CompiledGraph {
    n: i32,
    h: i32,
    w: i32,
    ops: Vec<DispatchOp>,
    arena_bytes: usize,
}

fn ceil_div(v: usize, d: usize) -> usize {
    v.div_ceil(d)
}

fn build_graph(
    net: &Network,
    precision: MetalPrecision,
    n: i32,
    h: i32,
    w: i32,
) -> Result<CompiledGraph> {
    let elem_bytes = precision.element_bytes();
    let align_elems = (16 / elem_bytes).max(1);
    let pad_h = h + 2 * CONTEXT_PIXELS;
    let pad_w = w + 2 * CONTEXT_PIXELS;
    let pad_pixels = (n as usize) * (pad_h as usize) * (pad_w as usize);
    let mixed = precision.mixed_flag();

    let mut arena_elems = 0usize;
    let mut alloc = |ch: i32| -> Result<TensorInfo> {
        let off = arena_elems;
        let elems = pad_pixels
            .checked_mul(ch as usize)
            .ok_or_else(|| InferError::OutOfMemory("SMoSR Metal arena overflow".into()))?;
        arena_elems += elems.div_ceil(align_elems) * align_elems;
        Ok(TensorInfo {
            h: pad_h,
            w: pad_w,
            c: ch,
            offset: narrow(off, "SMoSR Metal tensor offset")?,
        })
    };

    // Minimal non-overlapping slots matching the sequential block structure:
    // pad(8), rgb(16), state_a(48), state_b(48), tmp_a(96), tmp_b(48), joined(64).
    // `joined`'s first 48 channels also serve as `state_c` during blocks 3..4.
    let pad = alloc(8)?;
    let rgb = alloc(16)?;
    let state_a = alloc(FEATURES)?;
    let state_b = alloc(FEATURES)?;
    let tmp_a = alloc(2 * FEATURES)?; // also holds 48ch block[0] intermediate
    let tmp_b = alloc(FEATURES)?;
    let joined = alloc(64)?;
    let state_c = TensorInfo {
        c: FEATURES,
        ..joined
    };
    let tmp_a_48 = TensorInfo {
        c: FEATURES,
        ..tmp_a
    };

    let mut ops = Vec::with_capacity(48);
    let push_conv = |ops: &mut Vec<DispatchOp>,
                     x: TensorInfo,
                     out: TensorInfo,
                     f: Filter,
                     silu: bool| {
        let mut push = Push {
            output_offset: out.offset,
            output_channels: f.cout,
            h: x.h,
            w: x.w,
            batch: n,
            input_h: x.h,
            input_w: x.w,
            kernel_size: f.k,
            mixed,
            scratch: i32::from(silu),
            ..Push::default()
        };
        push.offsets[0] = x.offset;
        push.channels[0] = x.c;
        push.weights[0] = f.weight as i32;
        push.weights[1] = f.bias as i32;
        let m = (n * x.h * x.w) as usize;
        let (kernel, bn, bm, threads) = match (precision, f.k, f.cout) {
            (MetalPrecision::Fp32, 3, c) if c <= 32 => ("gaterv3_conv3_sg_f32_n32", 32, 64, 64),
            (MetalPrecision::Fp32, 3, c) if c >= 128 => {
                ("gaterv3_conv3_sg_f32_n128", 128, 64, 256)
            }
            (MetalPrecision::Fp32, 3, _) => ("gaterv3_conv3_sg_f32_n64", 64, 64, 128),
            (MetalPrecision::Fp32, _, _) => {
                let groups = ceil_div(f.cout as usize, 32) * ceil_div(m, 32);
                ops.push(DispatchOp {
                    kernel: "gaterv3_conv_f32",
                    push,
                    groups,
                    threads: [8, 8, 1],
                });
                return;
            }
            (MetalPrecision::Mixed, 1, c) if c <= 32 => {
                ("gaterv3_gemm_sg_n32_mixed", 32, 128, 128)
            }
            (MetalPrecision::Mixed, 1, c) if c >= 128 => {
                ("gaterv3_gemm_sg_n128_mixed", 128, 64, 256)
            }
            (MetalPrecision::Mixed, 1, _) => ("gaterv3_gemm_sg_mixed", 64, 64, 128),
            (MetalPrecision::Mixed, 3, c) if c <= 32 => {
                ("gaterv3_conv3_sg_n32_mixed", 32, 128, 128)
            }
            (MetalPrecision::Mixed, 3, c) if c >= 128 => {
                ("gaterv3_conv3_sg_n128_mixed", 128, 64, 256)
            }
            (MetalPrecision::Mixed, 3, _) => ("gaterv3_conv3_sg_mixed", 64, 64, 128),
            (MetalPrecision::Fp16, 1, c) if c <= 32 => ("gaterv3_gemm_sg_n32_f16", 32, 128, 128),
            (MetalPrecision::Fp16, 1, c) if c >= 128 => ("gaterv3_gemm_sg_n128_f16", 128, 64, 256),
            (MetalPrecision::Fp16, 1, _) => ("gaterv3_gemm_sg_f16", 64, 64, 128),
            (MetalPrecision::Fp16, 3, c) if c <= 32 => ("gaterv3_conv3_sg_n32_f16", 32, 128, 128),
            (MetalPrecision::Fp16, 3, c) if c >= 128 => ("gaterv3_conv3_sg_n128_f16", 128, 64, 256),
            (MetalPrecision::Fp16, 3, _) => ("gaterv3_conv3_sg_f16", 64, 64, 128),
            _ => unreachable!(),
        };
        let groups = ceil_div(f.cout as usize, bn) * ceil_div(m, bm);
        ops.push(DispatchOp {
            kernel,
            push,
            groups,
            threads: [threads, 1, 1],
        });
    };

    // PackReflect: planar FP32 RGB -> NHWC 8ch reflected
    ops.push(DispatchOp {
        kernel: precision.ops_kernel(),
        push: Push {
            offsets: [0, -1, -1, -1],
            channels: [3, 0, 0, 0],
            output_offset: pad.offset,
            output_channels: 8,
            h: pad_h,
            w: pad_w,
            batch: n,
            kind: OP_PACK_REFLECT,
            input_h: h,
            input_w: w,
            kernel_size: CONTEXT_PIXELS,
            mixed,
            ..Push::default()
        },
        groups: ceil_div(pad_pixels, 64),
        threads: [64, 1, 1],
    });

    push_conv(&mut ops, pad, rgb, net.rgb, false);
    push_conv(&mut ops, pad, state_a, net.first_skip, false);

    let mut cur_state = pad;
    let mut skip = state_a;
    let mut middle = state_a;
    for (i, block) in net.blocks.iter().enumerate() {
        push_conv(&mut ops, cur_state, tmp_a_48, block[0], true);
        push_conv(&mut ops, tmp_a_48, tmp_b, block[1], true);
        push_conv(&mut ops, tmp_b, tmp_a, block[2], false);

        // Matches Vulkan/CUDA: `middle` is the state entering block 2 (output of block 1).
        if i == 2 {
            middle = cur_state;
        }
        // Keep `middle` (state_a) intact through block 4 while avoiding in-place aliasing:
        // i=0: (pad, a) -> b | i=1: b -> a | i=2: a -> b (save middle=a)
        // i=3: b -> c (joined[..48]) | i=4: (c, middle=a) -> b | i=5: b -> a
        let dst = match i {
            0 | 2 | 4 => state_b,
            1 | 5 => state_a,
            3 => state_c,
            _ => unreachable!("SMoSR has 6 residual blocks"),
        };
        let mid_skip = if i == 4 { middle.offset } else { -1 };
        let total = if precision == MetalPrecision::Fp32 {
            pad_pixels * (FEATURES as usize)
        } else {
            pad_pixels * (FEATURES as usize / 4)
        };
        ops.push(DispatchOp {
            kernel: precision.ops_kernel(),
            push: Push {
                offsets: [tmp_a.offset, skip.offset, mid_skip, -1],
                channels: [2 * FEATURES, FEATURES, if i == 4 { FEATURES } else { 0 }, 0],
                output_offset: dst.offset,
                output_channels: FEATURES,
                h: pad_h,
                w: pad_w,
                batch: n,
                kind: OP_TANH_GATE,
                mixed,
                ..Push::default()
            },
            groups: ceil_div(total, 64),
            threads: [64, 1, 1],
        });
        cur_state = dst;
        skip = dst;
    }

    // end: 48 -> 48 -> tmp_b
    push_conv(&mut ops, cur_state, tmp_b, net.end, false);

    // Join: rgb[0..12] + body[0..48] + 0[0..4] -> joined(64)
    let join_total = if precision == MetalPrecision::Fp32 {
        pad_pixels * 64
    } else {
        pad_pixels * 16
    };
    ops.push(DispatchOp {
        kernel: precision.ops_kernel(),
        push: Push {
            offsets: [rgb.offset, tmp_b.offset, -1, -1],
            channels: [16, FEATURES, 0, 0],
            output_offset: joined.offset,
            output_channels: 64,
            h: pad_h,
            w: pad_w,
            batch: n,
            kind: OP_JOIN,
            mixed,
            ..Push::default()
        },
        groups: ceil_div(join_total, 64),
        threads: [64, 1, 1],
    });

    // tail: 64 -> 16 -> rgb (16ch slot no longer needed after Join!)
    push_conv(&mut ops, joined, rgb, net.tail, false);

    // ShuffleCrop: NHWC 16ch -> planar FP32 RGB 2x cropped
    let out_h = h * SCALE;
    let out_w = w * SCALE;
    let out_elems = (n as usize) * 3 * (out_h as usize) * (out_w as usize);
    ops.push(DispatchOp {
        kernel: precision.ops_kernel(),
        push: Push {
            offsets: [rgb.offset, -1, -1, -1],
            channels: [16, 0, 0, 0],
            output_offset: 0,
            output_channels: 3,
            h: out_h,
            w: out_w,
            batch: n,
            kind: OP_SHUFFLE_CROP,
            input_h: pad_h,
            input_w: pad_w,
            kernel_size: CONTEXT_PIXELS,
            mixed,
            ..Push::default()
        },
        groups: ceil_div(out_elems, 64),
        threads: [64, 1, 1],
    });

    Ok(CompiledGraph {
        n,
        h,
        w,
        ops,
        arena_bytes: arena_elems * elem_bytes,
    })
}

fn ensure_private_buffer(
    context: &MetalContext,
    slot: &mut Option<Buffer>,
    bytes: usize,
) -> Result<()> {
    if slot.as_ref().is_some_and(|b| b.len() >= bytes) {
        return Ok(());
    }
    *slot = None;
    *slot = Some(context.new_private_buffer(bytes.max(16))?);
    Ok(())
}

fn ensure_buffer(context: &MetalContext, slot: &mut Option<Buffer>, bytes: usize) -> Result<()> {
    if slot.as_ref().is_some_and(|b| b.len() >= bytes) {
        return Ok(());
    }
    *slot = None;
    *slot = Some(context.new_buffer(bytes.max(16))?);
    Ok(())
}

struct GraphBuffers<'a> {
    arena: &'a Buffer,
    weights: &'a Buffer,
    input: &'a Buffer,
    output: &'a Buffer,
    input_offset: usize,
    output_offset: usize,
}

fn encode_graph(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipelines: &[Retained<ProtocolObject<dyn MTLComputePipelineState>>],
    bufs: GraphBuffers<'_>,
    graph: &CompiledGraph,
) {
    for (op, pipeline) in graph.ops.iter().zip(pipelines) {
        let mut push = op.push;
        if op.push.kind == OP_PACK_REFLECT {
            push.offsets[0] = (bufs.input_offset / 4) as i32;
        } else if op.push.kind == OP_SHUFFLE_CROP {
            push.output_offset = (bufs.output_offset / 4) as i32;
        }
        // SAFETY: all buffers remain alive until submit_and_wait finishes.
        unsafe {
            MetalContext::dispatch_with_bytes(
                encoder,
                pipeline,
                &[
                    bufs.arena.raw(),
                    bufs.weights.raw(),
                    bufs.input.raw(),
                    bufs.output.raw(),
                ],
                &push,
                [op.groups.max(1), 1, 1],
                op.threads,
            );
        }
    }
}

fn rgb_io(shape: Shape, bytes: u64) -> IoDesc {
    let tensor = |name| TensorDesc {
        name,
        shape,
        dtype: Dtype::Float32,
        bytes,
    };
    IoDesc {
        input: tensor("input"),
        output: tensor("output"),
    }
}

pub(in crate::kernels) struct MetalSmosrSession {
    context: MetalContext,
    net: Network,
    weights_buf: Buffer,
    precision: MetalPrecision,
    active: Option<CompiledGraph>,
    active_pipelines: Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    arena: Option<Buffer>,
    io_in: Option<Buffer>,
    io_out: Option<Buffer>,
    tiler: MetalTiler,
    setup_ms: [f64; 4],
}

impl MetalSmosrSession {
    fn prepare_internal(&mut self, n: i32, h: i32, w: i32) -> Result<()> {
        if self
            .active
            .as_ref()
            .is_some_and(|g| g.n == n && g.h == h && g.w == w)
        {
            return Ok(());
        }
        let start = Instant::now();
        let graph = build_graph(&self.net, self.precision, n, h, w)?;
        let mut pipelines = Vec::with_capacity(graph.ops.len());
        for op in &graph.ops {
            pipelines.push(Retained::from(self.context.pipeline(op.kernel)?));
        }
        ensure_private_buffer(&self.context, &mut self.arena, graph.arena_bytes)?;
        let in_bytes = (n as usize) * 3 * (h as usize) * (w as usize) * 4;
        let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
        ensure_buffer(&self.context, &mut self.io_in, in_bytes)?;
        ensure_buffer(&self.context, &mut self.io_out, out_bytes)?;
        self.active = Some(graph);
        self.active_pipelines = pipelines;
        self.setup_ms[0] = start.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
}

impl KernelSession for MetalSmosrSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "smosr",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 1,
            minimum: 3,
            internal_border: 4,
            fixed_spatial_through: 0,
        }
    }

    fn tensors(&self) -> IoDesc {
        rgb_io(Shape::nchw(0, 3, 0, 0), 0)
    }

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        let dims = checked_shape(shape)?;
        let in_bytes = (dims.n as u64) * 3 * (dims.h as u64) * (dims.w as u64) * 4;
        let out_h = (dims.h * SCALE) as u32;
        let out_w = (dims.w * SCALE) as u32;
        let out_bytes = in_bytes * (SCALE as u64) * (SCALE as u64);
        Ok(IoDesc {
            input: TensorDesc {
                name: "input",
                shape,
                dtype: Dtype::Float32,
                bytes: in_bytes,
            },
            output: TensorDesc {
                name: "output",
                shape: Shape::nchw(dims.n as u32, 3, out_h, out_w),
                dtype: Dtype::Float32,
                bytes: out_bytes,
            },
        })
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let dims = checked_shape(shape)?;
        let graph = build_graph(&self.net, self.precision, dims.n, dims.h, dims.w)?;
        let in_bytes = (dims.n as u64) * 3 * (dims.h as u64) * (dims.w as u64) * 4;
        let out_bytes = in_bytes * (SCALE as u64) * (SCALE as u64);
        let total = self.context.recommended_max_working_set_size();
        let used = self.context.current_allocated_size();
        Ok(MemoryInfo {
            buffer_bytes: [
                self.weights_buf.len() as u64,
                graph.arena_bytes as u64,
                0,
                in_bytes + out_bytes,
            ],
            device_free: total.saturating_sub(used),
            device_total: total,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        let dims = checked_shape(shape)?;
        self.prepare_internal(dims.n, dims.h, dims.w)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let dims = checked_shape(shape)?;
        self.prepare_internal(dims.n, dims.h, dims.w)?;
        let in_bytes = (dims.n as usize) * 3 * (dims.h as usize) * (dims.w as usize) * 4;
        let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
        self.io_in.as_mut().expect("prepared").contents_mut()[..in_bytes]
            .copy_from_slice(&input[..in_bytes]);

        let arena = self.arena.as_ref().expect("prepared");
        let io_in = self.io_in.as_ref().expect("prepared");
        let io_out = self.io_out.as_ref().expect("prepared");
        let graph = self.active.as_ref().expect("prepared");
        let pipelines = &self.active_pipelines;
        let weights_buf = &self.weights_buf;

        self.context.submit_and_wait(|cmd| {
            let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
                MetalError::Runtime("Failed to create Metal compute encoder for SMoSR".into())
            })?;
            encode_graph(
                &encoder,
                pipelines,
                GraphBuffers {
                    arena,
                    weights: weights_buf,
                    input: io_in,
                    output: io_out,
                    input_offset: 0,
                    output_offset: 0,
                },
                graph,
            );
            encoder.endEncoding();
            Ok(())
        })?;

        output[..out_bytes].copy_from_slice(&io_out.contents()[..out_bytes]);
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
        let mut graph_pipelines: Vec<Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>> =
            Vec::with_capacity(plan.plan.groups.len());
        let mut model_batches = Vec::with_capacity(plan.plan.groups.len());
        let mut io_buffers = Vec::with_capacity(plan.plan.groups.len());
        let mut max_arena = 0usize;

        for group in &plan.plan.groups {
            if model_batches
                .iter()
                .any(|m: &MetalModelBatch| m.shape == group.shape)
            {
                continue;
            }
            let dims = checked_shape(group.shape)?;
            let graph = build_graph(&self.net, self.precision, dims.n, dims.h, dims.w)?;
            let mut pipes = Vec::with_capacity(graph.ops.len());
            for op in &graph.ops {
                pipes.push(Retained::from(self.context.pipeline(op.kernel)?));
            }
            let in_bytes = (dims.n as usize) * 3 * (dims.h as usize) * (dims.w as usize) * 4;
            let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
            let output_offset = in_bytes.div_ceil(256) * 256;
            let io_buf = self
                .context
                .new_private_buffer(output_offset + out_bytes)?;
            max_arena = max_arena.max(graph.arena_bytes);
            model_batches.push(MetalModelBatch {
                shape: group.shape,
                input_offset: 0,
                output_offset: output_offset as u64,
                tile_h: dims.h,
                tile_w: dims.w,
            });
            io_buffers.push(io_buf);
            graphs.push(graph);
            graph_pipelines.push(pipes);
        }

        ensure_private_buffer(&self.context, &mut self.arena, max_arena)?;
        let arena = self.arena.as_ref().expect("allocated above");
        let weights_buf = &self.weights_buf;
        let io_refs: Vec<&Buffer> = io_buffers.iter().collect();

        self.tiler.run(
            &mut self.context,
            &plan,
            &model_batches,
            &io_refs,
            page.input,
            page.output,
            |_ctx, _cmd, encoder, model_idx| {
                let batch = &model_batches[model_idx];
                encode_graph(
                    encoder,
                    &graph_pipelines[model_idx],
                    GraphBuffers {
                        arena,
                        weights: weights_buf,
                        input: &io_buffers[model_idx],
                        output: &io_buffers[model_idx],
                        input_offset: batch.input_offset as usize,
                        output_offset: batch.output_offset as usize,
                    },
                    &graphs[model_idx],
                );
                Ok(())
            },
        )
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
                self.arena.as_ref().map_or(0, |b| b.len() as u64),
                0,
                self.io_in.as_ref().map_or(0, |b| b.len() as u64)
                    + self.io_out.as_ref().map_or(0, |b| b.len() as u64),
            ],
            startup_device_used_bytes: [self.context.current_allocated_size(), 0, 0, 0],
            model_load_ms: 0.0,
            shape_setup_ms: self.setup_ms,
        }
    }

    fn kernel_message(&self) -> String {
        format!(
            "{} (Metal, {:?}, Apple{:?}, Metal4={})",
            self.context.info.device_name,
            self.precision,
            self.context.info.apple_family,
            self.context.info.supports_metal4
        )
    }
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    let source = validate_package(package)?;
    let precision = MetalPrecision::from_precision(options.precision);
    let net = Network::new(precision.element_bytes());
    let packed = pack_weights(package.section(3), package.schema, &source, &net, precision)?;
    let context = MetalContext::open(options.device_id)?;
    let weights_buf = context.new_private_buffer_with_data(&packed)?;
    Ok(Box::new(MetalSmosrSession {
        context,
        net,
        weights_buf,
        precision,
        active: None,
        active_pipelines: Vec::new(),
        arena: None,
        io_in: None,
        io_out: None,
        tiler: MetalTiler::default(),
        setup_ms: [0.0; 4],
    }))
}
