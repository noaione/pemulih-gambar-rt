//! GateRV3 HIP adapter for the shared schedule and even page layout.

use std::collections::VecDeque;
use std::sync::Arc;

use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelInfo, ModelPackage, PageFormat, Precision, Shape, TileLayout, TilingConstraints,
    TilingOptions,
};
use pemulih_gambar_cuda::sys::cuda::CUstream;
use permulih_gambar_hip::{Op, Plan, Tensor, Weights};

use super::network::{GateShape, ModelFile, OpKind, ResolvedModel};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::session::{MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

struct HipSession {
    model: ModelFile,
    weights: Arc<Weights>,
    device: i32,
    ops: Vec<Op>,
    plans: VecDeque<(Shape, Plan, [u64; 4])>,
}

fn hip_error(error: permulih_gambar_hip::Error) -> InferError {
    InferError::InvalidArgument(error.to_string())
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    if options.precision != Precision::Fp16 || !options.kernel_options.is_empty() {
        return Err(InferError::InvalidArgument(
            "GateRV3 HIP requires FP16 precision and accepts no kernel options".into(),
        ));
    }
    let model = ModelFile::parse(package)?;
    for (i, op) in model.ops.iter().enumerate() {
        // The native schedule uses the two RGB tensors only for staging. A residual
        // skip may stand alone or execute together with its immediately following RMS.
        let valid_input = op.kind == OpKind::Pack
            || op.input[0] > 0 && (op.kind == OpKind::Rgb || !op.input[1..].contains(&0));
        let valid_norm = op.kind != OpKind::Rms
            || op.input[1] < 0
            || i > 0
                && matches!(
                    model.ops[i - 1].kind,
                    OpKind::LocalSkip | OpKind::GlobalSkip
                );
        if !valid_input || !valid_norm {
            return Err(InferError::InvalidArgument(format!(
                "Invalid HIP GateRV3 operation {i}"
            )));
        }
    }
    let ops = model
        .ops
        .iter()
        .map(|op| Op {
            kind: op.kind as i32,
            out: op.out,
            input: op.input,
            weight: op.weight,
            kernel: op.x,
            channel_offset: op.y,
        })
        .collect();
    let weights =
        Weights::upload(options.device_id, &model.weights_fp16(package)).map_err(hip_error)?;
    Ok(Box::new(HipSession {
        model,
        weights: Arc::new(weights),
        device: options.device_id,
        ops,
        plans: VecDeque::new(),
    }))
}

fn rgb_io(shape: Shape, bytes: u64) -> IoDesc {
    let desc = |name| TensorDesc {
        name,
        shape,
        dtype: Dtype::Float32,
        bytes,
    };
    IoDesc {
        input: desc("input"),
        output: desc("output"),
    }
}

impl HipSession {
    fn dims(&self, shape: Shape) -> Result<GateShape> {
        let [n, c, h, w] = shape.dimensions;
        if shape.rank != 4 || c != 3 {
            return Err(InferError::InvalidArgument(
                "GateRV3 input requires RGB NCHW".into(),
            ));
        }
        let dims = GateShape::checked_dims(n, h, w)?;
        self.model.check_shape(self.model.padded(dims))?;
        Ok(dims)
    }

    fn buffers(&self, dims: GateShape, resolved: &ResolvedModel) -> [u64; 4] {
        let padded = self.model.padded(dims);
        let scratch = self
            .model
            .ops
            .iter()
            .map(|op| match op.kind {
                OpKind::MeanProject => {
                    let input = resolved.tensors[op.input[0] as usize];
                    (input.pixels() as u64).div_ceil(if input.c == 32 { 64 } else { 256 })
                        * input.c as u64
                        * 4
                }
                _ => 0,
            })
            .max()
            .unwrap_or(0)
            * dims.n as u64;
        [
            self.model.weight_bytes as u64,
            resolved.arena_bytes as u64,
            scratch,
            dims.rgb_bytes(false) * 2
                + if padded == dims {
                    0
                } else {
                    padded.rgb_bytes(false) * 2
                },
        ]
    }

    fn prepare(&mut self, shape: Shape) -> Result<&mut Plan> {
        if let Some(index) = self.plans.iter().position(|entry| entry.0 == shape) {
            let entry = self.plans.remove(index).expect("cached plan index");
            self.plans.push_front(entry);
        } else {
            let dims = self.dims(shape)?;
            let resolved = self.model.resolve_with(self.model.padded(dims), 2, false)?;
            let buffers = self.buffers(dims, &resolved);
            let tensors: Vec<Tensor> = resolved
                .tensors
                .iter()
                .map(|t| Tensor {
                    h: t.h,
                    w: t.w,
                    channels: t.c,
                    offset: t.offset,
                })
                .collect();
            if self.plans.len() == 2 {
                self.plans.pop_back();
            }
            // SAFETY: ModelFile validated the operation schedule and the model's weights.
            // resolve_with allocated non-overlapping live ranges and buffers covers the
            // scratch requirements of the spatial mean.
            let plan = unsafe {
                Plan::capture(
                    Arc::clone(&self.weights),
                    resolved.arena_bytes,
                    buffers[2] as usize,
                    [dims.n, dims.h, dims.w],
                    &tensors,
                    &self.ops,
                )
            }
            .map_err(hip_error)?;
            self.plans.push_front((shape, plan, buffers));
        }
        Ok(&mut self.plans.front_mut().expect("prepared HIP graph").1)
    }
}

impl KernelSession for HipSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "gaterv3",
            scale: 1,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: self.model.padded(GateShape { n: 1, h: 1, w: 1 }).h,
            ..Default::default()
        }
    }

    fn tensors(&self) -> IoDesc {
        rgb_io(Shape::nchw(0, 3, 0, 0), 0)
    }

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        Ok(rgb_io(shape, self.dims(shape)?.rgb_bytes(false)))
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let dims = self.dims(shape)?;
        let resolved = self.model.resolve_with(self.model.padded(dims), 2, false)?;
        let (free, total) = permulih_gambar_hip::memory(self.device).map_err(hip_error)?;
        Ok(MemoryInfo {
            buffer_bytes: self.buffers(dims, &resolved),
            device_free: free as u64,
            device_total: total as u64,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        self.prepare(shape).map(|_| ())
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let bytes = self.describe(shape)?.input.bytes as usize;
        self.prepare(shape)?
            .run(&input[..bytes], &mut output[..bytes])
            .map_err(hip_error)
    }

    fn enqueue_device(&mut self, _: Shape, _: u64, _: u64, _: CUstream) -> Result<()> {
        Err(InferError::Unimplemented("CUDA stream enqueue on HIP"))
    }

    fn session_info(&self) -> SessionInfo {
        let mut info = SessionInfo {
            buffer_bytes: [self.model.weight_bytes as u64, 0, 0, 0],
            ..Default::default()
        };
        if let Some((shape, _, buffers)) = self.plans.front() {
            info.prepared_input = Some(*shape);
            info.buffer_bytes = *buffers;
        }
        info
    }

    fn run_tiled_native(
        &mut self,
        page: PageBuffers<'_>,
        opts: TilingOptions,
        _: bool,
    ) -> Result<()> {
        if opts.layout != TileLayout::Even || opts.overlap != 0 {
            return Err(InferError::Unimplemented(
                "HIP page tiling requires Even with overlap 0",
            ));
        }
        let plan = plan_page(
            self,
            page.height,
            page.width,
            page.input.len(),
            page.output.len(),
            opts,
            true,
        )?;
        let [_, _, th, tw] = plan.plan.groups[0].shape.dimensions.map(|dim| dim as usize);
        let (height, width) = (page.height as usize, page.width as usize);
        let plane = th * tw;
        let columns = plan.plan.columns as usize;
        let count = plan.plan.rows as usize * columns;
        let raw = opts.output_format == PageFormat::Float32;
        let mut input = vec![[0u8; 4]; plan.max_input / 4];
        let mut output = vec![[0u8; 4]; plan.max_output / 4];

        for first in (0..count).step_by(opts.batch_size as usize) {
            let batch = (count - first).min(opts.batch_size as usize);
            let elements = batch * 3 * plane;
            for (i, tile) in input[..elements].chunks_exact_mut(3 * plane).enumerate() {
                let (x, y) = ((first + i) % columns * tw, (first + i) / columns * th);
                let (red, gb) = tile.split_at_mut(plane);
                let (green, blue) = gb.split_at_mut(plane);
                let ncols = width.saturating_sub(x).clamp(1, tw);
                for (dy, ((r, g), b)) in red
                    .chunks_exact_mut(tw)
                    .zip(green.chunks_exact_mut(tw))
                    .zip(blue.chunks_exact_mut(tw))
                    .enumerate()
                {
                    let src = ((y + dy).min(height - 1) * width + x.min(width - 1)) * 3;
                    let pixels = page.input[src..src + ncols * 3].as_chunks::<3>().0;
                    for ((r, g), (b, [pr, pg, pb])) in
                        r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut().zip(pixels))
                    {
                        *r = (f32::from(*pr) / 255.0).to_ne_bytes();
                        *g = (f32::from(*pg) / 255.0).to_ne_bytes();
                        *b = (f32::from(*pb) / 255.0).to_ne_bytes();
                    }
                    for row in [r, g, b] {
                        let edge = row[ncols - 1];
                        row[ncols..].fill(edge);
                    }
                }
            }
            self.run_host(
                Shape::nchw(batch as u32, 3, th as u32, tw as u32),
                input[..elements].as_flattened(),
                output[..elements].as_flattened_mut(),
            )?;
            for (i, tile) in output[..elements].chunks_exact(3 * plane).enumerate() {
                let (x, y) = ((first + i) % columns * tw, (first + i) / columns * th);
                let ncols = tw.min(width.saturating_sub(x));
                let rows = th.min(height.saturating_sub(y));
                if ncols == 0 || rows == 0 {
                    continue;
                }
                let (red, gb) = tile.split_at(plane);
                let (green, blue) = gb.split_at(plane);
                for (dy, ((r, g), b)) in red
                    .chunks_exact(tw)
                    .zip(green.chunks_exact(tw))
                    .zip(blue.chunks_exact(tw))
                    .take(rows)
                    .enumerate()
                {
                    let dst = ((y + dy) * width + x) * 3;
                    let source = r.iter().zip(g).zip(b);
                    if raw {
                        let pixels = page.output[dst * 4..(dst + ncols * 3) * 4]
                            .as_chunks_mut::<12>()
                            .0;
                        for (pixel, ((r, g), b)) in pixels.iter_mut().zip(source) {
                            pixel.as_chunks_mut::<4>().0.copy_from_slice(&[*r, *g, *b]);
                        }
                    } else {
                        let pixels = page.output[dst..dst + ncols * 3].as_chunks_mut::<3>().0;
                        let quantize =
                            |v| (f32::from_ne_bytes(v).clamp(0.0, 1.0) * 255.0).round() as u8;
                        for (pixel, ((r, g), b)) in pixels.iter_mut().zip(source) {
                            *pixel = [quantize(*r), quantize(*g), quantize(*b)];
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
