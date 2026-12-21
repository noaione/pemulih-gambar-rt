//! GateRV3 HIP adapter for the shared schedule and even page layout.

use std::collections::{HashMap, VecDeque};

use half::f16;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{
    ModelInfo, ModelPackage, Precision, Shape, TilingConstraints, TilingOptions,
};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_hip::{Device, DeviceBuffer, Module, Stream};

use self::forward::Plan;
use crate::kernels::hip_page::{self, HipTilerSession, PageMemory};

use super::network::{GateShape, ModelFile, OpKind, ResolvedModel};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::hip_staging::HostStaging;
use crate::session::{MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

mod forward;

struct HipSession {
    // Graphs retain arena, module, and weight addresses, so release them first.
    plans: VecDeque<(Shape, Plan, [u64; 4])>,
    arena: Option<DeviceBuffer>,
    page_memory: PageMemory,
    stream: Stream,
    host: HostStaging,
    model: ModelFile,
    winograd_weights: HashMap<i32, usize>,
    weights: DeviceBuffer,
    module: Module,
    device: Device,
    fp32: bool,
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    if !matches!(options.precision, Precision::Fp16 | Precision::Fp32) {
        return Err(InferError::InvalidArgument(
            "GateRV3 HIP requires FP16 or FP32 precision".into(),
        ));
    }
    let fp32 = options.precision == Precision::Fp32;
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
    let device = Device::open(options.device_id).map_err(InferError::from)?;
    let module = Module::gaterv3(device).map_err(InferError::from)?;
    let mut weights_data = if fp32 {
        model.weights_fp32(package).into_owned()
    } else {
        model.weights_fp16(package).into_owned()
    };
    let winograd_weights = if !fp32 && module.no_matmul() {
        append_winograd_weights(&model, &mut weights_data)?
    } else {
        HashMap::new()
    };
    let mut weights = DeviceBuffer::new(device, weights_data.len()).map_err(InferError::from)?;
    weights.upload(&weights_data).map_err(InferError::from)?;
    let stream = Stream::new(device).map_err(InferError::from)?;
    Ok(Box::new(HipSession {
        plans: VecDeque::new(),
        arena: None,
        page_memory: PageMemory::default(),
        stream,
        host: HostStaging::new(),
        model,
        winograd_weights,
        weights,
        module,
        device,
        fp32,
    }))
}

fn transform_filter(source: &[u8], input_channels: usize, out: usize, input: usize) -> [f32; 16] {
    let load = |y: usize, x: usize| {
        let index = ((out * 9 + y * 3 + x) * input_channels + input) * 2;
        f16::from_le_bytes([source[index], source[index + 1]]).to_f32()
    };
    let transform = |a: f32, b: f32, c: f32| [a, (a + b + c) * 0.5, (a - b + c) * 0.5, c];
    let rows: [[f32; 4]; 3] =
        std::array::from_fn(|y| transform(load(y, 0), load(y, 1), load(y, 2)));
    let mut result = [0.0f32; 16];
    for x in 0..4 {
        let column = transform(rows[0][x], rows[1][x], rows[2][x]);
        for y in 0..4 {
            result[y * 4 + x] = column[y];
        }
    }
    result
}

/// Appends Winograd F(2x2,3x3) weights for 32->32 3x3 convolutions in the no-matmul
/// variant, laid out as [out_block][component][pair_group][out_local][4] half2 pairs.
fn append_winograd_weights(
    model: &ModelFile,
    weights: &mut Vec<u8>,
) -> Result<HashMap<i32, usize>> {
    let original_len = weights.len();
    let mut map = HashMap::new();
    for op in &model.ops {
        if op.kind != OpKind::Conv || op.x != 3 || op.y != 0 || op.weight[0] < 0 {
            continue;
        }
        if model.channels(op.input[0]) != 32 || model.channels(op.out) != 32 {
            continue;
        }
        let offset = op.weight[0] as usize;
        let size = 32 * 32 * 9 * 2;
        if offset
            .checked_add(size)
            .is_none_or(|end| end > original_len)
        {
            continue;
        }
        if map.contains_key(&op.weight[0]) {
            continue;
        }
        let source = weights[offset..offset + size].to_vec();
        let transformed_len = 32 * 32 * 16 * 2;
        let aligned = (weights.len() + 15) & !15;
        weights.resize(aligned, 0);
        let start = weights.len();
        weights.resize(start + transformed_len, 0);
        let mut transform = vec![[0.0f32; 16]; 32];
        for out_channel in 0..32 {
            for in_pair in 0..16 {
                for pair_part in 0..2 {
                    let input = in_pair * 2 + pair_part;
                    transform[input] = transform_filter(&source, 32, out_channel, input);
                }
                for (comp, (&low, &high)) in transform[in_pair * 2]
                    .iter()
                    .zip(transform[in_pair * 2 + 1].iter())
                    .enumerate()
                {
                    let pair_group = in_pair / 4;
                    let pair_in_group = in_pair % 4;
                    for (part, value) in [low, high].into_iter().enumerate() {
                        let value = f16::from_f32(value);
                        let index =
                            (((comp * 4 + pair_group) * 32 + out_channel) * 4 + pair_in_group) * 4
                                + part * 2;
                        weights[start + index..start + index + 2]
                            .copy_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
        map.insert(op.weight[0], start);
    }
    Ok(map)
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
                    let chunk = match input.c {
                        32 | 64 => 64,
                        128 => 32,
                        256 => 16,
                        _ => 256,
                    };
                    (input.pixels() as u64).div_ceil(chunk) * input.c as u64 * 4
                }
                _ => 0,
            })
            .max()
            .unwrap_or(0)
            * dims.n as u64;
        let weight_bytes = if self.fp32 {
            self.model.weight_bytes as u64 * 2
        } else {
            self.model.weight_bytes as u64
        };
        [
            weight_bytes,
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

    fn prepare(&mut self, shape: Shape) -> Result<()> {
        if let Some(index) = self.plans.iter().position(|entry| entry.0 == shape) {
            let entry = self.plans.remove(index).expect("cached plan index");
            self.plans.push_front(entry);
        } else {
            // A captured graph binds the allocation address. Drop graphs before
            // replacing the arena, and avoid overlapping old and new allocations.
            self.stream.synchronize().map_err(InferError::from)?;
            let dims = self.dims(shape)?;
            let resolved = self.model.resolve_with(
                self.model.padded(dims),
                if self.fp32 { 4 } else { 2 },
                !self.fp32 && !self.module.no_matmul(),
                false,
            )?;
            let buffers = self.buffers(dims, &resolved);
            let bytes = resolved.arena_bytes.next_multiple_of(256) + buffers[2] as usize;
            if self
                .arena
                .as_ref()
                .is_none_or(|arena| arena.capacity() < bytes)
            {
                // A captured graph binds the allocation address. Drop graphs before
                // replacing the arena, and avoid overlapping old and new allocations.
                self.plans.clear();
                self.arena = None;
                self.arena = Some(DeviceBuffer::new(self.device, bytes).map_err(InferError::from)?);
            }
            if self.plans.len() == 4 {
                self.plans.pop_back();
            }
            let plan = Plan::capture(self, dims, &resolved).map_err(InferError::from)?;
            self.plans.push_front((shape, plan, buffers));
        }
        Ok(())
    }
}

impl HipTilerSession for HipSession {
    fn page_device(&self) -> Device {
        self.device
    }

    fn page_state(&mut self) -> (&Stream, &mut PageMemory) {
        (&self.stream, &mut self.page_memory)
    }

    fn page_prepared(&self, shape: Shape) -> bool {
        self.plans.iter().any(|entry| entry.0 == shape)
    }

    fn page_prepare(&mut self, shape: Shape) -> Result<()> {
        self.prepare(shape)
    }

    fn page_model_ptrs(&mut self) -> (*mut std::ffi::c_void, *mut std::ffi::c_void) {
        let plan = &mut self.plans.front_mut().expect("prepared GateRV3 HIP plan").1;
        (plan.input_ptr(), plan.output_ptr())
    }

    fn page_enqueue(&mut self) -> Result<()> {
        let stream = &self.stream;
        let plan = &mut self.plans.front_mut().expect("prepared GateRV3 HIP plan").1;
        // SAFETY: The plan and its captured allocations remain live on the session stream.
        unsafe { plan.enqueue(stream) }.map_err(InferError::from)
    }
}

impl Drop for HipSession {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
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
        let resolved = self.model.resolve_with(
            self.model.padded(dims),
            if self.fp32 { 4 } else { 2 },
            !self.fp32 && !self.module.no_matmul(),
            false,
        )?;
        let (free, total) = self.device.memory().map_err(InferError::from)?;
        Ok(MemoryInfo {
            buffer_bytes: self.buffers(dims, &resolved),
            device_free: free as u64,
            device_total: total as u64,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        self.prepare(shape)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let bytes = self.describe(shape)?.input.bytes as usize;
        self.prepare(shape)?;
        self.host.ensure(self.device, bytes, bytes)?;
        self.plans
            .front_mut()
            .expect("prepared HIP graph")
            .1
            .run(
                &self.stream,
                &input[..bytes],
                &mut output[..bytes],
                &mut self.host,
            )
            .map_err(InferError::from)
    }

    #[cfg(feature = "cuda")]
    fn enqueue_device(&mut self, _: Shape, _: u64, _: u64, _: CUstream) -> Result<()> {
        Err(InferError::Unimplemented("CUDA stream enqueue on HIP"))
    }

    fn session_info(&self) -> SessionInfo {
        let mut info = SessionInfo {
            buffer_bytes: [
                if self.fp32 {
                    self.model.weight_bytes as u64 * 2
                } else {
                    self.model.weight_bytes as u64
                },
                0,
                0,
                0,
            ],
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
        variable: bool,
    ) -> Result<()> {
        let plan = plan_page(
            self,
            page.height,
            page.width,
            page.input.len(),
            page.output.len(),
            opts,
            variable,
        )?;
        hip_page::run(self, page, &plan)
    }
}
