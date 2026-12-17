//! SPAN HIP adapter for the NHWC FP16/mixed path.

use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::ptr;

use pemulih_gambar_common::binary::BinaryReader;
use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::schema::SPAN_CONFIG;
use pemulih_gambar_common::{
    ModelInfo, ModelPackage, Precision, Shape, TilingConstraints, TilingOptions,
};
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_hip::{Device, DeviceBuffer, GraphExec, Kernel, Module, PinnedBuffer, Stream};

use super::memory::{SpanShape, checked_shape};
use super::network::{CONV_1, CONV_2, CONV_CAT, Filter, Network, UPSAMPLER};
use super::{BLOCKS, SCALE};
use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::hip_page::{self, HipTilerSession, PageMemory};
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;

const HALF_CHANNELS: usize = 240;
const FIRST: usize = 0;
const SAVED: usize = 48;
const STATE: usize = 96;
const HIDDEN: usize = 144;
const ACTIVATED: usize = 192;

fn hip_error(error: pemulih_gambar_hip::Error) -> InferError {
    if error.is_out_of_memory() {
        InferError::OutOfMemory(error.to_string())
    } else {
        InferError::InvalidArgument(error.to_string())
    }
}

struct HipPlan {
    // The executable is destroyed before the allocations captured by it.
    graph: GraphExec,
    input: DeviceBuffer,
    output: DeviceBuffer,
    host_input: PinnedBuffer,
    host_output: PinnedBuffer,
    device: Device,
}

impl HipPlan {
    fn input_ptr(&self) -> *mut c_void {
        self.input.as_ptr()
    }

    fn output_ptr(&self) -> *mut c_void {
        self.output.as_ptr()
    }

    unsafe fn enqueue(&mut self, stream: &Stream) -> pemulih_gambar_hip::Result<()> {
        // SAFETY: The caller guarantees the captured allocations stay live.
        unsafe { self.graph.launch(stream) }
    }

    fn capture(session: &mut SpanHipSession, requested: SpanShape) -> Result<Self> {
        let device = session.device;
        let in_bytes = rgb_bytes(session.fp16, requested);
        let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
        let input = DeviceBuffer::new(device, in_bytes).map_err(hip_error)?;
        let output = DeviceBuffer::new(device, out_bytes).map_err(hip_error)?;
        let host_input = PinnedBuffer::new(device, in_bytes).map_err(hip_error)?;
        let host_output = PinnedBuffer::new(device, out_bytes).map_err(hip_error)?;
        let arena = session.arena.as_ref().expect("prepared SPAN HIP arena");
        if session.fp32 {
            let lane_bytes = requested.pixels() * 4;
            let buffer = |channels: usize| arena.at(lane_bytes * channels);
            let (first, saved, state, hidden, activated, projection) = (
                buffer(FIRST),
                buffer(SAVED),
                buffer(STATE),
                buffer(HIDDEN),
                buffer(ACTIVATED),
                buffer(240),
            );
            let filters = session.net.filters;
            let weight = |filter: Filter| session.weights.at(filter.weight);
            let bias = |filter: Filter| session.weights.at(filter.bias);
            let sites = requested.pixels();
            let mut list = Launches::new(&session.module);
            let (h, w, batch) = (requested.h, requested.w, requested.n);
            let push_conv = |list: &mut Launches,
                             out: *mut c_void,
                             out_stride: i32,
                             out_offset: i32,
                             from: *mut c_void,
                             in_stride: i32,
                             in_offset: i32,
                             filter: Filter,
                             activation: i32|
             -> Result<()> {
                let grid = [
                    (sites.div_ceil(64)).max(1) as u32,
                    (filter.cout as usize).div_ceil(32).max(1) as u32,
                    1,
                ];
                let ksize = if filter.taps == 1 { 1i32 } else { 3i32 };
                list.push(
                    "pgrt_f32_conv_nhwc",
                    grid,
                    256,
                    vec![
                        out.into(),
                        from.into(),
                        weight(filter).into(),
                        bias(filter).into(),
                        batch.into(),
                        h.into(),
                        w.into(),
                        filter.cin.into(),
                        filter.cout.into(),
                        ksize.into(),
                        ksize.into(),
                        1i32.into(),
                        in_stride.into(),
                        in_offset.into(),
                        out_stride.into(),
                        out_offset.into(),
                        activation.into(),
                    ],
                )
            };
            list.push(
                "span_pack_rgb_f32",
                [((sites * 3).div_ceil(256)).max(1) as u32, 1, 1],
                256,
                vec![
                    activated.into(),
                    input.as_ptr().into(),
                    batch.into(),
                    h.into(),
                    w.into(),
                ],
            )?;
            push_conv(&mut list, first, 48, 0, activated, 3, 0, filters[CONV_1], 0)?;
            for i in 0..BLOCKS {
                let (out, from) = match i {
                    0 => (saved, first),
                    1 => (state, saved),
                    _ => (state, state),
                };
                let f = [
                    filters[CONV_1 + 1 + 3 * i],
                    filters[CONV_1 + 2 + 3 * i],
                    filters[CONV_1 + 3 + 3 * i],
                ];
                push_conv(&mut list, hidden, 48, 0, from, 48, 0, f[0], 1)?;
                push_conv(&mut list, activated, 48, 0, hidden, 48, 0, f[1], 1)?;
                push_conv(&mut list, projection, 48, 0, activated, 48, 0, f[2], 0)?;
                list.push(
                    "span_gate_f32",
                    [((sites * 48).div_ceil(256)).max(1) as u32, 1, 1],
                    256,
                    vec![
                        out.into(),
                        projection.into(),
                        from.into(),
                        (48i32).into(),
                        (sites as i32).into(),
                    ],
                )?;
            }
            push_conv(
                &mut list,
                activated,
                48,
                0,
                state,
                48,
                0,
                filters[CONV_2],
                0,
            )?;
            list.push(
                "span_mix_f32",
                [((sites * 48).div_ceil(256)).max(1) as u32, 1, 1],
                256,
                vec![
                    state.into(),
                    first.into(),
                    weight(filters[CONV_CAT]).into(),
                    bias(filters[CONV_CAT]).into(),
                    activated.into(),
                    saved.into(),
                    hidden.into(),
                    (sites as i32).into(),
                ],
            )?;
            push_conv(
                &mut list,
                projection,
                48,
                0,
                state,
                48,
                0,
                filters[UPSAMPLER],
                0,
            )?;
            list.push(
                "span_shuffle_f32",
                [((sites * 12).div_ceil(256)).max(1) as u32, 1, 1],
                256,
                vec![
                    output.as_ptr().into(),
                    projection.into(),
                    batch.into(),
                    h.into(),
                    w.into(),
                    48i32.into(),
                ],
            )?;
            let graph = session
                .stream
                .capture(|stream| list.enqueue(stream))
                .map_err(hip_error)?;
            return Ok(Self {
                graph,
                input,
                output,
                host_input,
                host_output,
                device,
            });
        }
        let lane_bytes = requested.pixels() * 2;
        let buffer = |channels: usize| arena.at(lane_bytes * channels);
        let (first, saved, state, hidden, activated) = (
            buffer(FIRST),
            buffer(SAVED),
            buffer(STATE),
            buffer(HIDDEN),
            buffer(ACTIVATED),
        );
        let filters = session.net.filters;
        let weight = |filter: Filter| session.weights.at(filter.weight);
        let bias = |filter: Filter| session.weights.at(filter.bias);
        let (h, w, batch) = (requested.h, requested.w, requested.n);
        let sites = requested.pixels();
        let no_matmul = session.module.no_matmul();
        const SPAN_TILE_H: u32 = 16;
        let conv_threads = if no_matmul { 128u32 } else { SPAN_TILE_H * 32 };
        let conv_grid = || {
            if no_matmul {
                [sites.div_ceil(64) as u32, 2, 1]
            } else {
                [
                    (requested.w as u32).div_ceil(16),
                    (requested.h as u32).div_ceil(SPAN_TILE_H),
                    requested.n as u32,
                ]
            }
        };
        let (tail_grid, tail_threads) = if no_matmul {
            (sites.div_ceil(256) as u32, 256)
        } else {
            (sites.div_ceil(128) as u32, 256)
        };
        let mut list = Launches::new(&session.module);

        let pack = if session.fp16 { "pack_f16" } else { "pack_f32" };
        list.push(
            pack,
            [sites.div_ceil(256) as u32, 1, 1],
            256,
            vec![
                activated.into(),
                input.as_ptr().into(),
                (h * w).into(),
                (sites as i32).into(),
            ],
        )?;
        list.push(
            "conv_rgb",
            conv_grid(),
            conv_threads,
            vec![
                first.into(),
                activated.into(),
                weight(filters[CONV_1]).into(),
                bias(filters[CONV_1]).into(),
                h.into(),
                w.into(),
                batch.into(),
            ],
        )?;
        for i in 0..BLOCKS {
            let (out, from) = match i {
                0 => (saved, first),
                1 => (state, saved),
                _ => (state, state),
            };
            let f = [
                filters[CONV_1 + 1 + 3 * i],
                filters[CONV_1 + 2 + 3 * i],
                filters[CONV_1 + 3 + 3 * i],
            ];
            list.push(
                "conv_silu",
                conv_grid(),
                conv_threads,
                vec![
                    hidden.into(),
                    from.into(),
                    weight(f[0]).into(),
                    bias(f[0]).into(),
                    h.into(),
                    w.into(),
                    batch.into(),
                ],
            )?;
            list.push(
                "conv_silu",
                conv_grid(),
                conv_threads,
                vec![
                    activated.into(),
                    hidden.into(),
                    weight(f[1]).into(),
                    bias(f[1]).into(),
                    h.into(),
                    w.into(),
                    batch.into(),
                ],
            )?;
            list.push(
                "conv_gate",
                conv_grid(),
                conv_threads,
                vec![
                    out.into(),
                    activated.into(),
                    weight(f[2]).into(),
                    bias(f[2]).into(),
                    from.into(),
                    h.into(),
                    w.into(),
                    batch.into(),
                ],
            )?;
        }
        list.push(
            "conv_mix",
            conv_grid(),
            conv_threads,
            vec![
                activated.into(),
                state.into(),
                weight(filters[CONV_2]).into(),
                bias(filters[CONV_2]).into(),
                first.into(),
                saved.into(),
                hidden.into(),
                h.into(),
                w.into(),
                batch.into(),
            ],
        )?;
        let tail = if session.fp16 {
            "conv_tail_f16"
        } else {
            "conv_tail_f32"
        };
        list.push(
            tail,
            [tail_grid, 1, 1],
            tail_threads,
            vec![
                output.as_ptr().into(),
                activated.into(),
                weight(filters[UPSAMPLER]).into(),
                bias(filters[UPSAMPLER]).into(),
                h.into(),
                w.into(),
                batch.into(),
            ],
        )?;

        let graph = session
            .stream
            .capture(|stream| list.enqueue(stream))
            .map_err(hip_error)?;
        Ok(Self {
            graph,
            input,
            output,
            host_input,
            host_output,
            device,
        })
    }

    fn run(&mut self, stream: &Stream, input: &[u8], output: &mut [u8]) -> Result<()> {
        self.device.select().map_err(hip_error)?;
        // SAFETY: The graph and copies are on one stream. The caller drained the
        // stream, and the buffers and module outlive the submitted work.
        unsafe {
            self.host_input.write(input);
            let status = stream
                .upload(&mut self.input, &self.host_input)
                .and_then(|()| self.graph.launch(stream))
                .and_then(|()| stream.download(&mut self.host_output, &self.output));
            let synchronized = stream.synchronize();
            status.map_err(hip_error)?;
            synchronized.map_err(hip_error)?;
            self.host_output.read(output);
        }
        Ok(())
    }
}

pub(super) struct SpanHipSession {
    // Graphs retain the arena, leaf buffers, weights, and module addresses,
    // so the plans must be released before any of them.
    plans: VecDeque<(Shape, SpanShape, HipPlan, [u64; 4])>,
    arena: Option<DeviceBuffer>,
    page_memory: PageMemory,
    stream: Stream,
    net: Network,
    weights: DeviceBuffer,
    module: Module,
    device: Device,
    fp16: bool,
    fp32: bool,
}

fn rgb_bytes(fp16: bool, shape: SpanShape) -> usize {
    shape.pixels() * 3 * if fp16 { 2 } else { 4 }
}

fn arena_bytes(shape: SpanShape, fp32: bool) -> usize {
    if fp32 {
        shape.pixels() * 288 * 4
    } else {
        shape.pixels() * HALF_CHANNELS * 2
    }
}

pub(in crate::kernels) fn open(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    if !matches!(
        options.precision,
        Precision::Fp16 | Precision::Mixed | Precision::Fp32
    ) {
        return Err(InferError::InvalidArgument(
            "SPAN HIP requires FP16, mixed, or FP32 precision".into(),
        ));
    }
    if package.schema != 1 {
        return Err(InferError::InvalidArgument(
            "Unsupported SPAN model payload version".into(),
        ));
    }
    let mut arch = BinaryReader::new(package.section(1));
    for expected in SPAN_CONFIG {
        if arch.read_u32()? != expected {
            return Err(InferError::InvalidArgument(
                "Unsupported SPAN architecture".into(),
            ));
        }
    }
    let data = package.section(3);
    let source = Network::source();
    if !arch.is_empty()
        || !package.section(2).is_empty()
        || package.section(4).len() != 32
        || data.len() != source.bytes
    {
        return Err(InferError::InvalidArgument(
            "Invalid SPAN metadata or weights".into(),
        ));
    }
    if let Some(name) = options.kernel_options.keys().next() {
        return Err(InferError::InvalidArgument(format!(
            "Invalid SPAN kernel option: {name}"
        )));
    }
    let fp32 = options.precision == Precision::Fp32;
    let (net, packed) = if fp32 {
        (source.clone(), data.to_vec())
    } else {
        let net = Network::half();
        let packed = net.hip_weights(&source, data)?;
        (net, packed)
    };
    let device = Device::open(options.device_id).map_err(hip_error)?;
    let module = Module::span(device).map_err(hip_error)?;
    let mut weights = DeviceBuffer::new(device, net.bytes).map_err(hip_error)?;
    weights.upload(&packed).map_err(hip_error)?;
    let stream = Stream::new(device).map_err(hip_error)?;
    Ok(Box::new(SpanHipSession {
        plans: VecDeque::new(),
        arena: None,
        page_memory: PageMemory::default(),
        stream,
        net,
        weights,
        module,
        device,
        fp16: options.precision == Precision::Fp16,
        fp32,
    }))
}

impl SpanHipSession {
    fn prepare(&mut self, shape: Shape) -> Result<SpanShape> {
        let requested = checked_shape(shape)?;
        if let Some(index) = self.plans.iter().position(|entry| entry.0 == shape) {
            let entry = self.plans.remove(index).expect("cached plan index");
            self.plans.push_front(entry);
            return Ok(requested);
        }
        self.stream.synchronize().map_err(hip_error)?;
        let bytes = arena_bytes(requested, self.fp32);
        if self
            .arena
            .as_ref()
            .is_none_or(|arena| arena.capacity() < bytes)
        {
            // Captured graphs bind the arena address.
            self.plans.clear();
            self.arena = None;
            self.arena = Some(DeviceBuffer::new(self.device, bytes).map_err(hip_error)?);
        }
        if self.plans.len() == 2 {
            self.plans.pop_back();
        }
        let plan = HipPlan::capture(self, requested)?;
        let io =
            (rgb_bytes(self.fp16, requested) * (1 + (SCALE as usize) * (SCALE as usize))) as u64;
        let buffers = [self.net.bytes as u64, bytes as u64, 0, io];
        self.plans.push_front((shape, requested, plan, buffers));
        Ok(requested)
    }
}

impl Drop for SpanHipSession {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

impl HipTilerSession for SpanHipSession {
    fn page_device(&self) -> Device {
        self.device
    }

    fn page_stream(&self) -> &Stream {
        &self.stream
    }

    fn page_prepared(&self, shape: Shape) -> bool {
        self.plans.iter().any(|entry| entry.0 == shape)
    }

    fn page_prepare(&mut self, shape: Shape) -> Result<()> {
        self.prepare(shape).map(|_| ())
    }

    fn page_sync(&mut self) -> Result<()> {
        self.stream.synchronize().map_err(hip_error)
    }

    fn page_model_ptrs(&mut self) -> (*mut c_void, *mut c_void) {
        let plan = &mut self.plans.front_mut().expect("prepared SPAN HIP plan").2;
        (plan.input_ptr(), plan.output_ptr())
    }

    fn page_enqueue(&mut self) -> Result<()> {
        let stream = &self.stream;
        let plan = &mut self.plans.front_mut().expect("prepared SPAN HIP plan").2;
        // SAFETY: The plan and its captured allocations remain live on the session stream.
        unsafe { plan.enqueue(stream) }.map_err(hip_error)
    }

    fn page_launch(
        &self,
        name: &std::ffi::CStr,
        grid: [u32; 3],
        args: &mut [*mut c_void],
    ) -> Result<()> {
        let kernel = self.module.kernel(name).map_err(hip_error)?;
        // SAFETY: Tiling dispatches match the shared kernel signatures and buffers
        // remain live until the stream drains.
        unsafe { self.stream.launch(kernel, grid, [256, 1, 1], args) }.map_err(hip_error)
    }

    fn take_page_arena(&mut self, bytes: usize) -> Result<DeviceBuffer> {
        if let Some(arena) = self.page_memory.arena.take()
            && arena.capacity() >= bytes
        {
            return Ok(arena);
        }
        DeviceBuffer::new(self.device, bytes).map_err(hip_error)
    }

    fn take_page_host(&mut self, bytes: usize) -> Result<PinnedBuffer> {
        if let Some(host) = self.page_memory.host.take()
            && host.capacity() >= bytes
        {
            return Ok(host);
        }
        PinnedBuffer::new(self.device, bytes).map_err(hip_error)
    }

    fn restore_page_memory(&mut self, memory: PageMemory) {
        self.page_memory = memory;
    }
}

impl KernelSession for SpanHipSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "span",
            scale: SCALE as u32,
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
        let dtype = if self.fp16 {
            Dtype::Float16
        } else {
            Dtype::Float32
        };
        IoDesc {
            input: TensorDesc {
                name: "input",
                shape: Shape::nchw(0, 3, 0, 0),
                dtype,
                bytes: 0,
            },
            output: TensorDesc {
                name: "output",
                shape: Shape::nchw(0, 3, 0, 0),
                dtype,
                bytes: 0,
            },
        }
    }

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        let input = checked_shape(shape)?;
        let mut io = self.tensors();
        io.input.shape = shape;
        io.input.bytes = rgb_bytes(self.fp16, input) as u64;
        io.output.shape = SpanShape {
            n: input.n,
            h: input.h * SCALE,
            w: input.w * SCALE,
        }
        .nchw();
        io.output.bytes = io.input.bytes * (SCALE as u64) * (SCALE as u64);
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let input = checked_shape(shape)?;
        let (free, total) = self.device.memory().map_err(hip_error)?;
        let io = if self.plans.front().is_some_and(|entry| entry.0 == shape) {
            (rgb_bytes(self.fp16, input) * (1 + (SCALE as usize) * (SCALE as usize))) as u64
        } else {
            0
        };
        Ok(MemoryInfo {
            buffer_bytes: [
                self.net.bytes as u64,
                arena_bytes(input, self.fp32) as u64,
                0,
                io,
            ],
            device_free: free as u64,
            device_total: total as u64,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        self.prepare(shape).map(|_| ())
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let requested = self.prepare(shape)?;
        let in_bytes = rgb_bytes(self.fp16, requested);
        let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
        let entry = self.plans.front_mut().expect("prepared SPAN HIP plan");
        entry
            .2
            .run(&self.stream, &input[..in_bytes], &mut output[..out_bytes])
    }

    fn enqueue_device(&mut self, _: Shape, _: u64, _: u64, _: CUstream) -> Result<()> {
        Err(InferError::Unimplemented("CUDA stream enqueue on HIP"))
    }

    fn session_info(&self) -> SessionInfo {
        let mut info = SessionInfo {
            cache_status: CacheStatus::Disabled,
            buffer_bytes: [self.net.bytes as u64, 0, 0, 0],
            ..Default::default()
        };
        if let Some((shape, _, _, buffers)) = self.plans.front() {
            info.prepared_input = Some(*shape);
            info.buffer_bytes = *buffers;
        }
        info
    }

    fn kernel_message(&self) -> String {
        if self.fp32 {
            "SPAN NHWC FP32 (HIP)".into()
        } else if self.fp16 {
            "SPAN NHWC FP16 (HIP)".into()
        } else {
            "SPAN NHWC mixed precision (HIP)".into()
        }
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
        hip_page::run(self, page, &plan)
    }
}

enum Arg {
    Address(*mut c_void),
    Int(i32),
}

impl From<*mut c_void> for Arg {
    fn from(value: *mut c_void) -> Self {
        Self::Address(value)
    }
}

impl From<i32> for Arg {
    fn from(value: i32) -> Self {
        Self::Int(value)
    }
}

impl Arg {
    fn as_param(&mut self) -> *mut c_void {
        match self {
            Self::Address(value) => ptr::from_mut(value).cast(),
            Self::Int(value) => ptr::from_mut(value).cast(),
        }
    }
}

struct Launch<'module> {
    kernel: Kernel<'module>,
    grid: [u32; 3],
    threads: u32,
    args: Vec<Arg>,
}

struct Launches<'module> {
    module: &'module Module,
    kernels: std::collections::HashMap<String, Kernel<'module>>,
    dispatches: Vec<Launch<'module>>,
}

impl<'module> Launches<'module> {
    fn new(module: &'module Module) -> Self {
        Self {
            module,
            kernels: std::collections::HashMap::new(),
            dispatches: Vec::new(),
        }
    }

    fn push(&mut self, name: &str, grid: [u32; 3], threads: u32, args: Vec<Arg>) -> Result<()> {
        let kernel = if let Some(&kernel) = self.kernels.get(name) {
            kernel
        } else {
            let symbol = CString::new(name).expect("SPAN kernel symbol");
            let kernel = self.module.kernel(&symbol).map_err(hip_error)?;
            self.kernels.insert(name.into(), kernel);
            kernel
        };
        self.dispatches.push(Launch {
            kernel,
            grid,
            threads,
            args,
        });
        Ok(())
    }

    fn enqueue(&mut self, stream: &Stream) -> pemulih_gambar_hip::Result<()> {
        let mut params = Vec::new();
        for launch in &mut self.dispatches {
            params.clear();
            params.extend(launch.args.iter_mut().map(Arg::as_param));
            // SAFETY: Every launch matches its declared kernel signature and the
            // captured allocations stay live for the lifetime of the graph.
            unsafe {
                stream.launch(
                    launch.kernel,
                    launch.grid,
                    [launch.threads, 1, 1],
                    &mut params,
                )
            }?;
        }
        Ok(())
    }
}
