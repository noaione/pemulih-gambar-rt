//! GateRV3 per-shape runner state: setup, device and host staging, padding and execution entry points.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::time::Instant;

use pemulih_gambar_common::{Digest, ModelFamily};
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUfunction, CUmodule, CUstream};
use pemulih_gambar_cuda::{
    CudaEvent, CudaGraphExec, CudaPlanCache, CudaStream, CudnnBackendPlan, CudnnDescriptor,
    CudnnLegacyConv, DeviceBuffer, GemmChoice, PinnedBuffer, PlanShape, device_used_bytes,
    launch_kernel, memcpy_d_to_d_async, memset_d8_async,
};

use super::network::{GateShape, Op, OpKind, ResolvedModel, TensorGeom};
use super::plan::MatmulPlan;
use super::{PLAN_SCHEMA, STAT_COUNT, SharedResources, THREADS, TILE};
use crate::error::{Result, narrow};
use pemulih_gambar_cuda::cudnn_set_stream;
use pemulih_gambar_cuda::{memcpy_d_to_h_async, memcpy_h_to_d_async};

pub(super) struct ActiveRunner {
    pub(super) context: pemulih_gambar_cuda::sys::cuda::CUcontext,
    pub(super) module: CUmodule,
    pub(super) stream: CudaStream,
    pub(super) timing: [CudaEvent; 2],
    pub(super) weights: CUdeviceptr,
    pub(super) cudnn: pemulih_gambar_cuda::sys::cudnn::CudnnHandle,
    pub(super) blas: pemulih_gambar_cuda::sys::cublaslt::CublasLtHandle,
    pub(super) batch: i32,
    pub(super) height: i32,
    pub(super) width: i32,
    pub(super) fp16: bool,
    pub(super) fp32: bool,
    pub(super) fuse_silu: bool,
    pub(super) tune_projections: bool,
    pub(super) fuse_gate_pool: bool,
    pub(super) fp16_qkv: bool,
    pub(super) fp16_conv_accum: bool,
    io_bytes: usize,
    pub(super) weight_bytes: usize,
    pub(super) arena_bytes: usize,
    pub(super) workspace_bytes: usize,
    pub(super) peak_workspace_bytes: usize,
    pub(super) scratch_limit_bytes: usize,
    pub(super) tuning_arena_cleared: bool,
    pub(super) arena: DeviceBuffer,
    pub(super) scratch: DeviceBuffer,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    host_input: PinnedBuffer,
    host_output: PinnedBuffer,
    pub(super) executable: Option<CudaGraphExec>,
    pub(super) tensors: Vec<TensorGeom>,
    pub(super) conv_ld_in: Vec<i32>,
    pub(super) fused_concat: Vec<bool>,
    pub(super) inplace_inception: Vec<bool>,
    pub(super) conv3x3_fused: Vec<u8>,
    pub(super) ops: Vec<Op>,
    pub(super) addresses: Vec<CUdeviceptr>,
    pub(super) convolutions: BTreeMap<PlanShape, CudnnLegacyConv>,
    pub(super) conv_key_by_op: Vec<Option<PlanShape>>,
    pub(super) matmuls: Vec<Vec<MatmulPlan>>,
    pub(super) gemm_algorithms: BTreeMap<PlanShape, GemmChoice>,
    pub(super) kernels: HashMap<String, CUfunction>,
    pub(super) kernel_by_op: Vec<Option<CUfunction>>,
    pub(super) add_bias: CUfunction,
    pub(super) mean_project: CUfunction,
    pub(super) dynamic_mean_project: Option<CUfunction>,
    pub(super) gate_pool_kernel: Option<CUfunction>,
    pub(super) apply_channel_attention: Option<CUfunction>,
    pub(super) pool_fused: Vec<bool>,
    pub(super) silu_plan: Option<CudnnBackendPlan>,
    /// FP32 convolution plans by shape, and their per-op variant packs.
    pub(super) fp32_convs: BTreeMap<PlanShape, CudnnBackendPlan>,
    pub(super) fp32_bindings: Vec<Option<CudnnDescriptor>>,
    pub(super) silu_sites: Vec<usize>,
    pub(super) silu_bindings: Vec<Option<CudnnDescriptor>>,
    pub(super) fused_silu_count: i32,
    pub(super) timed_plans: i32,
    pub(super) setup_ms: [f64; 4],
    pub(super) startup_used: [u64; 4],
    pub(super) optimization_stats: [i32; STAT_COUNT],
    plan_key: Digest,
    pub(super) plan_cache: CudaPlanCache,
    pub(super) fusion_diagnostic: String,
}

impl ActiveRunner {
    /// Device address of the output tensor, the last one in a resolved model.
    fn output_address(&self) -> CUdeviceptr {
        *self
            .addresses
            .last()
            .expect("a resolved model has input and output tensors")
    }

    fn output_address_mut(&mut self) -> &mut CUdeviceptr {
        self.addresses
            .last_mut()
            .expect("a resolved model has input and output tensors")
    }

    pub(super) fn initialize_shape(
        shared: &SharedResources,
        shape: GateShape,
        cudnn: pemulih_gambar_cuda::sys::cudnn::CudnnHandle,
        blas: pemulih_gambar_cuda::sys::cublaslt::CublasLtHandle,
        resolved: ResolvedModel,
    ) -> Result<Self> {
        let features = shared.features;
        let selected_device = shared.primary.device;
        let context = shared.primary.context;
        let module = shared.module.raw();
        let weights = shared.weights.as_ptr();
        let model = &shared.model;
        let workspace_limit = shared.workspace_limit;

        let stage_start = Instant::now();
        let fp16 = features.fp16;
        let fp32 = features.fp32;
        let fuse_silu = features.fuse_silu && !fp32;
        let tune_projections = features.tune_projections && !fp32;
        let fuse_gate_pool = features.fuse_gate_pool && !fp32;
        let fp16_qkv = !fp16 && !fp32 && features.fp16_qkv;
        let fp16_conv_accum = fp16 && features.fp16_conv_accum;
        let io_bytes = narrow::<u64, usize>(
            shape.rgb_bytes(fp16) / narrow::<i32, u64>(shape.n, "GateRV3 batch")?,
            "GateRV3 tile bytes",
        )?;

        let stream = CudaStream::new_non_blocking(context)?;
        let timing = [
            CudaEvent::new(context, false)?,
            CudaEvent::new(context, false)?,
        ];
        cudnn_set_stream(cudnn, stream.raw())?;

        let mut plan_cache = CudaPlanCache::new(ModelFamily::GateRV3.id(), PLAN_SCHEMA, false);
        let mut plan_key = [0u8; 32];
        if let Some(dir) = &shared.cache
            && !dir.as_os_str().is_empty()
        {
            match Self::compute_plan_key(shared, shape, fp16, fp32, tune_projections, fp16_qkv) {
                Ok(key) => {
                    plan_key = key;
                    plan_cache.open(dir, "gaterv3", &plan_key);
                }
                Err(e) => plan_cache.unavailable(e.to_string()),
            }
        }

        let startup0 = device_used_bytes()?;
        let arena = DeviceBuffer::alloc(
            context,
            selected_device,
            resolved.arena_bytes,
            "activation arena",
        )?;
        let num_tensors = resolved.tensors.len();
        let mut addresses = vec![0u64; num_tensors];
        let arena_ptr = arena.as_ptr();
        for i in 1..(num_tensors - 1) {
            if resolved.alias_target[i] >= 0 {
                addresses[i] = addresses[resolved.alias_target[i] as usize];
            } else if !resolved.skip_alloc[i] {
                addresses[i] = arena_ptr + (resolved.tensors[i].offset as u64) * (shape.n as u64);
            }
        }

        let mut runner = Self {
            context,
            module,
            stream,
            timing,
            weights,
            cudnn,
            blas,
            batch: shape.n,
            height: shape.h,
            width: shape.w,
            fp16,
            fp32,
            fuse_silu,
            tune_projections,
            fuse_gate_pool,
            fp16_qkv,
            fp16_conv_accum,
            io_bytes,
            weight_bytes: model.weight_bytes * if fp32 { 2 } else { 1 },
            arena_bytes: resolved.arena_bytes,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            scratch_limit_bytes: workspace_limit,
            tuning_arena_cleared: false,
            arena,
            scratch: DeviceBuffer::empty(context),
            stage_in: DeviceBuffer::empty(context),
            stage_out: DeviceBuffer::empty(context),
            host_input: PinnedBuffer::alloc(0)?,
            host_output: PinnedBuffer::alloc(0)?,
            executable: None,
            tensors: resolved.tensors,
            conv_ld_in: resolved.conv_ld_in,
            fused_concat: resolved.fused_concat,
            inplace_inception: resolved.inplace_inception,
            conv3x3_fused: Vec::new(),
            ops: model.ops.clone(),
            addresses,
            convolutions: BTreeMap::new(),
            conv_key_by_op: Vec::new(),
            matmuls: Vec::new(),
            gemm_algorithms: BTreeMap::new(),
            kernels: HashMap::new(),
            kernel_by_op: Vec::new(),
            add_bias: CUfunction::NULL,
            mean_project: CUfunction::NULL,
            dynamic_mean_project: None,
            gate_pool_kernel: None,
            apply_channel_attention: None,
            pool_fused: Vec::new(),
            silu_plan: None,
            fp32_convs: BTreeMap::new(),
            fp32_bindings: Vec::new(),
            silu_sites: Vec::new(),
            silu_bindings: Vec::new(),
            fused_silu_count: 0,
            timed_plans: 0,
            setup_ms: [0.0; 4],
            startup_used: [startup0, 0, 0, 0],
            optimization_stats: [0; STAT_COUNT],
            plan_key,
            plan_cache,
            fusion_diagnostic: String::new(),
        };

        runner.finish_setup(features.graph, selected_device, stage_start)?;
        Ok(runner)
    }

    fn finish_setup(&mut self, graph: bool, device: i32, mut stage_start: Instant) -> Result<()> {
        self.startup_used[1] = device_used_bytes()?;
        self.setup_ms[0] = stage_start.elapsed().as_secs_f64() * 1000.0;
        stage_start = Instant::now();

        if self.fp32 {
            self.prepare_fp32()?;
        } else {
            self.prepare()?;
        }
        if self.fuse_silu {
            self.prepare_silu();
        }
        self.stream.synchronize()?;
        self.startup_used[2] = device_used_bytes()?;
        self.setup_ms[1] = stage_start.elapsed().as_secs_f64() * 1000.0;

        stage_start = Instant::now();
        self.scratch = DeviceBuffer::empty(self.context);
        if self.workspace_bytes > 0 {
            self.scratch = DeviceBuffer::alloc(
                self.context,
                device,
                self.workspace_bytes,
                "inference workspace",
            )?;
            self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.workspace_bytes);
        }
        if self.silu_plan.is_some() {
            self.bind_silu();
        }
        if self.fp32 {
            self.bind_fp32()?;
        }

        if graph {
            self.ensure_device_staging(device)?;
            let stream_raw = self.stream.raw();
            memset_d8_async(
                self.addresses[0],
                0,
                self.io_bytes * (self.batch as usize),
                stream_raw,
            )?;
            self.forward(stream_raw)?;
            self.stream.synchronize()?;
            self.setup_ms[2] = stage_start.elapsed().as_secs_f64() * 1000.0;

            stage_start = Instant::now();
            if let Err(err) = self.capture_graph() {
                if self.fused_silu_count == 0 {
                    return Err(err);
                }
                self.executable = None;
                self.disable_fusion(err.to_string());
                self.capture_graph()?;
            }
            self.setup_ms[3] = stage_start.elapsed().as_secs_f64() * 1000.0;
        }
        self.startup_used[3] = device_used_bytes()?;
        let plan_key = self.plan_key;
        self.plan_cache.save(&plan_key);
        Ok(())
    }

    pub(super) const fn variable_pool(&self) -> bool {
        self.height != TILE || self.width != TILE
    }

    pub(super) const fn variable_spatial(channels: i32, tensor: TensorGeom) -> bool {
        let expected = TILE * 32 / channels;
        tensor.h != expected || tensor.w != expected
    }

    pub(super) fn fused_norm(&self, index: usize) -> bool {
        index < self.ops.len()
            && matches!(self.ops[index].kind, OpKind::Rms)
            && self.ops[index].input[1] >= 0
    }

    /// Schedule offsets address the FP16 layout; FP32 weights sit at twice them.
    pub(super) const fn weight_ptr(&self, offset: i32) -> CUdeviceptr {
        if offset < 0 {
            0
        } else {
            self.weights + (offset as u64) * if self.fp32 { 2 } else { 1 }
        }
    }

    pub(super) fn tensor_ptr(&self, id: i32) -> CUdeviceptr {
        if id < 0 {
            0
        } else {
            self.addresses[id as usize]
        }
    }

    pub(super) fn channels(&self, id: i32) -> i32 {
        if id < 0 {
            0
        } else {
            self.tensors[id as usize].c
        }
    }

    fn ensure_device_staging(&mut self, device: i32) -> Result<()> {
        let total = self.io_bytes * (self.batch as usize);
        if self.stage_in.as_ptr() == 0 {
            self.stage_in = DeviceBuffer::alloc(self.context, device, total, "device RGB input")?;
        }
        if self.stage_out.as_ptr() == 0 {
            self.stage_out = DeviceBuffer::alloc(self.context, device, total, "device RGB output")?;
        }
        if !self.addresses.is_empty() {
            self.addresses[0] = self.stage_in.as_ptr();
            *self.output_address_mut() = self.stage_out.as_ptr();
        }
        Ok(())
    }

    fn ensure_host_staging(&mut self) -> Result<()> {
        let total = self.io_bytes * (self.batch as usize);
        if self.host_input.is_empty() {
            self.host_input = PinnedBuffer::alloc(total)?;
        }
        if self.host_output.is_empty() {
            self.host_output = PinnedBuffer::alloc(total)?;
        }
        Ok(())
    }

    fn pad_host(&mut self, shape: GateShape, src_bytes: &[u8]) {
        let elem = if self.fp16 { 2usize } else { 4usize };
        let dst = self.host_input.as_mut_slice();
        let src_w = shape.w as usize;
        let src_h = shape.h as usize;
        let dst_w = self.width as usize;
        let dst_h = self.height as usize;
        let planes = (self.batch as usize) * 3;
        let mut dst_off = 0usize;
        for plane in 0..planes {
            for y in 0..dst_h {
                let row = if y < src_h {
                    y
                } else if dst_h - src_h < src_h {
                    2 * src_h - 2 - y
                } else {
                    src_h - 1
                };
                let row_start = (plane * src_h + row) * src_w * elem;
                let row_bytes = src_w * elem;
                dst[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&src_bytes[row_start..row_start + row_bytes]);
                for x in src_w..dst_w {
                    let col = if dst_w - src_w < src_w {
                        2 * src_w - 2 - x
                    } else {
                        src_w - 1
                    };
                    let s_off = row_start + col * elem;
                    let d_off = dst_off + x * elem;
                    dst[d_off..d_off + elem].copy_from_slice(&src_bytes[s_off..s_off + elem]);
                }
                dst_off += dst_w * elem;
            }
        }
    }

    pub(super) fn run_host(
        &mut self,
        device: i32,
        shape: GateShape,
        pixels: &[u8],
        restored: &mut [u8],
    ) -> Result<()> {
        self.ensure_host_staging()?;
        self.ensure_device_staging(device)?;
        let total = (self.batch as usize) * self.io_bytes;
        if shape.h == self.height && shape.w == self.width {
            self.host_input.as_mut_slice()[..total].copy_from_slice(&pixels[..total]);
        } else {
            self.pad_host(shape, pixels);
        }
        let stream_raw = self.stream.raw();
        let dev_in = self.addresses[0];
        let dev_out = self.output_address();
        memcpy_h_to_d_async(dev_in, &self.host_input.as_slice()[..total], stream_raw)?;
        self.enqueue(stream_raw)?;
        memcpy_d_to_h_async(
            &mut self.host_output.as_mut_slice()[..total],
            dev_out,
            stream_raw,
        )?;
        self.stream.synchronize()?;

        if shape.h == self.height && shape.w == self.width {
            restored[..total].copy_from_slice(&self.host_output.as_slice()[..total]);
        } else {
            let elem = if self.fp16 { 2usize } else { 4usize };
            let src = self.host_output.as_slice();
            let mut dst_off = 0usize;
            for plane in 0..((self.batch as usize) * 3) {
                for y in 0..(shape.h as usize) {
                    let s_off = (plane * (self.height as usize) + y) * (self.width as usize) * elem;
                    let row_bytes = (shape.w as usize) * elem;
                    restored[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&src[s_off..s_off + row_bytes]);
                    dst_off += row_bytes;
                }
            }
        }
        Ok(())
    }

    /// The graph's own RGB buffers, when `shape` needs no padding.
    pub(super) fn device_io(
        &mut self,
        device: i32,
        shape: GateShape,
    ) -> Result<Option<(CUdeviceptr, CUdeviceptr)>> {
        if self.executable.is_none() || shape.h != self.height || shape.w != self.width {
            return Ok(None);
        }
        self.ensure_device_staging(device)?;
        Ok(Some((self.addresses[0], self.output_address())))
    }

    pub(super) fn run_device(
        &mut self,
        device: i32,
        shape: GateShape,
        pixels: CUdeviceptr,
        restored: CUdeviceptr,
        target: CUstream,
    ) -> Result<()> {
        if shape.h == self.height && shape.w == self.width {
            if self.executable.is_some() {
                self.ensure_device_staging(device)?;
                let total = (self.batch as usize) * self.io_bytes;
                if pixels != self.addresses[0] {
                    memcpy_d_to_d_async(self.addresses[0], pixels, total, target)?;
                }
                self.enqueue(target)?;
                if restored != self.output_address() {
                    memcpy_d_to_d_async(restored, self.output_address(), total, target)?;
                }
            } else {
                let saved_in = self.addresses[0];
                let saved_out = self.output_address();
                self.addresses[0] = pixels;
                *self.output_address_mut() = restored;
                let res = self.enqueue(target);
                self.addresses[0] = saved_in;
                *self.output_address_mut() = saved_out;
                res?;
            }
            return Ok(());
        }

        self.ensure_device_staging(device)?;
        let mut dev_in = self.addresses[0];
        let mut dev_out = self.output_address();
        let mut px_ptr = pixels;
        let mut rs_ptr = restored;
        let mut sh = shape.h;
        let mut sw = shape.w;
        let mut ph = self.height;
        let mut pw = self.width;
        let mut padded_elements = self.batch * 3 * self.height * self.width;
        let mut cropped_elements = self.batch * 3 * shape.h * shape.w;
        let pad_k = self.lookup(if self.fp16 { "pad_rgb16" } else { "pad_rgb" })?;
        let crop_k = self.lookup(if self.fp16 { "crop_rgb16" } else { "crop_rgb" })?;
        let mut pad_params: [*mut c_void; 7] = [
            (&mut dev_in as *mut u64).cast(),
            (&mut px_ptr as *mut u64).cast(),
            (&mut sh as *mut i32).cast(),
            (&mut sw as *mut i32).cast(),
            (&mut ph as *mut i32).cast(),
            (&mut pw as *mut i32).cast(),
            (&mut padded_elements as *mut i32).cast(),
        ];
        launch_kernel(
            pad_k,
            target,
            (((padded_elements + THREADS - 1) / THREADS) as u32, 1, 1),
            (THREADS as u32, 1, 1),
            0,
            &mut pad_params,
        )?;
        self.enqueue(target)?;
        let mut crop_params: [*mut c_void; 7] = [
            (&mut rs_ptr as *mut u64).cast(),
            (&mut dev_out as *mut u64).cast(),
            (&mut sh as *mut i32).cast(),
            (&mut sw as *mut i32).cast(),
            (&mut ph as *mut i32).cast(),
            (&mut pw as *mut i32).cast(),
            (&mut cropped_elements as *mut i32).cast(),
        ];
        launch_kernel(
            crop_k,
            target,
            (((cropped_elements + THREADS - 1) / THREADS) as u32, 1, 1),
            (THREADS as u32, 1, 1),
            0,
            &mut crop_params,
        )?;
        Ok(())
    }

    pub(super) fn buffer_sizes(&self) -> [u64; 4] {
        let in_ptr = self.addresses.first().copied().unwrap_or(0);
        let out_ptr = self.addresses.last().copied().unwrap_or(0);
        let io = (if in_ptr != 0 {
            (self.io_bytes as u64) * (self.batch as u64)
        } else {
            0
        }) + (if out_ptr != 0 {
            (self.io_bytes as u64) * (self.batch as u64)
        } else {
            0
        });
        [
            self.weight_bytes as u64,
            self.arena_bytes as u64,
            self.workspace_bytes as u64,
            io,
        ]
    }
}

impl Drop for ActiveRunner {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        self.executable = None;
        self.silu_bindings.clear();
        self.silu_plan = None;
        self.matmuls.clear();
        self.convolutions.clear();
    }
}
