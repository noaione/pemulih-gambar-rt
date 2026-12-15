//! Per-shape preparation and the cuDNN plans of the FP32 path.

use std::time::Instant;

use pemulih_gambar_cuda::sys::cudnn::{CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW};
use pemulih_gambar_cuda::{
    ConvGraphSpec, ConvShape, CudaError, CudaGraphExec, CudnnBackendPlan, CudnnConvGraph,
    DeviceBuffer, SiluFusion, cudnn_set_stream, device_used_bytes, device_vram_info,
    memset_d8_async, require_device_memory,
};

use super::memory::SmosrShape;
use super::network::Filter;
use super::{SCALE, SmosrSession};
use crate::error::{InferError, Result};

impl SmosrSession {
    fn prepare_plan(&mut self, filter: Filter, padded: SmosrShape, limit: usize) -> Result<()> {
        let key = [filter.cin, filter.cout, filter.k];
        if self.plans.contains_key(&key) {
            return Ok(());
        }
        let cudnn = self.cudnn_raw()?;
        let graph = CudnnConvGraph::new(
            cudnn,
            &ConvGraphSpec {
                shape: ConvShape {
                    n: padded.n,
                    h: padded.h,
                    w: padded.w,
                    cin: filter.cin,
                    cout: filter.cout,
                    kh: filter.k,
                    kw: filter.k,
                },
                groups: 1,
                io_type: CUDNN_DATA_FLOAT,
                fp16_compute: false,
                layout: CUDNN_TENSOR_NCHW,
                silu: SiluFusion::None,
            },
        )?;
        let Some(chosen) = graph
            .candidates(cudnn, limit, true, false)?
            .into_iter()
            .next()
        else {
            return Err(InferError::InvalidArgument(format!(
                "No cuDNN SMoSR plan for {} to {} channels, kernel {}",
                filter.cin, filter.cout, filter.k
            )));
        };
        self.workspace_bytes = self.workspace_bytes.max(chosen.workspace);
        self.plans.insert(
            key,
            CudnnBackendPlan {
                graph: Some(graph),
                plan: chosen.plan,
                workspace: chosen.workspace,
            },
        );
        Ok(())
    }

    fn prepare_plans(&mut self, padded: SmosrShape) -> Result<()> {
        let dev = self.shared.primary.device;
        let limit = (device_vram_info(dev)?.free_bytes / 2).min(256usize << 20);
        cudnn_set_stream(self.cudnn_raw()?, self.stream.raw())?;
        for filter in self.net.filters().collect::<Vec<_>>() {
            self.prepare_plan(filter, padded, limit)?;
        }
        if self.workspace_bytes > 0 {
            self.workspace = DeviceBuffer::alloc(
                self.shared.primary.context,
                dev,
                self.workspace_bytes,
                "SMoSR workspace",
            )?;
        }
        Ok(())
    }

    fn prepare_inner(&mut self, requested: SmosrShape) -> Result<()> {
        let padded = requested.padded();
        let t0 = Instant::now();
        self.device_used[0] = device_used_bytes()?;
        self.activation_bytes = self.arena_bytes(padded);
        let stage_bytes = if self.graph {
            self.rgb_bytes(requested) * (1 + (SCALE as usize) * (SCALE as usize))
        } else {
            0
        };
        let ctx = self.shared.primary.context;
        require_device_memory(
            self.activation_bytes + stage_bytes,
            "SMoSR shape buffers",
            self.shared.primary.device,
        )?;
        self.arena = DeviceBuffer::alloc_unchecked(ctx, self.activation_bytes, "SMoSR arena")?;
        self.shape = requested;
        self.device_used[1] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        if self.fp32 {
            let t1 = Instant::now();
            self.prepare_plans(padded)?;
            self.setup_ms[1] = t1.elapsed().as_secs_f64() * 1000.0;
        }
        self.device_used[2] = device_used_bytes()?;

        if self.graph {
            let t2 = Instant::now();
            self.ensure_staging()?;
            let in_bytes = self.rgb_bytes(requested);
            memset_d8_async(self.stage_in.as_ptr(), 0, in_bytes, self.stream.raw())?;
            let st_in = self.stage_in.as_ptr();
            let st_out = self.stage_out.as_ptr();
            let stream_raw = self.stream.raw();
            self.forward(st_in, st_out, stream_raw)?;
            self.stream.synchronize()?;
            self.setup_ms[2] = t2.elapsed().as_secs_f64() * 1000.0;

            let t3 = Instant::now();
            // Capture graph into `executable`.
            let stream_raw = self.stream.raw();
            let exec = CudaGraphExec::capture(ctx, stream_raw, || {
                self.forward(st_in, st_out, stream_raw)
                    .map_err(|e| CudaError::Unsupported(e.to_string()))
            })?;
            self.executable = Some(exec);
            self.setup_ms[3] = t3.elapsed().as_secs_f64() * 1000.0;
        }
        self.device_used[3] = device_used_bytes()?;
        Ok(())
    }

    pub(super) fn prepare(&mut self, requested: SmosrShape) -> Result<()> {
        if self.shape == requested {
            return Ok(());
        }
        self.wait()?;
        self.release_shape();
        self.prepare_inner(requested).inspect_err(|_| {
            let _ = self.stream.synchronize();
            self.release_shape();
        })
    }
}
