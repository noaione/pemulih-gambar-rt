//! Shape preparation, MetaFormer/latent blocks, forward pass, and graph capture.

use std::time::Instant;

use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::{
    CudaError, CudaGraphExec, DeviceBuffer, device_used_bytes, memcpy_d_to_d_async,
    memset_d8_async, require_device_memory,
};

use super::layers::{PixelNorm, Projection};
use super::network::{Latent, Level, Meta};
use super::{GaterShape, Gaterv2Session, KernelFn, THREADS};
use crate::error::{Result, narrow};
use crate::kernels::ConvDims;
use pemulih_gambar_cuda::cudnn_set_stream;

#[derive(Clone, Copy, Default)]
struct NextNorm {
    scale: usize,
    offset: usize,
    present: bool,
}

/// Activation buffers and plane size that a run of MetaFormer blocks updates.
#[derive(Clone, Copy)]
struct BlockIo {
    x: CUdeviceptr,
    expanded: CUdeviceptr,
    h: i32,
    w: i32,
}

impl Gaterv2Session {
    fn bind_stream(&self, target: CUstream) -> Result<()> {
        cudnn_set_stream(self.cudnn_raw(), target)?;
        Ok(())
    }

    fn prepare(&mut self, shape: GaterShape) -> Result<()> {
        let p = self.padded(shape);
        if self.prepared == p {
            return Ok(());
        }
        self.wait()?;
        self.release_shape();
        let res = self.prepare_inner(p);
        if res.is_err() {
            let _ = self.stream.synchronize();
            self.release_shape();
        }
        res
    }

    fn prepare_inner(&mut self, p: GaterShape) -> Result<()> {
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;

        let t0 = Instant::now();
        self.startup_used[0] = device_used_bytes()?;
        let n = p.n as u64;
        let pixels = (p.h as u64) * (p.w as u64);
        self.total_elements(p)?;
        let local_bytes = self.local_part_bytes_for(p);
        let mult_bytes = self.multiplier_bytes_for(p);
        let stage_bytes = n * 3 * pixels * self.io_element();
        let total_shape = self.arena_bytes_for(p).max(256)
            + local_bytes.max(256)
            + mult_bytes.max(256)
            + 2 * stage_bytes;
        let total_shape: usize = narrow(total_shape, "GateRV2 shape buffer bytes")?;
        require_device_memory(total_shape, "GateRV2 shape buffers", dev)?;

        let stream_raw = self.stream.raw();
        self.allocate_activations(p, stream_raw)?;
        self.prepared = p;
        // `total_shape` fits `usize`, and each of these is a part of it.
        let local_len: usize = narrow(local_bytes, "GateRV2 local_part bytes")?;
        let mult_len: usize = narrow(mult_bytes, "GateRV2 multiplier bytes")?;
        let stage_len: usize = narrow(stage_bytes, "GateRV2 staging bytes")?;
        self.local_part = DeviceBuffer::alloc(ctx, dev, local_len.max(256), "GateRV2 local_part")?;
        self.activation_bytes += local_len;
        self.multiplier = DeviceBuffer::alloc(ctx, dev, mult_len.max(256), "GateRV2 multiplier")?;
        self.activation_bytes += mult_len;
        self.io_bytes = stage_bytes;
        self.stage_in = DeviceBuffer::alloc(ctx, dev, stage_len, "GateRV2 staging input")?;
        self.stage_out = DeviceBuffer::alloc(ctx, dev, stage_len, "GateRV2 staging output")?;
        memset_d8_async(self.stage_in.as_ptr(), 0, stage_len, stream_raw)?;
        self.request = p;
        self.startup_used[1] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        self.load_plan_cache(p);
        self.bind_stream(stream_raw)?;
        self.input_rgb = self.stage_in.as_ptr();
        self.output_rgb = self.stage_out.as_ptr();
        self.forward(stream_raw)?;
        self.stream.synchronize()?;
        self.startup_used[2] = device_used_bytes()?;
        let plan_key = self.plan_key;
        self.plan_cache.save(&plan_key);
        let ws_bytes = self.workspace_bytes;
        self.resize_workspace(ws_bytes)?;
        self.setup_ms[1] = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        self.forward(stream_raw)?;
        self.stream.synchronize()?;
        self.setup_ms[2] = t2.elapsed().as_secs_f64() * 1000.0;

        let t3 = Instant::now();
        if self.use_graph {
            let exec = CudaGraphExec::capture(ctx, stream_raw, || {
                self.forward(stream_raw)
                    .map_err(|e| CudaError::Unsupported(e.to_string()))
            })?;
            self.executable = Some(exec);
        } else {
            self.stage_in = DeviceBuffer::empty(ctx);
            self.stage_out = DeviceBuffer::empty(ctx);
            self.input_rgb = 0;
            self.output_rgb = 0;
        }
        self.setup_ms[3] = t3.elapsed().as_secs_f64() * 1000.0;
        self.startup_used[3] = device_used_bytes()?;
        Ok(())
    }

    pub(super) fn prepare_exact(&mut self, shape: GaterShape) -> Result<()> {
        self.prepare(shape)?;
        if self.request != shape && self.executable.is_some() {
            self.wait()?;
            let t3 = Instant::now();
            self.executable = None;
            self.request = shape;
            self.input_rgb = self.stage_in.as_ptr();
            self.output_rgb = self.stage_out.as_ptr();
            let stream_raw = self.stream.raw();
            self.bind_stream(stream_raw)?;
            let exec = CudaGraphExec::capture(self.shared.primary.context, stream_raw, || {
                self.forward(stream_raw)
                    .map_err(|e| CudaError::Unsupported(e.to_string()))
            })?;
            self.executable = Some(exec);
            self.setup_ms[3] = t3.elapsed().as_secs_f64() * 1000.0;
            self.startup_used[3] = device_used_bytes()?;
        }
        Ok(())
    }

    fn first_norm(level: &Level) -> NextNorm {
        match level.blocks.first() {
            Some(m) => NextNorm {
                scale: m.norm_scale,
                offset: m.norm_offset,
                present: true,
            },
            None => NextNorm::default(),
        }
    }

    fn meta(&mut self, stream: CUstream, m: Meta, io: BlockIo, next: NextNorm) -> Result<()> {
        let BlockIo { x, expanded, h, w } = io;

        let n = self.prepared.n;
        let dim = m.dim;
        let pixels = h * w;
        let rows = n * pixels;
        let hidden = 3 * dim / 2;
        let dim32 = dim == 32;

        self.gemm(
            stream,
            &Projection {
                out: expanded,
                input: self.norm,
                input_stride: dim,
                cin: dim,
                cout: 2 * dim,
                rows,
                weight_idx: m.expand_w,
                bias_idx: m.expand_b,
                fp32_output: false,
                fp32_compute: false,
            },
        )?;

        let grid = Self::gate_grid(dim, h, w, n);
        let mut tiles: i32 = narrow(grid.0 * grid.1, "GateRV2 gate tile count")?;
        {
            let mut g_ptr = self.gated;
            let mut lp_ptr = self.local_part.as_ptr();
            let mut ex_ptr = expanded;
            let mut lw = self.param(m.local_w)?;
            let mut lb = self.param(m.local_b)?;
            let mut dim_arg = dim;
            let mut h_arg = h;
            let mut w_arg = w;
            self.launch3(
                stream,
                if dim32 {
                    KernelFn::LocalGate32
                } else {
                    KernelFn::LocalGate
                },
                grid,
                THREADS as u32,
                &mut [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut lp_ptr as *mut u64).cast(),
                    (&mut ex_ptr as *mut u64).cast(),
                    (&mut lw as *mut u64).cast(),
                    (&mut lb as *mut u64).cast(),
                    (&mut dim_arg as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                ],
            )?;
        }
        {
            let mut mul_ptr = self.multiplier.as_ptr();
            let mut lp_ptr = self.local_part.as_ptr();
            let mut sw = self.param(m.sca_w)?;
            let mut sb = self.param(m.sca_b)?;
            let mut g0 = self.param(m.gamma0)?;
            let mut dim_arg = dim;
            let mut px_arg = pixels;
            self.launch3(
                stream,
                KernelFn::PoolProject,
                (n as u32, ((dim + 7) / 8) as u32, 1),
                THREADS as u32,
                &mut [
                    (&mut mul_ptr as *mut u64).cast(),
                    (&mut lp_ptr as *mut u64).cast(),
                    (&mut sw as *mut u64).cast(),
                    (&mut sb as *mut u64).cast(),
                    (&mut g0 as *mut u64).cast(),
                    (&mut dim_arg as *mut i32).cast(),
                    (&mut tiles as *mut i32).cast(),
                    (&mut px_arg as *mut i32).cast(),
                ],
            )?;
        }
        self.pixel_norm(
            stream,
            &PixelNorm {
                mode: if dim32 {
                    KernelFn::NormScaled32
                } else {
                    KernelFn::NormScaled
                },
                out_x: x,
                out_norm: self.norm,
                a: self.gated,
                b: x,
                vec: self.multiplier.as_ptr(),
                scale_idx: m.glob_scale,
                offset_idx: m.glob_offset,
                channels: dim,
                pixels,
                width: w,
            },
        )?;

        self.gemm(
            stream,
            &Projection {
                out: expanded,
                input: self.norm,
                input_stride: dim,
                cin: dim,
                cout: 2 * hidden,
                rows,
                weight_idx: m.fc1_w,
                bias_idx: m.fc1_b,
                fp32_output: false,
                fp32_compute: false,
            },
        )?;

        let gate_vectors = rows * (hidden / 8);
        let mut g_ptr = self.gated;
        let mut ex_ptr = expanded;
        let mut sq_w = self.param(m.square_w)?;
        let mut sq_b = self.param(m.square_b)?;
        let mut rw_w = self.param(m.row_w)?;
        let mut rw_b = self.param(m.row_b)?;
        let mut cl_w = self.param(m.column_w)?;
        let mut cl_b = self.param(m.column_b)?;
        if dim32 {
            let mut h_arg = h;
            let mut w_arg = w;
            self.elementwise(
                stream,
                KernelFn::InceptionGate32,
                gate_vectors,
                &mut [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut ex_ptr as *mut u64).cast(),
                    (&mut sq_w as *mut u64).cast(),
                    (&mut sq_b as *mut u64).cast(),
                    (&mut rw_w as *mut u64).cast(),
                    (&mut rw_b as *mut u64).cast(),
                    (&mut cl_w as *mut u64).cast(),
                    (&mut cl_b as *mut u64).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                ],
            )?;
        } else if dim % 64 == 0 {
            let branch_vectors = u64::from(rows as u32) * u64::from((dim / 64) as u32);
            let mut direct: u32 = narrow(
                (9 * branch_vectors).div_ceil(THREADS as u64),
                "GateRV2 inception grid",
            )?;
            let mut branch: u32 = narrow(
                branch_vectors.div_ceil(THREADS as u64),
                "GateRV2 inception grid",
            )?;
            let mut dim_arg = dim;
            let mut h_arg = h;
            let mut w_arg = w;
            let mut rows_arg = rows;
            self.launch3(
                stream,
                KernelFn::InceptionAligned,
                (direct + 3 * branch, 1, 1),
                THREADS as u32,
                &mut [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut ex_ptr as *mut u64).cast(),
                    (&mut sq_w as *mut u64).cast(),
                    (&mut sq_b as *mut u64).cast(),
                    (&mut rw_w as *mut u64).cast(),
                    (&mut rw_b as *mut u64).cast(),
                    (&mut cl_w as *mut u64).cast(),
                    (&mut cl_b as *mut u64).cast(),
                    (&mut dim_arg as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                    (&mut rows_arg as *mut i32).cast(),
                    (&mut direct as *mut u32).cast(),
                    (&mut branch as *mut u32).cast(),
                ],
            )?;
        } else {
            let mut dim_arg = dim;
            let mut h_arg = h;
            let mut w_arg = w;
            self.elementwise(
                stream,
                KernelFn::InceptionGate,
                gate_vectors,
                &mut [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut ex_ptr as *mut u64).cast(),
                    (&mut sq_w as *mut u64).cast(),
                    (&mut sq_b as *mut u64).cast(),
                    (&mut rw_w as *mut u64).cast(),
                    (&mut rw_b as *mut u64).cast(),
                    (&mut cl_w as *mut u64).cast(),
                    (&mut cl_b as *mut u64).cast(),
                    (&mut dim_arg as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                ],
            )?;
        }

        self.gemm(
            stream,
            &Projection {
                out: expanded,
                input: self.gated,
                input_stride: hidden,
                cin: hidden,
                cout: dim,
                rows,
                weight_idx: m.fc2_w,
                bias_idx: m.fc2_b,
                fp32_output: false,
                fp32_compute: false,
            },
        )?;
        let finish = if dim32 {
            if next.present {
                KernelFn::NormMish32
            } else {
                KernelFn::Mish32
            }
        } else {
            KernelFn::NormMish
        };
        let gamma1 = self.param(m.gamma1)?;
        self.pixel_norm(
            stream,
            &PixelNorm {
                mode: finish,
                out_x: x,
                out_norm: if next.present { self.norm } else { 0 },
                a: expanded,
                b: x,
                vec: gamma1,
                scale_idx: next.scale,
                offset_idx: next.offset,
                channels: dim,
                pixels,
                width: w,
            },
        )
    }

    fn latent(&mut self, stream: CUstream, block: Latent, next: NextNorm) -> Result<()> {
        let expanded = self.projected[self.arch.levels];
        let n = self.prepared.n;
        let dim = self.arch.latent_dim();
        let keys = self.arch.keys();
        let t = self.tokens();
        let rows = n * t;
        let hidden = 3 * dim / 2;
        let stride = 2 * keys + dim;

        self.gemm(
            stream,
            &Projection {
                out: expanded,
                input: self.norm,
                input_stride: dim,
                cin: dim,
                cout: 2 * dim,
                rows,
                weight_idx: block.fc1_w,
                bias_idx: block.fc1_b,
                fp32_output: false,
                fp32_compute: false,
            },
        )?;
        self.gemm(
            stream,
            &Projection {
                out: self.qkv,
                input: self.norm,
                input_stride: dim,
                cin: dim,
                cout: stride,
                rows,
                weight_idx: block.qkv_w,
                bias_idx: block.qkv_b,
                fp32_output: true,
                fp32_compute: false,
            },
        )?;

        let parts = self.chunks();
        let slices = ((dim + 63) / 64) as u32;
        if parts == 1 {
            let mut qkv = self.qkv;
            let mut ks = self.key_sum;
            let mut vs = self.value_sum;
            let mut mat = self.matrix;
            let mut k_arg = keys;
            let mut v_arg = dim;
            let mut t_arg = t;
            let mut eps = self.arch.eps;
            let mut final_sums = 1i32;
            self.launch3(
                stream,
                KernelFn::AttentionPrepare,
                (1, n as u32, slices),
                THREADS as u32,
                &mut [
                    (&mut qkv as *mut u64).cast(),
                    (&mut ks as *mut u64).cast(),
                    (&mut vs as *mut u64).cast(),
                    (&mut mat as *mut u64).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut v_arg as *mut i32).cast(),
                    (&mut t_arg as *mut i32).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut final_sums as *mut i32).cast(),
                ],
            )?;
        } else {
            {
                let mut qkv = self.qkv;
                let mut kp = self.key_part;
                let mut vp = self.value_part;
                let mut mp = self.matrix_part;
                let mut k_arg = keys;
                let mut v_arg = dim;
                let mut t_arg = t;
                let mut eps = self.arch.eps;
                let mut final_sums = 0i32;
                self.launch3(
                    stream,
                    KernelFn::AttentionPrepare,
                    (parts as u32, n as u32, slices),
                    THREADS as u32,
                    &mut [
                        (&mut qkv as *mut u64).cast(),
                        (&mut kp as *mut u64).cast(),
                        (&mut vp as *mut u64).cast(),
                        (&mut mp as *mut u64).cast(),
                        (&mut k_arg as *mut i32).cast(),
                        (&mut v_arg as *mut i32).cast(),
                        (&mut t_arg as *mut i32).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut final_sums as *mut i32).cast(),
                    ],
                )?;
            }
            let mut ks = self.key_sum;
            let mut vs = self.value_sum;
            let mut mat = self.matrix;
            let mut kp = self.key_part;
            let mut vp = self.value_part;
            let mut mp = self.matrix_part;
            let mut k_arg = keys;
            let mut v_arg = dim;
            let mut c_arg = parts;
            let mut eps = self.arch.eps;
            self.launch3(
                stream,
                KernelFn::AttentionReduce,
                (n as u32, 1, 1),
                THREADS as u32,
                &mut [
                    (&mut ks as *mut u64).cast(),
                    (&mut vs as *mut u64).cast(),
                    (&mut mat as *mut u64).cast(),
                    (&mut kp as *mut u64).cast(),
                    (&mut vp as *mut u64).cast(),
                    (&mut mp as *mut u64).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut v_arg as *mut i32).cast(),
                    (&mut c_arg as *mut i32).cast(),
                    (&mut eps as *mut f32).cast(),
                ],
            )?;
        }

        {
            let mut g = self.gated;
            let mut ex = expanded;
            let mut qkv = self.qkv;
            let mut ks = self.key_sum;
            let mut vs = self.value_sum;
            let mut mat = self.matrix;
            let mut k_arg = keys;
            let mut v_arg = dim;
            let mut t_arg = t;
            self.elementwise(
                stream,
                KernelFn::AttentionGate,
                rows * (hidden / 8),
                &mut [
                    (&mut g as *mut u64).cast(),
                    (&mut ex as *mut u64).cast(),
                    (&mut qkv as *mut u64).cast(),
                    (&mut ks as *mut u64).cast(),
                    (&mut vs as *mut u64).cast(),
                    (&mut mat as *mut u64).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut v_arg as *mut i32).cast(),
                    (&mut t_arg as *mut i32).cast(),
                ],
            )?;
        }

        self.gemm(
            stream,
            &Projection {
                out: expanded,
                input: self.gated,
                input_stride: hidden,
                cin: hidden,
                cout: dim,
                rows,
                weight_idx: block.fc2_w,
                bias_idx: block.fc2_b,
                fp32_output: false,
                fp32_compute: false,
            },
        )?;
        self.pixel_norm(
            stream,
            &PixelNorm {
                mode: KernelFn::NormMish,
                out_x: self.latent_x,
                out_norm: if next.present { self.norm } else { 0 },
                a: expanded,
                b: 0,
                vec: 0,
                scale_idx: next.scale,
                offset_idx: next.offset,
                channels: dim,
                pixels: t,
                width: 1,
            },
        )
    }

    fn run_blocks(
        &mut self,
        stream: CUstream,
        blocks: &[Meta],
        io: BlockIo,
        after: NextNorm,
    ) -> Result<()> {
        let BlockIo { x, expanded, h, w } = io;

        for i in 0..blocks.len() {
            let next = if i + 1 < blocks.len() {
                NextNorm {
                    scale: blocks[i + 1].norm_scale,
                    offset: blocks[i + 1].norm_offset,
                    present: true,
                }
            } else {
                after
            };
            self.meta(stream, blocks[i], BlockIo { x, expanded, h, w }, next)?;
        }
        Ok(())
    }

    fn forward(&mut self, stream: CUstream) -> Result<()> {
        let n = self.prepared.n;
        let height = self.prepared.h;
        let width = self.prepared.w;
        let mut h0 = self.request.h;
        let mut w0 = self.request.w;
        let mut ph = height;
        let mut pw = width;
        let mut base = self.arch.base;
        let level0 = Self::first_norm(&self.network.encoder[0]);

        {
            let mut s0 = self.skips[0];
            let mut n_ptr = if level0.present { self.norm } else { 0 };
            let mut in_ptr = self.input_rgb;
            let mut iw = self.param(self.network.in_w)?;
            let mut ib = self.param(self.network.in_b)?;
            let mut l0s = if level0.present {
                self.param(level0.scale)?
            } else {
                0
            };
            let mut l0o = if level0.present {
                self.param(level0.offset)?
            } else {
                0
            };
            let mut inv_sqrt = (1.0f64 / f64::from(base).sqrt()) as f32;
            self.elementwise(
                stream,
                if self.fp16 {
                    KernelFn::InputF16
                } else {
                    KernelFn::InputF32
                },
                n * height * width,
                &mut [
                    (&mut s0 as *mut u64).cast(),
                    (&mut n_ptr as *mut u64).cast(),
                    (&mut in_ptr as *mut u64).cast(),
                    (&mut iw as *mut u64).cast(),
                    (&mut ib as *mut u64).cast(),
                    (&mut l0s as *mut u64).cast(),
                    (&mut l0o as *mut u64).cast(),
                    (&mut base as *mut i32).cast(),
                    (&mut h0 as *mut i32).cast(),
                    (&mut w0 as *mut i32).cast(),
                    (&mut ph as *mut i32).cast(),
                    (&mut pw as *mut i32).cast(),
                    (&mut inv_sqrt as *mut f32).cast(),
                ],
            )?;
        }

        let levels = self.arch.levels;
        for level in 0..levels {
            let item = self.network.encoder[level].clone();
            let h = height >> level;
            let w = width >> level;
            let dim = item.dim;
            self.run_blocks(
                stream,
                &item.blocks,
                BlockIo {
                    x: self.skips[level],
                    expanded: self.projected[level],
                    h,
                    w,
                },
                NextNorm::default(),
            )?;
            self.conv3x3(
                stream,
                self.downsampled[level],
                self.skips[level],
                ConvDims {
                    h,
                    w,
                    cin: dim as usize,
                    cout: (dim / 2) as usize,
                },
                item.scale_w,
            )?;
            let deepest = level + 1 == levels;
            let next = if deepest {
                NextNorm {
                    scale: self.network.latent[0].scale,
                    offset: self.network.latent[0].offset,
                    present: true,
                }
            } else {
                Self::first_norm(&self.network.encoder[level + 1])
            };
            self.pixel_norm(
                stream,
                &PixelNorm {
                    mode: KernelFn::NormUnshuffle,
                    out_x: if deepest {
                        self.latent_x
                    } else {
                        self.skips[level + 1]
                    },
                    out_norm: if next.present { self.norm } else { 0 },
                    a: self.downsampled[level],
                    b: 0,
                    vec: 0,
                    scale_idx: next.scale,
                    offset_idx: next.offset,
                    channels: 2 * dim,
                    pixels: (h / 2) * (w / 2),
                    width: w / 2,
                },
            )?;
        }

        let num_latent = self.network.latent.len();
        for i in 0..num_latent {
            let block = self.network.latent[i];
            let next = if i + 1 < num_latent {
                NextNorm {
                    scale: self.network.latent[i + 1].scale,
                    offset: self.network.latent[i + 1].offset,
                    present: true,
                }
            } else {
                NextNorm::default()
            };
            self.latent(stream, block, next)?;
        }

        let low_h = height >> levels;
        let low_w = width >> levels;
        for i in 0..levels {
            let level = levels - 1 - i;
            let item = self.network.decoder[i].clone();
            let half = item.dim;
            let dim = 2 * half;
            let h = low_h << i;
            let w = low_w << i;
            let source = if i > 0 {
                self.skips[level + 1]
            } else {
                self.latent_x
            };
            let skip = self.skips[level];
            let up = self.upsampled[level];
            let concat = self.projected[level];
            self.conv3x3(
                stream,
                up,
                source,
                ConvDims {
                    h,
                    w,
                    cin: dim as usize,
                    cout: (2 * dim) as usize,
                },
                item.scale_w,
            )?;
            let pixels = 4 * h * w;
            {
                let mut c_ptr = concat;
                let mut u_ptr = up;
                let mut s_ptr = skip;
                let mut half_arg = half;
                let mut h2 = 2 * h;
                let mut w2 = 2 * w;
                self.elementwise(
                    stream,
                    KernelFn::ShuffleConcat,
                    n * pixels * (dim / 8),
                    &mut [
                        (&mut c_ptr as *mut u64).cast(),
                        (&mut u_ptr as *mut u64).cast(),
                        (&mut s_ptr as *mut u64).cast(),
                        (&mut half_arg as *mut i32).cast(),
                        (&mut h2 as *mut i32).cast(),
                        (&mut w2 as *mut i32).cast(),
                    ],
                )?;
            }
            self.gemm(
                stream,
                &Projection {
                    out: skip,
                    input: concat,
                    input_stride: dim,
                    cin: dim,
                    cout: half,
                    rows: n * pixels,
                    weight_idx: item.shor_w,
                    bias_idx: item.shor_b,
                    fp32_output: false,
                    // The full-resolution skip fusion feeds the output: +0.6 dB raw PSNR in FP16,
                    // and its FP32 GEMM was ~10 us faster per 128 px tile on an RTX 3050.
                    fp32_compute: level == 0,
                },
            )?;
            let first = Self::first_norm(&item);
            if first.present {
                self.pixel_norm(
                    stream,
                    &PixelNorm {
                        mode: KernelFn::NormCopy,
                        out_x: 0,
                        out_norm: self.norm,
                        a: skip,
                        b: 0,
                        vec: 0,
                        scale_idx: first.scale,
                        offset_idx: first.offset,
                        channels: half,
                        pixels,
                        width: 2 * w,
                    },
                )?;
            }
            self.run_blocks(
                stream,
                &item.blocks,
                BlockIo {
                    x: skip,
                    expanded: concat,
                    h: 2 * h,
                    w: 2 * w,
                },
                NextNorm::default(),
            )?;
        }

        let mut out_ptr = self.output_rgb;
        let mut s0 = self.skips[0];
        let mut ow = self.param(self.network.out_w)?;
        let mut ob = self.param(self.network.out_b)?;
        let mut in_ptr = self.input_rgb;
        self.elementwise(
            stream,
            if self.fp16 {
                KernelFn::OutputF16
            } else {
                KernelFn::OutputF32
            },
            n * h0 * w0,
            &mut [
                (&mut out_ptr as *mut u64).cast(),
                (&mut s0 as *mut u64).cast(),
                (&mut ow as *mut u64).cast(),
                (&mut ob as *mut u64).cast(),
                (&mut in_ptr as *mut u64).cast(),
                (&mut base as *mut i32).cast(),
                (&mut h0 as *mut i32).cast(),
                (&mut w0 as *mut i32).cast(),
                (&mut ph as *mut i32).cast(),
                (&mut pw as *mut i32).cast(),
            ],
        )
    }

    pub(super) fn enqueue_shape(
        &mut self,
        shape: GaterShape,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        if let Some(exec) = &self.executable
            && shape == self.request
        {
            if input == self.stage_in.as_ptr() && output == self.stage_out.as_ptr() {
                exec.launch(stream)?;
                return Ok(());
            }
            let bytes: usize = narrow(self.io_bytes_for(shape), "GateRV2 tensor bytes")?;

            memcpy_d_to_d_async(self.stage_in.as_ptr(), input, bytes, stream)?;
            exec.launch(stream)?;
            memcpy_d_to_d_async(output, self.stage_out.as_ptr(), bytes, stream)?;
            return Ok(());
        }
        self.request = shape;
        self.input_rgb = input;
        self.output_rgb = output;
        self.bind_stream(stream)?;
        self.forward(stream)
    }
}
