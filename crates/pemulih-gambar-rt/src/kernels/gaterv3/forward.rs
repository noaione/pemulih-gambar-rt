//! GateRV3 forward pass: kernel lookup, graph capture, enqueue and per-op launches.

use std::ffi::c_void;

use pemulih_gambar_cuda::sys::cuda::{CUfunction, CUstream};
use pemulih_gambar_cuda::{
    CudaError, CudaGraphExec, GemmIo, check_cublas, cudnn_backend_execute, launch_kernel,
};

use super::network::OpKind;
use super::runner::ActiveRunner;
use super::{GATE_POOL_CHUNK, THREADS};
use crate::error::Result;
use pemulih_gambar_cuda::cudnn_set_stream;
use pemulih_gambar_cuda::module_function;

impl ActiveRunner {
    pub(super) fn capture_graph(&mut self) -> Result<()> {
        let stream_raw = self.stream.raw();
        let exec = CudaGraphExec::capture(self.context, stream_raw, || {
            self.forward(stream_raw)
                .map_err(|e| CudaError::Unsupported(e.to_string()))
        })?;
        self.executable = Some(exec);
        Ok(())
    }

    /// Kernel bound to op `idx`; `prepare()` binds one for every op that launches a kernel.
    fn op_kernel(&self, idx: usize) -> CUfunction {
        self.kernel_by_op[idx].expect("prepare() binds a kernel for every launched op")
    }

    pub(super) fn lookup(&mut self, name: &str) -> Result<CUfunction> {
        if let Some(&func) = self.kernels.get(name) {
            return Ok(func);
        }
        let func = module_function(self.module, name)?;
        self.kernels.insert(name.to_string(), func);
        Ok(func)
    }

    pub(super) fn forward(&self, target: CUstream) -> Result<()> {
        if self.fp32 {
            return self.forward_fp32(target);
        }
        let mut i = 0usize;
        while i < self.ops.len() {
            let idx = i;
            i += 1;
            if self.fused_concat[idx] || self.conv3x3_fused[idx] == 3 {
                continue;
            }
            if self.fused_silu_count > 0 {
                if let Some(binding) = &self.silu_bindings[idx] {
                    let silu = self
                        .silu_plan
                        .as_ref()
                        .expect("SiLU bindings exist only alongside the SiLU plan");
                    cudnn_backend_execute(self.cudnn, &silu.plan, binding)?;
                    continue;
                }
                if idx > 0 && self.silu_bindings[idx - 1].is_some() {
                    continue;
                }
            }
            let op = self.ops[idx];
            let o = self.tensors[op.out as usize];
            let in_t = self.tensors[op.input[0] as usize];
            let mut a = self.tensor_ptr(op.input[0]);
            let mut b = self.tensor_ptr(op.input[1]);
            let mut c = self.tensor_ptr(op.input[2]);
            let mut d = self.tensor_ptr(op.input[3]);
            let mut w0 = self.weight_ptr(op.weight[0]);
            let mut w1 = self.weight_ptr(op.weight[1]);
            let mut y = self.addresses[op.out as usize];
            let mut total = o.elements() * self.batch;
            let mut pixels = o.pixels();
            let grid = ((total + THREADS - 1) / THREADS) as u32;

            if matches!(op.kind, OpKind::LocalSkip | OpKind::GlobalSkip) && self.fused_norm(idx + 1)
            {
                let next = self.ops[idx + 1];
                let per_block = if o.c == 32 { 16 } else { 8 };
                let mut nw0 = self.weight_ptr(next.weight[0]);
                let mut nw1 = self.weight_ptr(next.weight[1]);
                let mut next_out = self.tensor_ptr(next.out);
                let mut pb = pixels * self.batch;
                let gx = ((pb + per_block - 1) / per_block) as u32;
                let k = self.op_kernel(idx + 1);
                let mut params: [*mut c_void; 10] = [
                    (&mut y as *mut u64).cast(),
                    (&mut next_out as *mut u64).cast(),
                    (&mut a as *mut u64).cast(),
                    (&mut b as *mut u64).cast(),
                    (&mut c as *mut u64).cast(),
                    (&mut w0 as *mut u64).cast(),
                    (&mut nw0 as *mut u64).cast(),
                    (&mut nw1 as *mut u64).cast(),
                    (&mut pixels as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                launch_kernel(
                    k,
                    target,
                    (gx, 1, 1),
                    (THREADS as u32, 1, 1),
                    0,
                    &mut params,
                )?;
                continue;
            }

            match op.kind {
                OpKind::Pack => {
                    let mut params: [*mut c_void; 4] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut total as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.op_kernel(idx),
                        target,
                        (grid, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Conv => {
                    if !self.matmuls[idx].is_empty() {
                        for m in &self.matmuls[idx] {
                            let in_ptr = self.tensor_ptr(m.input_tensor) + ((2 * op.y) as u64);
                            let wt_ptr = self.weight_ptr(op.weight[0]) + (m.weight_offset as u64);
                            let io = GemmIo {
                                out: y,
                                input: in_ptr,
                                weight: wt_ptr,
                                bias: None,
                                accumulate: m.accumulate,
                            };
                            let st = m.plan.matmul_status(
                                self.blas,
                                &m.plan.algorithm,
                                self.scratch.as_ptr(),
                                m.plan.workspace,
                                io,
                                target,
                            )?;
                            check_cublas(st, "cublasLtMatmul")?;
                        }
                    } else if let Some(k) = self.kernel_by_op[idx] {
                        if self.conv3x3_fused[idx] != 0 {
                            let target_op = self.ops[idx + 1];
                            let mut skip_ptr = if self.conv3x3_fused[idx] == 2 {
                                self.tensor_ptr(target_op.input[1])
                            } else {
                                0
                            };
                            let mut t_out = self.tensor_ptr(target_op.out);
                            let mut oh = o.h;
                            let mut ow = o.w;
                            let mut params: [*mut c_void; 6] = [
                                (&mut t_out as *mut u64).cast(),
                                (&mut a as *mut u64).cast(),
                                (&mut skip_ptr as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut oh as *mut i32).cast(),
                                (&mut ow as *mut i32).cast(),
                            ];
                            launch_kernel(
                                k,
                                target,
                                (
                                    ((ow + 15) / 16) as u32,
                                    ((oh + 15) / 16) as u32,
                                    self.batch as u32,
                                ),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        } else if idx > 0 && self.fused_concat[idx - 1] {
                            let mut px = o.pixels() * self.batch;
                            let cat = self.ops[idx - 1];
                            let mut x0 = self.tensor_ptr(cat.input[0]);
                            let mut x1 = self.tensor_ptr(cat.input[1]);
                            let mut x2 = self.tensor_ptr(cat.input[2]);
                            let mut x3 = self.tensor_ptr(cat.input[3]);
                            let mut params: [*mut c_void; 8] = [
                                (&mut y as *mut u64).cast(),
                                (&mut x0 as *mut u64).cast(),
                                (&mut x1 as *mut u64).cast(),
                                (&mut x2 as *mut u64).cast(),
                                (&mut x3 as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                                (&mut px as *mut i32).cast(),
                            ];
                            launch_kernel(
                                k,
                                target,
                                (((px + 127) / 128) as u32, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        } else {
                            let mut px = o.pixels() * self.batch;
                            let mut ld_in = self.conv_ld_in[idx];
                            let mut params: [*mut c_void; 6] = [
                                (&mut y as *mut u64).cast(),
                                (&mut a as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                                (&mut ld_in as *mut i32).cast(),
                                (&mut px as *mut i32).cast(),
                            ];
                            launch_kernel(
                                k,
                                target,
                                (((px + 127) / 128) as u32, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        }
                    } else {
                        let key = self.conv_key_by_op[idx]
                            .expect("prepare() records a cuDNN key for every direct convolution");
                        let conv = &self.convolutions[&key];
                        conv.forward(self.cudnn, a, w0, self.scratch.as_ptr(), conv.workspace, y)?;
                        if w1 != 0 {
                            let mut oc = o.c;
                            let mut params: [*mut c_void; 4] = [
                                (&mut y as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                                (&mut oc as *mut i32).cast(),
                                (&mut total as *mut i32).cast(),
                            ];
                            launch_kernel(
                                self.add_bias,
                                target,
                                (grid, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        }
                    }
                }
                OpKind::Rms => {
                    if !self.fused_norm(idx) {
                        let per_block = if o.c == 32 { 16 } else { 8 };
                        let mut pb = pixels * self.batch;
                        let gx = ((pb + per_block - 1) / per_block) as u32;
                        let mut params: [*mut c_void; 5] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut pb as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.op_kernel(idx),
                            target,
                            (gx, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    }
                }
                OpKind::Local => {
                    if idx + 1 < self.ops.len() && self.pool_fused[idx + 1] {
                        let gp = self
                            .gate_pool_kernel
                            .expect("pool fusion is enabled only once the gate-pool kernel loads");
                        let mut sc = self.scratch.as_ptr();
                        if self.variable_pool() {
                            let mut chunks = (pixels + GATE_POOL_CHUNK - 1) / GATE_POOL_CHUNK;
                            let mut oh = o.h;
                            let mut ow = o.w;
                            let gx = (self.batch * chunks) as u32;
                            let mut params: [*mut c_void; 8] = [
                                (&mut y as *mut u64).cast(),
                                (&mut sc as *mut u64).cast(),
                                (&mut a as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                                (&mut oh as *mut i32).cast(),
                                (&mut ow as *mut i32).cast(),
                                (&mut chunks as *mut i32).cast(),
                            ];
                            launch_kernel(
                                gp,
                                target,
                                (gx, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        } else {
                            let gx = ((pixels * self.batch) / GATE_POOL_CHUNK) as u32;
                            let mut params: [*mut c_void; 5] = [
                                (&mut y as *mut u64).cast(),
                                (&mut sc as *mut u64).cast(),
                                (&mut a as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                            ];
                            launch_kernel(
                                gp,
                                target,
                                (gx, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        }
                    } else {
                        let mut pairs = total / 2;
                        let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                        if Self::variable_spatial(o.c, o) {
                            let mut oh = o.h;
                            let mut ow = o.w;
                            let mut params: [*mut c_void; 7] = [
                                (&mut y as *mut u64).cast(),
                                (&mut a as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                                (&mut oh as *mut i32).cast(),
                                (&mut ow as *mut i32).cast(),
                                (&mut pairs as *mut i32).cast(),
                            ];
                            launch_kernel(
                                self.op_kernel(idx),
                                target,
                                (gx, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        } else {
                            let mut params: [*mut c_void; 5] = [
                                (&mut y as *mut u64).cast(),
                                (&mut a as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                                (&mut pairs as *mut i32).cast(),
                            ];
                            launch_kernel(
                                self.op_kernel(idx),
                                target,
                                (gx, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        }
                    }
                }
                OpKind::MeanProject => {
                    let mut chunk = if self.pool_fused[idx] {
                        GATE_POOL_CHUNK
                    } else {
                        256
                    };
                    let mut chunks = (in_t.pixels() + chunk - 1) / chunk;
                    let mut sc = self.scratch.as_ptr();
                    let mut in_px = in_t.pixels();
                    let mut oc = o.c;
                    if !self.pool_fused[idx] {
                        let sites = (self.batch * chunks) as u32;
                        let ch_groups = (oc / 32) as u32;
                        let (gx, gy) = if self.variable_pool() {
                            (ch_groups * sites, 1)
                        } else {
                            (ch_groups, sites)
                        };
                        let mut params: [*mut c_void; 5] = [
                            (&mut sc as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut in_px as *mut i32).cast(),
                            (&mut oc as *mut i32).cast(),
                            (&mut chunks as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.op_kernel(idx),
                            target,
                            (gx, gy, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    }
                    let groups = (oc + 3) / 4;
                    if let Some(dmp) = self.dynamic_mean_project {
                        let mut params: [*mut c_void; 8] = [
                            (&mut y as *mut u64).cast(),
                            (&mut sc as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut in_px as *mut i32).cast(),
                            (&mut oc as *mut i32).cast(),
                            (&mut chunks as *mut i32).cast(),
                            (&mut chunk as *mut i32).cast(),
                        ];
                        launch_kernel(
                            dmp,
                            target,
                            (self.batch as u32 * groups as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            &mut params,
                        )?;
                    } else {
                        let mut params: [*mut c_void; 7] = [
                            (&mut y as *mut u64).cast(),
                            (&mut sc as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut in_px as *mut i32).cast(),
                            (&mut oc as *mut i32).cast(),
                            (&mut chunks as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.mean_project,
                            target,
                            (self.batch as u32 * groups as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            &mut params,
                        )?;
                    }
                }
                OpKind::LocalSkip => {
                    let mut pairs = total / 2;
                    let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                    let mut oc2 = o.c / 2;
                    let mut params: [*mut c_void; 8] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut c as *mut u64).cast(),
                        (&mut w0 as *mut u64).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut oc2 as *mut i32).cast(),
                        (&mut pairs as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.op_kernel(idx),
                        target,
                        (gx, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Inception => {
                    let mut inplace = i32::from(self.inplace_inception[idx]);
                    let mut pairs = total / 2;
                    let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                    if Self::variable_spatial(2 * o.c / 3, o) {
                        let mut oh = o.h;
                        let mut ow = o.w;
                        let mut params: [*mut c_void; 8] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut oh as *mut i32).cast(),
                            (&mut ow as *mut i32).cast(),
                            (&mut inplace as *mut i32).cast(),
                            (&mut pairs as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.op_kernel(idx),
                            target,
                            (gx, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    } else {
                        let mut params: [*mut c_void; 6] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut inplace as *mut i32).cast(),
                            (&mut pairs as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.op_kernel(idx),
                            target,
                            (gx, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    }
                }
                OpKind::GlobalSkip => {
                    let mut pairs = total / 2;
                    let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                    let mut oc2 = o.c / 2;
                    let mut params: [*mut c_void; 6] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut w0 as *mut u64).cast(),
                        (&mut oc2 as *mut i32).cast(),
                        (&mut pairs as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.op_kernel(idx),
                        target,
                        (gx, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Shuffle => {
                    let mut oh = o.h;
                    let mut ow = o.w;
                    let mut oc = o.c;
                    let mut opx = op.x;
                    let mut params: [*mut c_void; 7] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut oh as *mut i32).cast(),
                        (&mut ow as *mut i32).cast(),
                        (&mut oc as *mut i32).cast(),
                        (&mut opx as *mut i32).cast(),
                        (&mut total as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.op_kernel(idx),
                        target,
                        (grid, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Concat => {
                    let mut ca = in_t.c / 8;
                    let mut cb = self.channels(op.input[1]) / 8;
                    let mut cc = self.channels(op.input[2]) / 8;
                    let mut cd = self.channels(op.input[3]) / 8;
                    let mut co8 = o.c / 8;
                    let mut t8 = total / 8;
                    let gx = ((t8 + THREADS - 1) / THREADS) as u32;
                    let mut params: [*mut c_void; 11] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut c as *mut u64).cast(),
                        (&mut d as *mut u64).cast(),
                        (&mut ca as *mut i32).cast(),
                        (&mut cb as *mut i32).cast(),
                        (&mut cc as *mut i32).cast(),
                        (&mut cd as *mut i32).cast(),
                        (&mut co8 as *mut i32).cast(),
                        (&mut t8 as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.op_kernel(idx),
                        target,
                        (gx, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Silu => {
                    let mut pairs = total / 2;
                    let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                    let mut params: [*mut c_void; 3] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut pairs as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.op_kernel(idx),
                        target,
                        (gx, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Span => {
                    let mut pairs = total / 2;
                    let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                    let mut params: [*mut c_void; 4] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut pairs as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.op_kernel(idx),
                        target,
                        (gx, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Depthwise => {
                    let mut inc = in_t.c;
                    if o.h == 8 && o.w == 8 {
                        let mut params: [*mut c_void; 6] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut inc as *mut i32).cast(),
                            (&mut total as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.op_kernel(idx),
                            target,
                            (grid, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    } else {
                        let mut oh = o.h;
                        let mut ow = o.w;
                        let mut params: [*mut c_void; 8] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut inc as *mut i32).cast(),
                            (&mut oh as *mut i32).cast(),
                            (&mut ow as *mut i32).cast(),
                            (&mut total as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.op_kernel(idx),
                            target,
                            (grid, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    }
                }
                OpKind::Attention => {
                    let mut sc = self.scratch.as_ptr();
                    if w0 != 0 && pixels != 64 {
                        let mut params1: [*mut c_void; 4] = [
                            (&mut sc as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut pixels as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.op_kernel(idx),
                            target,
                            ((self.batch * 16) as u32, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params1,
                        )?;
                        let mut params2: [*mut c_void; 4] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut sc as *mut u64).cast(),
                            (&mut pixels as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.apply_channel_attention
                                .expect("prepare() loads both channel-attention kernels together"),
                            target,
                            ((self.batch * 16 * ((pixels + 63) / 64)) as u32, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params2,
                        )?;
                    } else if w0 != 0 {
                        let mut params: [*mut c_void; 3] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                        ];
                        launch_kernel(
                            self.op_kernel(idx),
                            target,
                            ((self.batch * 16) as u32, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    } else if pixels == 64 {
                        let mut params: [*mut c_void; 2] =
                            [(&mut y as *mut u64).cast(), (&mut a as *mut u64).cast()];
                        launch_kernel(
                            self.op_kernel(idx),
                            target,
                            ((self.batch * 16) as u32, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    } else {
                        let mut params: [*mut c_void; 3] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut pixels as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.op_kernel(idx),
                            target,
                            ((self.batch * 16 * ((pixels + 3) / 4)) as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            &mut params,
                        )?;
                    }
                }
                OpKind::Gate => {
                    let mut inc = in_t.c;
                    let mut params: [*mut c_void; 5] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut inc as *mut i32).cast(),
                        (&mut total as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.op_kernel(idx),
                        target,
                        (grid, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Add => {
                    let mut params: [*mut c_void; 4] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut total as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.op_kernel(idx),
                        target,
                        (grid, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Rgb => {
                    let mut gamma = if self.fp16 { w1 } else { w0 };
                    let mut params: [*mut c_void; 6] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut gamma as *mut u64).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut total as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.op_kernel(idx),
                        target,
                        (grid, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::ShuffleConcat => {
                    let mut pairs = total / 2;
                    let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                    let mut oh = o.h;
                    let mut ow = o.w;
                    let mut oc2 = o.c / 2;
                    let mut params: [*mut c_void; 7] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut oh as *mut i32).cast(),
                        (&mut ow as *mut i32).cast(),
                        (&mut oc2 as *mut i32).cast(),
                        (&mut pairs as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.op_kernel(idx),
                        target,
                        (gx, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn enqueue(&self, target: CUstream) -> Result<()> {
        if let Some(exec) = &self.executable {
            exec.launch(target)?;
        } else {
            cudnn_set_stream(self.cudnn, target)?;
            self.forward(target)?;
        }
        Ok(())
    }
}
