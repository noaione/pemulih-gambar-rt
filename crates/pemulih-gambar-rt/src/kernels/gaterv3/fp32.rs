//! GateRV3 FP32 path: strict FP32 (no TF32) cuBLASLt 1×1 and cuDNN 3×3 convolutions and
//! the `*_f32` kernels in `fp32.cuh`, one launch per schedule op without the FP16 fusions.

use std::ffi::c_void;

use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_cuda::sys::cudnn::{CUDNN_DATA_FLOAT, CUDNN_TENSOR_NHWC};
use pemulih_gambar_cuda::{
    ConvGraphSpec, ConvShape, CudnnBackendPlan, CudnnConvGraph, CudnnConvRun, GemmIo, PlanShape,
    SiluFusion, bind_conv_variant, check_cublas, cudnn_backend_execute, launch_kernel,
    select_fastest_cudnn_plan,
};

use super::THREADS;
use super::network::OpKind;
use super::runner::ActiveRunner;
use crate::error::{InferError, Result};

/// Mirrors `F32Op` in `fp32.cuh`.
#[repr(C)]
#[derive(Default)]
struct F32Op {
    input: [u64; 4],
    out: u64,
    weights: [u64; 3],
    channels: [i32; 4],
    out_channels: i32,
    h: i32,
    w: i32,
    n: i32,
    input_h: i32,
    input_w: i32,
    kind: i32,
    scratch: i32,
}

const KIND_BIAS: i32 = 18;
const FP32_CONV_CANDIDATES: usize = 4;

impl F32Op {
    /// Grid of 16×32-pixel tiles per image (`conv3x3_32_f32`).
    const fn tiles(w: i32, h: i32, n: i32) -> (u32, u32, u32) {
        (((w + 15) / 16) as u32, ((h + 31) / 32) as u32, n as u32)
    }
}
const ATTENTION_DIM: i32 = 32;
const ATTENTION_QUERIES: i32 = 64;

impl ActiveRunner {
    pub(super) fn prepare_fp32(&mut self) -> Result<()> {
        let ops_len = self.ops.len();
        self.conv_key_by_op = vec![None; ops_len];
        self.matmuls = (0..ops_len).map(|_| Vec::new()).collect();
        self.kernel_by_op = vec![None; ops_len];
        self.pool_fused = vec![false; ops_len];
        self.conv3x3_fused = vec![0; ops_len];
        self.add_bias = self.lookup("ops_f32")?;
        self.mean_project = self.lookup("project_f32")?;
        for i in 0..ops_len {
            let op = self.ops[i];
            let out = self.tensors[op.out as usize];
            let name = match op.kind {
                OpKind::Conv => {
                    if op.y != 0 || self.conv_ld_in[i] != self.tensors[op.input[0] as usize].c {
                        return Err(InferError::Unimplemented(
                            "GateRV3 FP32 convolution channel offsets",
                        ));
                    }
                    let in_t = self.tensors[op.input[0] as usize];
                    if op.x == 1 {
                        self.prepare_matmul(i, in_t, out, &op)?;
                    } else if in_t.c == 32 && out.c == 32 {
                        self.kernel_by_op[i] = Some(self.lookup("conv3x3_32_f32")?);
                    } else {
                        self.prepare_conv_fp32(i)?;
                    }
                    continue;
                }
                OpKind::Rms => "rms_f32",
                OpKind::MeanProject => {
                    let means = (self.batch as usize) * (out.c as usize) * 4;
                    self.workspace_bytes = self.workspace_bytes.max(means);
                    "mean_f32"
                }
                OpKind::Attention => "attention_f32",
                _ => "ops_f32",
            };
            self.kernel_by_op[i] = Some(self.lookup(name)?);
        }
        Ok(())
    }

    /// Times the strict-FP32 cuDNN engines (no TF32 or down-conversion) for op `index`'s shape.
    fn prepare_conv_fp32(&mut self, index: usize) -> Result<()> {
        let op = self.ops[index];
        let in_t = self.tensors[op.input[0] as usize];
        let out_t = self.tensors[op.out as usize];
        let key: PlanShape = [in_t.h, in_t.w, in_t.c, out_t.c, op.x];
        self.conv_key_by_op[index] = Some(key);
        if self.fp32_convs.contains_key(&key) {
            return Ok(());
        }
        let graph = CudnnConvGraph::new(
            self.cudnn,
            &ConvGraphSpec {
                shape: ConvShape {
                    n: self.batch,
                    h: in_t.h,
                    w: in_t.w,
                    cin: in_t.c,
                    cout: out_t.c,
                    kh: op.x,
                    kw: op.x,
                },
                groups: 1,
                io_type: CUDNN_DATA_FLOAT,
                fp16_compute: false,
                layout: CUDNN_TENSOR_NHWC,
                silu: SiluFusion::None,
            },
        )?;
        // The first heuristic candidates; timing every engine costs seconds per shape.
        let mut candidates = graph.candidates_matching(
            self.cudnn,
            self.scratch_limit_bytes,
            FP32_CONV_CANDIDATES,
            |_, _| true,
            false,
        )?;
        let run = CudnnConvRun {
            cudnn: self.cudnn,
            stream: self.stream.raw(),
            input: self.tensor_ptr(op.input[0]),
            weight: self.weight_ptr(op.weight[0]),
            output: self.tensor_ptr(op.out),
            bias: 0,
        };
        let Some((plan, workspace, _)) =
            select_fastest_cudnn_plan(&run, &self.timing, &mut candidates, &mut self.scratch)?
        else {
            return Err(InferError::InvalidArgument(format!(
                "No strict FP32 cuDNN plan for GateRV3 operation {index}"
            )));
        };
        self.timed_plans += 1;
        self.workspace_bytes = self.workspace_bytes.max(workspace);
        self.fp32_convs.insert(
            key,
            CudnnBackendPlan {
                graph: Some(graph),
                plan,
                workspace,
            },
        );
        Ok(())
    }

    /// Binds every convolution's operands once the workspace is allocated.
    pub(super) fn bind_fp32(&mut self) -> Result<()> {
        self.fp32_bindings = (0..self.ops.len()).map(|_| None).collect();
        for (i, op) in self.ops.iter().enumerate() {
            if self.conv_key_by_op[i].is_some() {
                self.fp32_bindings[i] = Some(bind_conv_variant(
                    self.tensor_ptr(op.input[0]),
                    self.weight_ptr(op.weight[0]),
                    self.tensor_ptr(op.out),
                    self.scratch.as_ptr(),
                    0,
                )?);
            }
        }
        Ok(())
    }

    /// Whether op `index` is a residual whose RMSNorm (the next op) runs in the same kernel.
    fn fused_norm_fp32(&self, index: usize) -> bool {
        self.ops
            .get(index + 1)
            .is_some_and(|next| next.kind == OpKind::Rms && next.input[0] == self.ops[index].out)
    }

    pub(super) fn forward_fp32(&self, target: CUstream) -> Result<()> {
        let launch = |kernel, grid: (u32, u32), block: i32, op: &mut F32Op| -> Result<()> {
            let mut params: [*mut c_void; 1] = [(op as *mut F32Op).cast()];
            launch_kernel(
                kernel,
                target,
                (grid.0, grid.1, 1),
                (block as u32, 1, 1),
                0,
                &mut params,
            )?;
            Ok(())
        };
        let blocks = |items: i32| ((items + THREADS - 1) / THREADS) as u32;
        let mut skip_next = false;
        for (idx, op) in self.ops.iter().enumerate() {
            if std::mem::take(&mut skip_next) {
                continue;
            }
            let o = self.tensors[op.out as usize];
            let source = self.tensors[op.input[0] as usize];
            let mut args = F32Op {
                out: self.addresses[op.out as usize],
                out_channels: o.c,
                h: o.h,
                w: o.w,
                n: self.batch,
                input_h: source.h,
                input_w: source.w,
                kind: op.kind as i32,
                ..F32Op::default()
            };
            for (slot, &id) in op.input.iter().enumerate() {
                args.input[slot] = self.tensor_ptr(id);
                args.channels[slot] = self.channels(id);
            }
            for (slot, &offset) in op.weight.iter().enumerate() {
                args.weights[slot] = self.weight_ptr(offset);
            }
            let elements = o.elements() * self.batch;
            match op.kind {
                OpKind::Conv if !self.matmuls[idx].is_empty() => {
                    // cuBLASLt adds the bias in its epilogue.
                    for m in &self.matmuls[idx] {
                        let io = GemmIo {
                            out: args.out,
                            input: args.input[0],
                            weight: args.weights[0],
                            bias: None,
                            accumulate: m.accumulate,
                        };
                        let status = m.plan.matmul_status(
                            self.blas,
                            &m.plan.algorithm,
                            self.scratch.as_ptr(),
                            m.plan.workspace,
                            io,
                            target,
                        )?;
                        check_cublas(status, "cublasLtMatmul")?;
                    }
                }
                OpKind::Conv if self.kernel_by_op[idx].is_some() => {
                    let kernel = self.kernel_by_op[idx].expect("checked above");
                    let grid = F32Op::tiles(o.w, o.h, self.batch);
                    let mut params: [*mut c_void; 1] = [(&mut args as *mut F32Op).cast()];
                    launch_kernel(kernel, target, grid, (THREADS as u32, 1, 1), 0, &mut params)?;
                }
                OpKind::Conv => {
                    let key = self.conv_key_by_op[idx]
                        .expect("prepare_fp32() records a cuDNN key for every convolution");
                    let binding = self.fp32_bindings[idx]
                        .as_ref()
                        .expect("bind_fp32() binds every convolution");
                    cudnn_backend_execute(self.cudnn, &self.fp32_convs[&key].plan, binding)?;
                    if args.weights[1] != 0 {
                        args.input[0] = args.out;
                        args.channels[0] = o.c;
                        args.weights[0] = args.weights[1];
                        args.kind = KIND_BIAS;
                        launch(self.add_bias, (blocks(elements), 1), THREADS, &mut args)?;
                    }
                }
                OpKind::LocalSkip | OpKind::GlobalSkip if self.fused_norm_fp32(idx) => {
                    // Residual into its own tensor, RMSNorm of it into the next op's output.
                    let next = self.ops[idx + 1];
                    args.input[3] = args.out;
                    args.out = self.addresses[next.out as usize];
                    args.weights[1] = self.weight_ptr(next.weight[0]);
                    args.weights[2] = self.weight_ptr(next.weight[1]);
                    let kernel = self.kernel_by_op[idx + 1].expect("bound by prepare_fp32()");
                    launch(
                        kernel,
                        (blocks(o.pixels() * self.batch * 32), 1),
                        THREADS,
                        &mut args,
                    )?;
                    skip_next = true;
                }
                OpKind::Rms => {
                    let kernel = self.kernel_by_op[idx].expect("bound by prepare_fp32()");
                    launch(
                        kernel,
                        (blocks(o.pixels() * self.batch * 32), 1),
                        THREADS,
                        &mut args,
                    )?;
                }
                OpKind::MeanProject => {
                    let kernel = self.kernel_by_op[idx].expect("bound by prepare_fp32()");
                    let means = self.scratch.as_ptr();
                    let mut mean = F32Op { out: means, ..args };
                    launch(
                        kernel,
                        (((o.c + 31) / 32) as u32, self.batch as u32),
                        THREADS,
                        &mut mean,
                    )?;
                    args.input[0] = means;
                    let warps = self.batch * o.c * 32;
                    launch(self.mean_project, (blocks(warps), 1), THREADS, &mut args)?;
                }
                OpKind::Attention => {
                    let kernel = self.kernel_by_op[idx].expect("bound by prepare_fp32()");
                    let query_blocks = (o.pixels() + ATTENTION_QUERIES - 1) / ATTENTION_QUERIES;
                    let grid = self.batch * (o.c / ATTENTION_DIM) * query_blocks;
                    launch(kernel, (grid as u32, 1), ATTENTION_QUERIES, &mut args)?;
                }
                _ => {
                    let kernel = self.kernel_by_op[idx].expect("bound by prepare_fp32()");
                    launch(kernel, (blocks(elements), 1), THREADS, &mut args)?;
                }
            }
        }
        Ok(())
    }
}
