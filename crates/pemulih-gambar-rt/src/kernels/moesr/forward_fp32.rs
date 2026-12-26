//! MoESR strict FP32 forward pass (no TF32, no half activations or weights).
//! Uses `CudnnConvGraph` with `CUDNN_DATA_FLOAT` and strict numerical-note filtering
//! in the natural unpadded checkpoint channel layout (`Network::fp32()`).

use std::ffi::c_void;

use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::sys::cudnn::{CUDNN_DATA_FLOAT, CUDNN_TENSOR_NHWC};
use pemulih_gambar_cuda::{
    ConvGraphSpec, ConvShape, CudnnBackendPlan, CudnnConvGraph, CudnnConvRun, JsonPlanChoice,
    SiluFusion, device_used_bytes, launch_kernel, restore_cudnn_plan_json,
    select_fastest_cudnn_plan,
};

use super::network::Block;
use super::{
    CHANNELS, EXPAND_FP32_SHARED_BYTES, FULL_HIDDEN, KernelFn, MoesrSession,
    PROJECT_FP32_SHARED_BYTES, REDUCED_HIDDEN, SAVED_PLAN_MARKER, SCALE, count_per_pixel,
};
use crate::error::{InferError, Result, narrow};
use crate::kernels::ConvDims;

const FP32_CONV_CANDIDATES: usize = 4;

#[derive(Clone, Copy)]
struct Fp32BlockDims {
    h: i32,
    w: i32,
    hidden: usize,
}

impl MoesrSession {
    pub(super) fn make_plan_fp32(&mut self, h: i32, w: i32, cin: usize, cout: usize) -> Result<()> {
        let key = self.plan_shape(h, w, cin, cout)?;
        let limit = narrow::<u64, usize>(self.workspace_limit, "MoESR workspace limit")?;
        let cudnn = self.cudnn_raw();
        let stream = self.stream.raw();
        let in_buf = self.gated.as_ptr();
        let weight_buf = self.weights;
        let out_buf = self.projected.as_ptr();

        if let Some(choice) = self.plan_cache.json_plans.get(&key)
            && choice.math == SAVED_PLAN_MARKER
        {
            let before = self.scratch.len();
            if let Some((plan, workspace)) = restore_cudnn_plan_json(
                &CudnnConvRun {
                    cudnn,
                    stream,
                    input: in_buf,
                    weight: weight_buf,
                    output: out_buf,
                    bias: 0,
                },
                &choice.json,
                choice.workspace,
                limit,
                &mut self.scratch,
            )? {
                self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.scratch.len());
                if self.scratch.len() > before {
                    self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
                }
                self.workspace_bytes = self.workspace_bytes.max(workspace);
                self.plans.insert(
                    key,
                    CudnnBackendPlan {
                        graph: None,
                        plan,
                        workspace,
                    },
                );
                return Ok(());
            }
        }

        let graph = CudnnConvGraph::new(
            cudnn,
            &ConvGraphSpec {
                shape: ConvShape {
                    n: self.padded.n,
                    h,
                    w,
                    cin: key[3],
                    cout: key[4],
                    kh: 3,
                    kw: 3,
                },
                groups: 1,
                io_type: CUDNN_DATA_FLOAT,
                fp16_compute: false,
                layout: CUDNN_TENSOR_NHWC,
                silu: SiluFusion::None,
            },
        )?;
        let mut candidates =
            graph.candidates_matching(cudnn, limit, FP32_CONV_CANDIDATES, |_, _| true, false)?;
        self.plan_cache.record_tuning();

        let before = self.scratch.len();
        let selected = select_fastest_cudnn_plan(
            &CudnnConvRun {
                cudnn,
                stream,
                input: in_buf,
                weight: weight_buf,
                output: out_buf,
                bias: 0,
            },
            &self.timing,
            &mut candidates,
            &mut self.scratch,
        )?;
        self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.scratch.len());
        if self.scratch.len() > before {
            self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
        }

        let Some((plan, workspace, _)) = selected else {
            return Err(InferError::InvalidArgument(format!(
                "No strict FP32 cuDNN convolution for MoESR {cin} to {cout} channels within the workspace limit"
            )));
        };

        self.workspace_bytes = self.workspace_bytes.max(workspace);
        self.timed_plans += 1;
        if let Some(json) = CudnnConvGraph::plan_json(&plan)
            && !json.is_empty()
        {
            self.plan_cache.json_plans.insert(
                key,
                JsonPlanChoice {
                    math: SAVED_PLAN_MARKER,
                    workspace: workspace as u64,
                    json,
                },
            );
        }
        self.plans.insert(
            key,
            CudnnBackendPlan {
                graph: Some(graph),
                plan,
                workspace,
            },
        );
        Ok(())
    }

    pub(super) fn prepare_plans_fp32(&mut self, h: i32, w: i32) -> Result<()> {
        self.make_plan_fp32(h, w, 3, CHANNELS)?;
        if !self.fused_gate {
            self.make_plan_fp32(h, w, CHANNELS, 2 * FULL_HIDDEN)?;
            self.make_plan_fp32(h, w, FULL_HIDDEN, CHANNELS)?;
        }
        self.make_plan_fp32(h, w, CHANNELS, CHANNELS / 4)?;
        if !self.fused_gate {
            self.make_plan_fp32(h / 2, w / 2, CHANNELS, 2 * REDUCED_HIDDEN)?;
            self.make_plan_fp32(h / 2, w / 2, REDUCED_HIDDEN, CHANNELS)?;
        }
        self.make_plan_fp32(h / 2, w / 2, CHANNELS, 4 * CHANNELS)?;
        self.make_plan_fp32(h, w, CHANNELS, 3 * (SCALE as usize) * (SCALE as usize))?;
        Ok(())
    }

    fn run_block_fp32_fused(
        &self,
        stream: CUstream,
        block: &Block,
        next: Option<&Block>,
        value: CUdeviceptr,
        dims: Fp32BlockDims,
    ) -> Result<()> {
        let Fp32BlockDims { h, w, hidden } = dims;
        let pixels = self.padded.n * h * w;
        let mut tiles_x = (w + 7) / 8;
        let mut tiles_y = (h + 7) / 8;
        let blocks: u32 = narrow(tiles_x * tiles_y * self.padded.n, "MoESR FP32 tile count")?;
        let mut hid = narrow::<usize, i32>(hidden, "MoESR hidden channels")?;
        let mut hh = h;
        let mut ww = w;

        let mut g_ptr = self.gated.as_ptr();
        let mut br_ptr = self.projected.as_ptr();
        let mut n_ptr = self.normalized.as_ptr();
        let mut ew = self.weights + (block.expand.weight as u64);
        let mut eb = self.weights + (block.expand.bias as u64);
        let mut expand_params: [*mut c_void; 10] = [
            (&mut g_ptr as *mut u64).cast(),
            (&mut br_ptr as *mut u64).cast(),
            (&mut n_ptr as *mut u64).cast(),
            (&mut ew as *mut u64).cast(),
            (&mut eb as *mut u64).cast(),
            (&mut hid as *mut i32).cast(),
            (&mut hh as *mut i32).cast(),
            (&mut ww as *mut i32).cast(),
            (&mut tiles_x as *mut i32).cast(),
            (&mut tiles_y as *mut i32).cast(),
        ];
        launch_kernel(
            self.shared.functions[KernelFn::ExpandGateFp32 as usize],
            stream,
            (blocks, 1, 1),
            (256, 1, 1),
            EXPAND_FP32_SHARED_BYTES,
            &mut expand_params,
        )?;

        {
            let mut sq_w = self.weights + (block.square.weight as u64);
            let mut sq_b = self.weights + (block.square.bias as u64);
            let mut rw_w = self.weights + (block.row.weight as u64);
            let mut rw_b = self.weights + (block.row.bias as u64);
            let mut cl_w = self.weights + (block.column.weight as u64);
            let mut cl_b = self.weights + (block.column.bias as u64);
            let mut px = pixels;
            let mut branch_params: [*mut c_void; 12] = [
                (&mut g_ptr as *mut u64).cast(),
                (&mut br_ptr as *mut u64).cast(),
                (&mut sq_w as *mut u64).cast(),
                (&mut sq_b as *mut u64).cast(),
                (&mut rw_w as *mut u64).cast(),
                (&mut rw_b as *mut u64).cast(),
                (&mut cl_w as *mut u64).cast(),
                (&mut cl_b as *mut u64).cast(),
                (&mut hid as *mut i32).cast(),
                (&mut hh as *mut i32).cast(),
                (&mut ww as *mut i32).cast(),
                (&mut px as *mut i32).cast(),
            ];
            self.launch(
                stream,
                KernelFn::GateBranchFp32,
                pixels * 24,
                &mut branch_params,
            )?;
        }

        let mut v_ptr = value;
        let mut pw = self.weights + (block.project.weight as u64);
        let mut pb = self.weights + (block.project.bias as u64);
        let mut gamma = self.weights + (block.gamma as u64);
        let mut nw = next.map_or(0, |b| self.weights + (b.norm_weight as u64));
        let mut nb = next.map_or(0, |b| self.weights + (b.norm_bias as u64));
        let kernel = if next.is_some() {
            KernelFn::ProjectNormFp32
        } else {
            KernelFn::ProjectResFp32
        };
        let mut proj_params: [*mut c_void; 13] = [
            (&mut v_ptr as *mut u64).cast(),
            (&mut n_ptr as *mut u64).cast(),
            (&mut g_ptr as *mut u64).cast(),
            (&mut pw as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut gamma as *mut u64).cast(),
            (&mut nw as *mut u64).cast(),
            (&mut nb as *mut u64).cast(),
            (&mut hid as *mut i32).cast(),
            (&mut hh as *mut i32).cast(),
            (&mut ww as *mut i32).cast(),
            (&mut tiles_x as *mut i32).cast(),
            (&mut tiles_y as *mut i32).cast(),
        ];
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            (blocks, 1, 1),
            (256, 1, 1),
            PROJECT_FP32_SHARED_BYTES,
            &mut proj_params,
        )?;
        Ok(())
    }

    fn run_blocks_fp32(
        &mut self,
        stream: CUstream,
        chain: &[Block],
        value: CUdeviceptr,
        h: i32,
        w: i32,
        hidden: usize,
    ) -> Result<()> {
        let pixels = self.padded.n * h * w;
        let norm_ptr = self.normalized.as_ptr();
        let proj_ptr = self.projected.as_ptr();
        let gated_ptr = self.gated.as_ptr();

        for i in 0..chain.len() {
            let block = chain[i];
            let next = if i + 1 < chain.len() {
                Some(&chain[i + 1])
            } else {
                None
            };
            if self.fused_gate {
                self.run_block_fp32_fused(
                    stream,
                    &block,
                    next,
                    value,
                    Fp32BlockDims { h, w, hidden },
                )?;
                continue;
            }
            self.conv(
                proj_ptr,
                norm_ptr,
                ConvDims {
                    h,
                    w,
                    cin: CHANNELS,
                    cout: 2 * hidden,
                },
                block.expand,
            )?;
            {
                let mut g_ptr = gated_ptr;
                let mut p_ptr = proj_ptr;
                let mut eb = self.weights + (block.expand.bias as u64);
                let mut sq_w = self.weights + (block.square.weight as u64);
                let mut sq_b = self.weights + (block.square.bias as u64);
                let mut rw_w = self.weights + (block.row.weight as u64);
                let mut rw_b = self.weights + (block.row.bias as u64);
                let mut cl_w = self.weights + (block.column.weight as u64);
                let mut cl_b = self.weights + (block.column.bias as u64);
                let mut hid = narrow::<usize, i32>(hidden, "MoESR hidden channels")?;
                let mut hh = h;
                let mut ww = w;
                let mut px = pixels;
                let mut gate_params: [*mut c_void; 13] = [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut p_ptr as *mut u64).cast(),
                    (&mut eb as *mut u64).cast(),
                    (&mut sq_w as *mut u64).cast(),
                    (&mut sq_b as *mut u64).cast(),
                    (&mut rw_w as *mut u64).cast(),
                    (&mut rw_b as *mut u64).cast(),
                    (&mut cl_w as *mut u64).cast(),
                    (&mut cl_b as *mut u64).cast(),
                    (&mut hid as *mut i32).cast(),
                    (&mut hh as *mut i32).cast(),
                    (&mut ww as *mut i32).cast(),
                    (&mut px as *mut i32).cast(),
                ];
                self.launch(
                    stream,
                    KernelFn::MishGateFp32,
                    pixels * hid,
                    &mut gate_params,
                )?;
            }
            self.conv(
                proj_ptr,
                gated_ptr,
                ConvDims {
                    h,
                    w,
                    cin: hidden,
                    cout: CHANNELS,
                },
                block.project,
            )?;
            if let Some(nb_block) = next {
                let mut v_ptr = value;
                let mut n_ptr = norm_ptr;
                let mut pr_ptr = proj_ptr;
                let mut pb = self.weights + (block.project.bias as u64);
                let mut gamma = self.weights + (block.gamma as u64);
                let mut nw = self.weights + (nb_block.norm_weight as u64);
                let mut nb = self.weights + (nb_block.norm_bias as u64);
                let mut px = pixels;
                let mut params: [*mut c_void; 8] = [
                    (&mut v_ptr as *mut u64).cast(),
                    (&mut n_ptr as *mut u64).cast(),
                    (&mut pr_ptr as *mut u64).cast(),
                    (&mut pb as *mut u64).cast(),
                    (&mut gamma as *mut u64).cast(),
                    (&mut nw as *mut u64).cast(),
                    (&mut nb as *mut u64).cast(),
                    (&mut px as *mut i32).cast(),
                ];
                self.launch(stream, KernelFn::ResidualNormFp32, pixels * 32, &mut params)?;
            } else {
                let mut v_ptr = value;
                let mut pr_ptr = proj_ptr;
                let mut pb = self.weights + (block.project.bias as u64);
                let mut gamma = self.weights + (block.gamma as u64);
                self.elementwise(
                    stream,
                    KernelFn::ResidualFp32,
                    pixels * count_per_pixel(CHANNELS)?,
                    &mut [
                        (&mut v_ptr as *mut u64).cast(),
                        (&mut pr_ptr as *mut u64).cast(),
                        (&mut pb as *mut u64).cast(),
                        (&mut gamma as *mut u64).cast(),
                    ],
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn forward_fp32(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        let pixels = self.padded.pixels_i32();
        let mut h = self.padded.h;
        let mut w = self.padded.w;
        let mut sh = self.shape.h;
        let mut sw = self.shape.w;
        let norm_ptr = self.normalized.as_ptr();
        let proj_ptr = self.projected.as_ptr();
        let init_ptr = self.initial.as_ptr();
        let state_ptr = self.state.as_ptr();
        let red_ptr = self.reduced.as_ptr();

        {
            let mut n_ptr = norm_ptr;
            let mut in_ptr = input;
            self.elementwise(
                stream,
                KernelFn::PackRgbFp32,
                pixels * 3,
                &mut [
                    (&mut n_ptr as *mut u64).cast(),
                    (&mut in_ptr as *mut u64).cast(),
                    (&mut sh as *mut i32).cast(),
                    (&mut sw as *mut i32).cast(),
                    (&mut h as *mut i32).cast(),
                    (&mut w as *mut i32).cast(),
                ],
            )?;
        }

        let first_filter = self.device_model.first;
        self.conv(
            proj_ptr,
            norm_ptr,
            ConvDims {
                h,
                w,
                cin: 3,
                cout: CHANNELS,
            },
            first_filter,
        )?;

        let groups = self.device_model.groups;
        let first_block = groups[0].full[0];
        {
            let mut st = state_ptr;
            let mut ini = init_ptr;
            let mut n_ptr = norm_ptr;
            let mut pr = proj_ptr;
            let mut fb = self.weights + (first_filter.bias as u64);
            let mut nw = self.weights + (first_block.norm_weight as u64);
            let mut nb = self.weights + (first_block.norm_bias as u64);
            let mut px = pixels;
            let mut params: [*mut c_void; 8] = [
                (&mut st as *mut u64).cast(),
                (&mut ini as *mut u64).cast(),
                (&mut n_ptr as *mut u64).cast(),
                (&mut pr as *mut u64).cast(),
                (&mut fb as *mut u64).cast(),
                (&mut nw as *mut u64).cast(),
                (&mut nb as *mut u64).cast(),
                (&mut px as *mut i32).cast(),
            ];
            self.launch(
                stream,
                KernelFn::InputBiasNormFp32,
                pixels * 32,
                &mut params,
            )?;
        }

        for g in 0..groups.len() {
            let group = groups[g];
            self.run_blocks_fp32(stream, &group.full, state_ptr, h, w, FULL_HIDDEN)?;
            self.conv(
                proj_ptr,
                state_ptr,
                ConvDims {
                    h,
                    w,
                    cin: CHANNELS,
                    cout: CHANNELS / 4,
                },
                group.down,
            )?;
            {
                let mut r_ptr = red_ptr;
                let mut n_ptr = norm_ptr;
                let mut pr = proj_ptr;
                let mut db = self.weights + (group.down.bias as u64);
                let mut nw = self.weights + (group.reduced[0].norm_weight as u64);
                let mut nb = self.weights + (group.reduced[0].norm_bias as u64);
                let mut hh = h / 2;
                let mut ww = w / 2;
                let mut px = pixels / 4;
                let mut params: [*mut c_void; 9] = [
                    (&mut r_ptr as *mut u64).cast(),
                    (&mut n_ptr as *mut u64).cast(),
                    (&mut pr as *mut u64).cast(),
                    (&mut db as *mut u64).cast(),
                    (&mut nw as *mut u64).cast(),
                    (&mut nb as *mut u64).cast(),
                    (&mut hh as *mut i32).cast(),
                    (&mut ww as *mut i32).cast(),
                    (&mut px as *mut i32).cast(),
                ];
                self.launch(
                    stream,
                    KernelFn::ReduceNormFp32,
                    (pixels / 4) * 32,
                    &mut params,
                )?;
            }
            self.run_blocks_fp32(
                stream,
                &group.reduced,
                red_ptr,
                h / 2,
                w / 2,
                REDUCED_HIDDEN,
            )?;
            self.conv(
                proj_ptr,
                red_ptr,
                ConvDims {
                    h: h / 2,
                    w: w / 2,
                    cin: CHANNELS,
                    cout: 4 * CHANNELS,
                },
                group.up,
            )?;
            if g + 1 < groups.len() {
                let next_block = groups[g + 1].full[0];
                let mut st = state_ptr;
                let mut n_ptr = norm_ptr;
                let mut pr = proj_ptr;
                let mut ub = self.weights + (group.up.bias as u64);
                let mut nw = self.weights + (next_block.norm_weight as u64);
                let mut nb = self.weights + (next_block.norm_bias as u64);
                let mut hh = h;
                let mut ww = w;
                let mut px = pixels;
                let mut params: [*mut c_void; 9] = [
                    (&mut st as *mut u64).cast(),
                    (&mut n_ptr as *mut u64).cast(),
                    (&mut pr as *mut u64).cast(),
                    (&mut ub as *mut u64).cast(),
                    (&mut nw as *mut u64).cast(),
                    (&mut nb as *mut u64).cast(),
                    (&mut hh as *mut i32).cast(),
                    (&mut ww as *mut i32).cast(),
                    (&mut px as *mut i32).cast(),
                ];
                self.launch(
                    stream,
                    KernelFn::ExpandResidualNormFp32,
                    pixels * 32,
                    &mut params,
                )?;
            } else {
                let mut st = state_ptr;
                let mut ini = init_ptr;
                let mut pr = proj_ptr;
                let mut ub = self.weights + (group.up.bias as u64);
                let mut hh = h;
                let mut ww = w;
                self.elementwise(
                    stream,
                    KernelFn::ExpandResidualAddFp32,
                    pixels * count_per_pixel(CHANNELS)?,
                    &mut [
                        (&mut st as *mut u64).cast(),
                        (&mut ini as *mut u64).cast(),
                        (&mut pr as *mut u64).cast(),
                        (&mut ub as *mut u64).cast(),
                        (&mut hh as *mut i32).cast(),
                        (&mut ww as *mut i32).cast(),
                    ],
                )?;
            }
        }

        let last_filter = self.device_model.last;
        self.conv(
            proj_ptr,
            state_ptr,
            ConvDims {
                h,
                w,
                cin: CHANNELS,
                cout: 3 * (SCALE as usize) * (SCALE as usize),
            },
            last_filter,
        )?;
        let mut out_ptr = output;
        let mut pr = proj_ptr;
        let mut lb = self.weights + (last_filter.bias as u64);
        let mut out_h = SCALE * self.shape.h;
        let mut out_w = SCALE * self.shape.w;
        self.elementwise(
            stream,
            KernelFn::OutputFp32,
            self.shape.pixels_i32() * 3 * SCALE * SCALE,
            &mut [
                (&mut out_ptr as *mut u64).cast(),
                (&mut pr as *mut u64).cast(),
                (&mut lb as *mut u64).cast(),
                (&mut out_h as *mut i32).cast(),
                (&mut out_w as *mut i32).cast(),
                (&mut h as *mut i32).cast(),
                (&mut w as *mut i32).cast(),
            ],
        )?;
        Ok(())
    }
}
