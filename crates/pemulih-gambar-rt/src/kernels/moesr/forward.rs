//! Forward pass: per-layer kernel launches, cuDNN conv helpers, the fused gate/projection path, and execution.

use std::collections::hash_map::Entry;
use std::ffi::c_void;

use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::{
    bind_conv_variant, cudnn_backend_execute, launch_kernel, memcpy_d_to_d_async,
};

use super::network::{Block, Filter};
use super::{
    CHANNELS, FULL_HIDDEN, FUSED_COLS, FUSED_ROWS, FUSED_SHARED_FULL_F16, FUSED_SHARED_FULL_F32,
    FUSED_SHARED_REDUCED_F16, FUSED_SHARED_REDUCED_F32, KernelFn, MoesrSession,
    PROJECT_SHARED_BYTES, REDUCED_HIDDEN, RGB_LANES, SCALE, THREADS, count_per_pixel, expand_width,
    lanes,
};
use crate::error::{Result, narrow};
use crate::kernels::ConvDims;

impl MoesrSession {
    /// Grid size of the tiled kernels, one block per tile of the whole batch.
    fn tile_blocks(&self, tiles_x: i32, tiles_y: i32) -> Result<u32> {
        narrow(tiles_x * tiles_y * self.padded.n, "MoESR tile count")
    }

    pub(super) fn launch(
        &self,
        stream: CUstream,
        kernel: KernelFn,
        lanes_count: i32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let block = if matches!(kernel, KernelFn::GateFull | KernelFn::GateReduced) {
            64
        } else {
            THREADS
        };
        let grid_x = narrow((lanes_count + block - 1) / block, "MoESR launch size")?;
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            (grid_x, 1, 1),
            (narrow(block, "MoESR block size")?, 1, 1),
            0,
            params,
        )?;
        Ok(())
    }

    pub(super) fn elementwise(
        &self,
        stream: CUstream,
        kernel: KernelFn,
        count: i32,
        prefix: &mut [*mut c_void],
    ) -> Result<()> {
        let mut cnt = count;
        let mut params = Vec::with_capacity(prefix.len() + 1);
        params.extend_from_slice(prefix);
        params.push((&mut cnt as *mut i32).cast());
        self.launch(stream, kernel, count, &mut params)
    }

    pub(super) fn conv(
        &mut self,
        out: CUdeviceptr,
        input: CUdeviceptr,
        dims: ConvDims,
        filter: Filter,
    ) -> Result<()> {
        let ConvDims { h, w, cin, cout } = dims;

        let key = self.plan_shape(h, w, cin, cout)?;
        let weight_ptr = self.weights + (filter.weight as u64);
        let scratch_ptr = self.scratch.as_ptr();
        let binding = [out, input, weight_ptr, scratch_ptr];
        let cudnn = self.cudnn_raw();
        let variant = match self.variants.entry(binding) {
            Entry::Occupied(slot) => slot.into_mut(),
            Entry::Vacant(slot) => {
                slot.insert(bind_conv_variant(input, weight_ptr, out, scratch_ptr, 0)?)
            }
        };
        cudnn_backend_execute(cudnn, &self.plans[&key].plan, variant)?;
        Ok(())
    }

    fn project_fused(
        &self,
        launch: &FusedLaunch,
        mut value: CUdeviceptr,
        mut norm_out: CUdeviceptr,
        mut input: CUdeviceptr,
        params_block: &Block,
        next: Option<&Block>,
    ) -> Result<()> {
        let FusedLaunch {
            stream,
            mut h,
            mut w,
            full,
            ..
        } = *launch;

        let mut tiles_x = (w + 15) / 16;
        let mut tiles_y = (h + 15) / 16;
        let mut weight = self.weights + (params_block.project.weight as u64);
        let mut bias = self.weights + (params_block.project.bias as u64);
        let mut gamma = self.weights + (params_block.gamma as u64);
        let mut nw = next.map_or(0, |b| self.weights + (b.norm_weight as u64));
        let mut nb = next.map_or(0, |b| self.weights + (b.norm_bias as u64));
        let kernel = match (full, self.accumulate_fp16, next.is_some()) {
            (true, true, true) => KernelFn::ProjectFullNormF16,
            (true, true, false) => KernelFn::ProjectFullResF16,
            (true, false, true) => KernelFn::ProjectFullNormF32,
            (true, false, false) => KernelFn::ProjectFullResF32,
            (false, true, true) => KernelFn::ProjectReducedNormF16,
            (false, true, false) => KernelFn::ProjectReducedResF16,
            (false, false, true) => KernelFn::ProjectReducedNormF32,
            (false, false, false) => KernelFn::ProjectReducedResF32,
        };
        let mut params: [*mut c_void; 12] = [
            (&mut value as *mut u64).cast(),
            (&mut norm_out as *mut u64).cast(),
            (&mut input as *mut u64).cast(),
            (&mut weight as *mut u64).cast(),
            (&mut bias as *mut u64).cast(),
            (&mut gamma as *mut u64).cast(),
            (&mut nw as *mut u64).cast(),
            (&mut nb as *mut u64).cast(),
            (&mut h as *mut i32).cast(),
            (&mut w as *mut i32).cast(),
            (&mut tiles_x as *mut i32).cast(),
            (&mut tiles_y as *mut i32).cast(),
        ];
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            (self.tile_blocks(tiles_x, tiles_y)?, 1, 1),
            (128, 1, 1),
            PROJECT_SHARED_BYTES,
            &mut params,
        )?;
        Ok(())
    }

    fn expand_gate(
        &self,
        launch: &FusedLaunch,
        mut input: CUdeviceptr,
        filter: Filter,
    ) -> Result<()> {
        let FusedLaunch {
            stream,
            mut h,
            mut w,
            mut pixels,
            full,
        } = *launch;

        let mut tiles_x = (w + FUSED_COLS - 1) / FUSED_COLS;
        let mut tiles_y = (h + FUSED_ROWS - 1) / FUSED_ROWS;
        let mut out = self.gated.as_ptr();
        let mut branch = self.projected.as_ptr();
        let mut weight = self.weights + (filter.weight as u64);
        let mut bias = self.weights + (filter.bias as u64);
        let (kernel, shared) = match (full, self.accumulate_fp16) {
            (true, true) => (KernelFn::ExpandGateFullF16, FUSED_SHARED_FULL_F16),
            (true, false) => (KernelFn::ExpandGateFullF32, FUSED_SHARED_FULL_F32),
            (false, true) => (KernelFn::ExpandGateReducedF16, FUSED_SHARED_REDUCED_F16),
            (false, false) => (KernelFn::ExpandGateReducedF32, FUSED_SHARED_REDUCED_F32),
        };
        let mut params: [*mut c_void; 10] = [
            (&mut out as *mut u64).cast(),
            (&mut branch as *mut u64).cast(),
            (&mut input as *mut u64).cast(),
            (&mut weight as *mut u64).cast(),
            (&mut bias as *mut u64).cast(),
            (&mut h as *mut i32).cast(),
            (&mut w as *mut i32).cast(),
            (&mut pixels as *mut i32).cast(),
            (&mut tiles_x as *mut i32).cast(),
            (&mut tiles_y as *mut i32).cast(),
        ];
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            (self.tile_blocks(tiles_x, tiles_y)?, 1, 1),
            (256, 1, 1),
            shared,
            &mut params,
        )?;
        Ok(())
    }

    fn gate_branch_tiled(
        &self,
        stream: CUstream,
        params_block: &Block,
        mut h: i32,
        mut w: i32,
        mut pixels: i32,
        full: bool,
    ) -> Result<()> {
        let mut tiles_x = (w + 15) / 16;
        let mut tiles_y = (h + 15) / 16;
        let mut out = self.gated.as_ptr();
        let mut branch = self.projected.as_ptr();
        let mut eb = self.weights + (params_block.expand.bias as u64);
        let mut sq_w = self.weights + (params_block.square.weight as u64);
        let mut sq_b = self.weights + (params_block.square.bias as u64);
        let mut rw_w = self.weights + (params_block.row.weight as u64);
        let mut rw_b = self.weights + (params_block.row.bias as u64);
        let mut cl_w = self.weights + (params_block.column.weight as u64);
        let mut cl_b = self.weights + (params_block.column.bias as u64);
        let kernel = if full {
            KernelFn::GateBranchFull
        } else {
            KernelFn::GateBranchReduced
        };
        let mut params: [*mut c_void; 14] = [
            (&mut out as *mut u64).cast(),
            (&mut branch as *mut u64).cast(),
            (&mut eb as *mut u64).cast(),
            (&mut sq_w as *mut u64).cast(),
            (&mut sq_b as *mut u64).cast(),
            (&mut rw_w as *mut u64).cast(),
            (&mut rw_b as *mut u64).cast(),
            (&mut cl_w as *mut u64).cast(),
            (&mut cl_b as *mut u64).cast(),
            (&mut h as *mut i32).cast(),
            (&mut w as *mut i32).cast(),
            (&mut pixels as *mut i32).cast(),
            (&mut tiles_x as *mut i32).cast(),
            (&mut tiles_y as *mut i32).cast(),
        ];
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            (self.tile_blocks(tiles_x, tiles_y)?, 1, 1),
            (256, 1, 1),
            0,
            &mut params,
        )?;
        Ok(())
    }

    fn run_blocks(
        &mut self,
        stream: CUstream,
        chain: &[Block],
        value: CUdeviceptr,
        h: i32,
        w: i32,
        hidden: usize,
    ) -> Result<()> {
        let pixels = self.padded.n * h * w;
        let full = hidden == FULL_HIDDEN;
        let norm_ptr = self.normalized.as_ptr();
        let proj_ptr = self.projected.as_ptr();
        let gated_ptr = self.gated.as_ptr();

        for i in 0..chain.len() {
            let params_block = chain[i];
            let next = if i + 1 < chain.len() {
                Some(&chain[i + 1])
            } else {
                None
            };
            if self.fused_gate {
                let launch = FusedLaunch {
                    stream,
                    h,
                    w,
                    pixels,
                    full,
                };
                self.expand_gate(&launch, norm_ptr, params_block.expand)?;
                self.gate_branch_tiled(stream, &params_block, h, w, pixels, full)?;
                self.project_fused(&launch, value, norm_ptr, gated_ptr, &params_block, next)?;
            } else {
                self.conv(
                    proj_ptr,
                    norm_ptr,
                    ConvDims {
                        h,
                        w,
                        cin: CHANNELS,
                        cout: expand_width(hidden),
                    },
                    params_block.expand,
                )?;
                let mut g_ptr = gated_ptr;
                let mut p_ptr = proj_ptr;
                let mut eb = self.weights + (params_block.expand.bias as u64);
                let mut sq_w = self.weights + (params_block.square.weight as u64);
                let mut sq_b = self.weights + (params_block.square.bias as u64);
                let mut rw_w = self.weights + (params_block.row.weight as u64);
                let mut rw_b = self.weights + (params_block.row.bias as u64);
                let mut cl_w = self.weights + (params_block.column.weight as u64);
                let mut cl_b = self.weights + (params_block.column.bias as u64);
                let mut hh = h;
                let mut ww = w;
                let mut px = pixels;
                let mut gate_params: [*mut c_void; 12] = [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut p_ptr as *mut u64).cast(),
                    (&mut eb as *mut u64).cast(),
                    (&mut sq_w as *mut u64).cast(),
                    (&mut sq_b as *mut u64).cast(),
                    (&mut rw_w as *mut u64).cast(),
                    (&mut rw_b as *mut u64).cast(),
                    (&mut cl_w as *mut u64).cast(),
                    (&mut cl_b as *mut u64).cast(),
                    (&mut hh as *mut i32).cast(),
                    (&mut ww as *mut i32).cast(),
                    (&mut px as *mut i32).cast(),
                ];
                self.launch(
                    stream,
                    if full {
                        KernelFn::GateFull
                    } else {
                        KernelFn::GateReduced
                    },
                    pixels * count_per_pixel(hidden.div_ceil(4))?,
                    &mut gate_params,
                )?;
                self.conv(
                    proj_ptr,
                    gated_ptr,
                    ConvDims {
                        h,
                        w,
                        cin: lanes(hidden),
                        cout: CHANNELS,
                    },
                    params_block.project,
                )?;
                if let Some(nb_block) = next {
                    let mut v_ptr = value;
                    let mut n_ptr = norm_ptr;
                    let mut pr_ptr = proj_ptr;
                    let mut pb = self.weights + (params_block.project.bias as u64);
                    let mut gamma = self.weights + (params_block.gamma as u64);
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
                    self.launch(stream, KernelFn::ResidualNorm, pixels * 32, &mut params)?;
                } else {
                    let mut v_ptr = value;
                    let mut pr_ptr = proj_ptr;
                    let mut pb = self.weights + (params_block.project.bias as u64);
                    let mut gamma = self.weights + (params_block.gamma as u64);
                    self.elementwise(
                        stream,
                        KernelFn::Residual,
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
        }
        Ok(())
    }

    pub(super) fn forward(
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
                if self.fp16 {
                    KernelFn::PackF16
                } else {
                    KernelFn::PackF32
                },
                pixels * count_per_pixel(RGB_LANES)?,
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
                cin: RGB_LANES,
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
            self.launch(stream, KernelFn::InputBiasNorm, pixels * 32, &mut params)?;
        }

        for g in 0..groups.len() {
            let group = groups[g];
            self.run_blocks(stream, &group.full, state_ptr, h, w, FULL_HIDDEN)?;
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
                self.launch(stream, KernelFn::ReduceNorm, (pixels / 4) * 32, &mut params)?;
            }
            self.run_blocks(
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
                    KernelFn::ExpandResidualNorm,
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
                    KernelFn::ExpandResidualAdd,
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
            if self.fp16 {
                KernelFn::OutputF16
            } else {
                KernelFn::OutputF32
            },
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

    pub(super) fn run_forward(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        if self.fp32 {
            self.forward_fp32(input, output, stream)
        } else {
            self.forward(input, output, stream)
        }
    }

    pub(super) fn execute(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        target: CUstream,
    ) -> Result<()> {
        if let Some(exec) = &self.executable {
            let input_bytes = self.shape.rgb_len(self.fp16);
            if input != self.stage_in.as_ptr() {
                memcpy_d_to_d_async(self.stage_in.as_ptr(), input, input_bytes, target)?;
            }
            exec.launch(target)?;
            if output != self.stage_out.as_ptr() {
                memcpy_d_to_d_async(
                    output,
                    self.stage_out.as_ptr(),
                    input_bytes * (SCALE as usize) * (SCALE as usize),
                    target,
                )?;
            }
            return Ok(());
        }
        self.bind_stream(target)?;
        self.run_forward(input, output, target)
    }
}

/// Stream and plane shared by the fused expand/gate/project kernels of one block.
#[derive(Clone, Copy)]
struct FusedLaunch {
    stream: CUstream,
    h: i32,
    w: i32,
    pixels: i32,
    full: bool,
}
