//! Reduced-precision NHWC forward pass using cuDNN backend plans.

use super::network::Filter;
use super::{
    BLOCKS, CHANNELS, EXPAND_SHARED_BYTES, Gfisrv2Session, HIDDEN, KernelFn, PROJECT_SHARED_BYTES,
    RGB_LANES, SCALE, THREADS, conv_channels,
};
use crate::error::Result;
use crate::kernels::ConvDims;
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::{PlanShape, bind_conv_variant, cudnn_backend_execute};
use std::collections::hash_map::Entry;

impl Gfisrv2Session {
    fn conv_nhwc(
        &mut self,
        out: CUdeviceptr,
        input: CUdeviceptr,
        dims: ConvDims,
        filter: Filter,
    ) -> Result<()> {
        let ConvDims { h, w, .. } = dims;
        let (cin, cout) = conv_channels(dims)?;

        let key: PlanShape = [self.shape.n, h, w, cin, cout];
        let weight_ptr = self.dev_ptr(filter.weight);
        let scratch_ptr = self.cudnn_scratch.as_ptr();
        let binding = [out, input, weight_ptr, scratch_ptr];
        let cudnn = self.cudnn_raw();
        let variant = match self.variants.entry(binding) {
            Entry::Occupied(slot) => slot.into_mut(),
            Entry::Vacant(slot) => {
                slot.insert(bind_conv_variant(input, weight_ptr, out, scratch_ptr, 0)?)
            }
        };
        cudnn_backend_execute(cudnn, &self.backend_plans[&key].plan, variant)?;
        Ok(())
    }

    pub(super) fn forward_nhwc(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        let h = self.shape.h;
        let w = self.shape.w;
        let w_freq = w / 2 + 1;
        let pixels_per_image = self.shape.pixels_i32();
        let total_pixels = self.shape.area_i32();
        let pix_tiles_per_image = (pixels_per_image + 31) / 32;
        let bin_tiles_32 = (self.bins + 31) / 32;
        let bin_tiles_64 = (self.bins + 63) / 64;
        let tile16_tx = (w + 15) / 16;
        let tile16_ty = (h + 15) / 16;
        let spec_tx = if self.half_io() {
            (w_freq + 15) / 16
        } else {
            (w_freq + 7) / 8
        };
        let spec_ty = if self.half_io() {
            tile16_ty
        } else {
            (h + 7) / 8
        };
        let rms48_blocks = (total_pixels * 8 + THREADS - 1) / THREADS;
        let expand_half_acc = self.half_io() && !self.fp32_accum;
        let project_half_acc = self.half_io() && !self.fp32_accum && !self.fp32_project_accum;

        let init_ptr = self.initial.as_ptr();
        let state_ptr = self.state.as_ptr();
        let norm_ptr = self.norm.as_ptr();
        let proj_ptr = self.projected.as_ptr();
        let gated_ptr = self.gated.as_ptr();
        let fft_ptr = self.fft_buf.as_ptr();
        let spec_ptr = self.spectrum.as_ptr();

        let fourier_gate = proj_ptr;
        let total_pixels_wide = u64::from(total_pixels.unsigned_abs());
        let branch_val = proj_ptr + total_pixels_wide * 32 * 2;
        let branch_gate = proj_ptr + total_pixels_wide * 56 * 2;

        {
            let mut g = gated_ptr;
            let mut inp = input;
            let mut h_arg = h;
            let mut w_arg = w;
            self.launch(
                stream,
                if self.half_io() {
                    KernelFn::PackRgbF16
                } else {
                    KernelFn::PackRgbF32
                },
                total_pixels,
                &mut [
                    (&mut g as *mut u64).cast(),
                    (&mut inp as *mut u64).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                ],
            )?;
        }

        let first = self.dev_model.first;
        let b0_norm = self.dev_model.body[0].norm;
        self.conv_nhwc(
            proj_ptr,
            gated_ptr,
            ConvDims {
                h,
                w,
                cin: RGB_LANES,
                cout: CHANNELS,
            },
            first,
        )?;
        {
            let mut st = state_ptr;
            let mut ini = init_ptr;
            let mut n = norm_ptr;
            let mut pr = proj_ptr;
            let mut fb = self.dev_ptr(first.bias);
            let mut ns = self.dev_ptr(b0_norm.scale);
            let mut no = self.dev_ptr(b0_norm.offset);
            let mut px = total_pixels;
            self.launch_grid(
                stream,
                if self.half_io() {
                    KernelFn::InputBiasRmsF16
                } else {
                    KernelFn::InputBiasRmsMixed
                },
                rms48_blocks,
                THREADS,
                0,
                &mut [
                    (&mut st as *mut u64).cast(),
                    (&mut ini as *mut u64).cast(),
                    (&mut n as *mut u64).cast(),
                    (&mut pr as *mut u64).cast(),
                    (&mut fb as *mut u64).cast(),
                    (&mut ns as *mut u64).cast(),
                    (&mut no as *mut u64).cast(),
                    (&mut px as *mut i32).cast(),
                ],
            )?;
        }

        for i in 0..BLOCKS {
            let block = self.dev_model.body[i];
            if self.fused_conv {
                {
                    let mut g = gated_ptr;
                    let mut fbuf = fft_ptr;
                    let mut fg = fourier_gate;
                    let mut bv = branch_val;
                    let mut bg = branch_gate;
                    let mut n = norm_ptr;
                    let mut ew = self.dev_ptr(block.expand.weight);
                    let mut eb = self.dev_ptr(block.expand.bias);
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut ppi = pixels_per_image;
                    let mut tp = total_pixels;
                    let mut tx = tile16_tx;
                    let mut ty = tile16_ty;
                    self.launch_grid(
                        stream,
                        if expand_half_acc {
                            KernelFn::ExpandGateF16
                        } else {
                            KernelFn::ExpandGateF32
                        },
                        self.shape.n * tile16_tx * tile16_ty * 4,
                        THREADS,
                        EXPAND_SHARED_BYTES,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut fbuf as *mut u64).cast(),
                            (&mut fg as *mut u64).cast(),
                            (&mut bv as *mut u64).cast(),
                            (&mut bg as *mut u64).cast(),
                            (&mut n as *mut u64).cast(),
                            (&mut ew as *mut u64).cast(),
                            (&mut eb as *mut u64).cast(),
                            (&mut h_arg as *mut i32).cast(),
                            (&mut w_arg as *mut i32).cast(),
                            (&mut ppi as *mut i32).cast(),
                            (&mut tp as *mut i32).cast(),
                            (&mut tx as *mut i32).cast(),
                            (&mut ty as *mut i32).cast(),
                        ],
                    )?;
                }
                {
                    let mut g = gated_ptr;
                    let mut bv = branch_val;
                    let mut bg = branch_gate;
                    let mut b0w = self.dev_ptr(block.bands[0].weight);
                    let mut b0b = self.dev_ptr(block.bands[0].bias);
                    let mut b1w = self.dev_ptr(block.bands[1].weight);
                    let mut b1b = self.dev_ptr(block.bands[1].bias);
                    let mut b2w = self.dev_ptr(block.bands[2].weight);
                    let mut b2b = self.dev_ptr(block.bands[2].bias);
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut tp = total_pixels;
                    let mut tx = tile16_tx;
                    let mut ty = tile16_ty;
                    self.launch_grid(
                        stream,
                        KernelFn::BranchDwGateCompact,
                        self.shape.n * tile16_tx * tile16_ty,
                        THREADS,
                        0,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut bv as *mut u64).cast(),
                            (&mut bg as *mut u64).cast(),
                            (&mut b0w as *mut u64).cast(),
                            (&mut b0b as *mut u64).cast(),
                            (&mut b1w as *mut u64).cast(),
                            (&mut b1b as *mut u64).cast(),
                            (&mut b2w as *mut u64).cast(),
                            (&mut b2b as *mut u64).cast(),
                            (&mut h_arg as *mut i32).cast(),
                            (&mut w_arg as *mut i32).cast(),
                            (&mut tp as *mut i32).cast(),
                            (&mut tx as *mut i32).cast(),
                            (&mut ty as *mut i32).cast(),
                        ],
                    )?;
                }
            } else {
                self.conv_nhwc(
                    proj_ptr,
                    norm_ptr,
                    ConvDims {
                        h,
                        w,
                        cin: CHANNELS,
                        cout: 2 * HIDDEN,
                    },
                    block.expand,
                )?;
                {
                    let mut g = gated_ptr;
                    let mut pr = proj_ptr;
                    let mut eb = self.dev_ptr(block.expand.bias);
                    self.launch(
                        stream,
                        KernelFn::GatePlainNhwc,
                        total_pixels * 20,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut pr as *mut u64).cast(),
                            (&mut eb as *mut u64).cast(),
                        ],
                    )?;
                }
                {
                    let mut g = gated_ptr;
                    let mut pr = proj_ptr;
                    let mut eb = self.dev_ptr(block.expand.bias);
                    let mut b0w = self.dev_ptr(block.bands[0].weight);
                    let mut b0b = self.dev_ptr(block.bands[0].bias);
                    let mut b1w = self.dev_ptr(block.bands[1].weight);
                    let mut b1b = self.dev_ptr(block.bands[1].bias);
                    let mut b2w = self.dev_ptr(block.bands[2].weight);
                    let mut b2b = self.dev_ptr(block.bands[2].bias);
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut tx = tile16_tx;
                    let mut ty = tile16_ty;
                    self.launch_grid(
                        stream,
                        KernelFn::BranchDwGateNhwc,
                        self.shape.n * tile16_tx * tile16_ty,
                        THREADS,
                        0,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut pr as *mut u64).cast(),
                            (&mut eb as *mut u64).cast(),
                            (&mut b0w as *mut u64).cast(),
                            (&mut b0b as *mut u64).cast(),
                            (&mut b1w as *mut u64).cast(),
                            (&mut b1b as *mut u64).cast(),
                            (&mut b2w as *mut u64).cast(),
                            (&mut b2b as *mut u64).cast(),
                            (&mut h_arg as *mut i32).cast(),
                            (&mut w_arg as *mut i32).cast(),
                            (&mut tx as *mut i32).cast(),
                            (&mut ty as *mut i32).cast(),
                        ],
                    )?;
                }
                {
                    let mut fbuf = fft_ptr;
                    let mut pr = proj_ptr;
                    let mut eb = self.dev_ptr(block.expand.bias);
                    let mut ppi = pixels_per_image;
                    let mut ptpi = pix_tiles_per_image;
                    self.launch_grid(
                        stream,
                        KernelFn::ExtractFourierNhwc,
                        self.shape.n * pix_tiles_per_image,
                        THREADS,
                        0,
                        &mut [
                            (&mut fbuf as *mut u64).cast(),
                            (&mut pr as *mut u64).cast(),
                            (&mut eb as *mut u64).cast(),
                            (&mut ppi as *mut i32).cast(),
                            (&mut ptpi as *mut i32).cast(),
                        ],
                    )?;
                }
            }

            {
                let fft = self.fft.as_ref().expect("cuFFT initialized");
                fft.r2c_plan.exec_r2c(fft_ptr, spec_ptr)?;
            }
            {
                let mut fa = self.freq_a_ptr;
                let mut sp = spec_ptr;
                let mut ps = self.dev_ptr(block.fft.pre.scale);
                let mut po = self.dev_ptr(block.fft.pre.offset);
                let mut b_arg = self.bins;
                let mut bt = bin_tiles_32;
                let mut fs = self.fft_scale;
                self.launch_grid(
                    stream,
                    if self.half_io() {
                        KernelFn::PackRmsFftF16
                    } else {
                        KernelFn::PackRmsFftF32
                    },
                    self.shape.n * bin_tiles_32,
                    THREADS,
                    0,
                    &mut [
                        (&mut fa as *mut u64).cast(),
                        (&mut sp as *mut u64).cast(),
                        (&mut ps as *mut u64).cast(),
                        (&mut po as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut bt as *mut i32).cast(),
                        (&mut fs as *mut f32).cast(),
                    ],
                )?;
            }
            {
                let mut fb = self.freq_b_ptr;
                let mut fa = self.freq_a_ptr;
                let mut pw = self.dev_ptr(block.fft.position.weight);
                let mut pb = self.dev_ptr(block.fft.position.bias);
                let mut h_arg = h;
                let mut wf = w_freq;
                let mut stx = spec_tx;
                let mut sty = spec_ty;
                self.launch_grid(
                    stream,
                    if self.half_io() {
                        KernelFn::SpectralDwResF16
                    } else {
                        KernelFn::SpectralDwResF32
                    },
                    self.shape.n * spec_tx * spec_ty,
                    THREADS,
                    0,
                    &mut [
                        (&mut fb as *mut u64).cast(),
                        (&mut fa as *mut u64).cast(),
                        (&mut pw as *mut u64).cast(),
                        (&mut pb as *mut u64).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut wf as *mut i32).cast(),
                        (&mut stx as *mut i32).cast(),
                        (&mut sty as *mut i32).cast(),
                    ],
                )?;
            }
            {
                let mut sp = spec_ptr;
                let mut fb = self.freq_b_ptr;
                let mut pw = self.dev_ptr(block.fft.project.weight);
                let mut pb = self.dev_ptr(block.fft.project.bias);
                let mut b_arg = self.bins;
                let mut bt = bin_tiles_64;
                self.launch_grid(
                    stream,
                    if self.half_io() {
                        KernelFn::SpectralProjGeluUnpackF16
                    } else {
                        KernelFn::SpectralProjGeluUnpackF32
                    },
                    self.shape.n * bin_tiles_64,
                    128,
                    0,
                    &mut [
                        (&mut sp as *mut u64).cast(),
                        (&mut fb as *mut u64).cast(),
                        (&mut pw as *mut u64).cast(),
                        (&mut pb as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut bt as *mut i32).cast(),
                    ],
                )?;
            }
            {
                let fft = self.fft.as_ref().expect("cuFFT initialized");
                fft.c2r_plan.exec_c2r(spec_ptr, fft_ptr)?;
            }

            if self.fused_conv {
                {
                    let mut g = gated_ptr;
                    let mut fbuf = fft_ptr;
                    let mut fg = fourier_gate;
                    let mut ps = self.dev_ptr(block.fft.post.scale);
                    let mut po = self.dev_ptr(block.fft.post.offset);
                    let mut ppi = pixels_per_image;
                    let mut ptpi = pix_tiles_per_image;
                    let mut fs = self.fft_scale;
                    self.launch_grid(
                        stream,
                        KernelFn::ScalePostRmsGateCompact,
                        self.shape.n * pix_tiles_per_image,
                        THREADS,
                        0,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut fbuf as *mut u64).cast(),
                            (&mut fg as *mut u64).cast(),
                            (&mut ps as *mut u64).cast(),
                            (&mut po as *mut u64).cast(),
                            (&mut ppi as *mut i32).cast(),
                            (&mut ptpi as *mut i32).cast(),
                            (&mut fs as *mut f32).cast(),
                        ],
                    )?;
                }

                let (project_k, ns, no) = if i + 1 < BLOCKS {
                    let next_norm = self.dev_model.body[i + 1].norm;
                    let k = if !self.half_io() {
                        KernelFn::ProjectResNormF32
                    } else if project_half_acc {
                        KernelFn::ProjectResNormF16
                    } else {
                        KernelFn::ProjectResNormF16Acc32
                    };
                    (
                        k,
                        self.dev_ptr(next_norm.scale),
                        self.dev_ptr(next_norm.offset),
                    )
                } else {
                    let k = if !self.half_io() {
                        KernelFn::ProjectResToHalfF32
                    } else if project_half_acc {
                        KernelFn::ProjectResF16
                    } else {
                        KernelFn::ProjectResF16Acc32
                    };
                    (k, 0, 0)
                };
                let mut st = state_ptr;
                let mut n = norm_ptr;
                let mut g = gated_ptr;
                let mut pw = self.dev_ptr(block.project.weight);
                let mut pb = self.dev_ptr(block.project.bias);
                let mut ga = self.dev_ptr(block.gamma);
                let mut ns_ptr = ns;
                let mut no_ptr = no;
                let mut h_arg = h;
                let mut w_arg = w;
                let mut tx = tile16_tx;
                let mut ty = tile16_ty;
                self.launch_grid(
                    stream,
                    project_k,
                    self.shape.n * tile16_tx * tile16_ty,
                    128,
                    PROJECT_SHARED_BYTES,
                    &mut [
                        (&mut st as *mut u64).cast(),
                        (&mut n as *mut u64).cast(),
                        (&mut g as *mut u64).cast(),
                        (&mut pw as *mut u64).cast(),
                        (&mut pb as *mut u64).cast(),
                        (&mut ga as *mut u64).cast(),
                        (&mut ns_ptr as *mut u64).cast(),
                        (&mut no_ptr as *mut u64).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut w_arg as *mut i32).cast(),
                        (&mut tx as *mut i32).cast(),
                        (&mut ty as *mut i32).cast(),
                    ],
                )?;
            } else {
                {
                    let mut g = gated_ptr;
                    let mut fbuf = fft_ptr;
                    let mut pr = proj_ptr;
                    let mut eb = self.dev_ptr(block.expand.bias);
                    let mut ps = self.dev_ptr(block.fft.post.scale);
                    let mut po = self.dev_ptr(block.fft.post.offset);
                    let mut ppi = pixels_per_image;
                    let mut ptpi = pix_tiles_per_image;
                    let mut fs = self.fft_scale;
                    self.launch_grid(
                        stream,
                        KernelFn::ScalePostRmsGateNhwc,
                        self.shape.n * pix_tiles_per_image,
                        THREADS,
                        0,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut fbuf as *mut u64).cast(),
                            (&mut pr as *mut u64).cast(),
                            (&mut eb as *mut u64).cast(),
                            (&mut ps as *mut u64).cast(),
                            (&mut po as *mut u64).cast(),
                            (&mut ppi as *mut i32).cast(),
                            (&mut ptpi as *mut i32).cast(),
                            (&mut fs as *mut f32).cast(),
                        ],
                    )?;
                }

                self.conv_nhwc(
                    proj_ptr,
                    gated_ptr,
                    ConvDims {
                        h,
                        w,
                        cin: HIDDEN,
                        cout: CHANNELS,
                    },
                    block.project,
                )?;
                let (res_k, ns, no) = if i + 1 < BLOCKS {
                    let next_norm = self.dev_model.body[i + 1].norm;
                    let k = if self.half_io() {
                        KernelFn::ResidualRmsF16
                    } else {
                        KernelFn::ResidualRmsMixed
                    };
                    (
                        k,
                        self.dev_ptr(next_norm.scale),
                        self.dev_ptr(next_norm.offset),
                    )
                } else {
                    let k = if self.half_io() {
                        KernelFn::ResidualF16
                    } else {
                        KernelFn::ResidualToHalfMixed
                    };
                    (k, 0, 0)
                };
                let mut st = state_ptr;
                let mut n = norm_ptr;
                let mut pr = proj_ptr;
                let mut pb = self.dev_ptr(block.project.bias);
                let mut ga = self.dev_ptr(block.gamma);
                let mut ns_ptr = ns;
                let mut no_ptr = no;
                let mut px = total_pixels;
                self.launch_grid(
                    stream,
                    res_k,
                    rms48_blocks,
                    THREADS,
                    0,
                    &mut [
                        (&mut st as *mut u64).cast(),
                        (&mut n as *mut u64).cast(),
                        (&mut pr as *mut u64).cast(),
                        (&mut pb as *mut u64).cast(),
                        (&mut ga as *mut u64).cast(),
                        (&mut ns_ptr as *mut u64).cast(),
                        (&mut no_ptr as *mut u64).cast(),
                        (&mut px as *mut i32).cast(),
                    ],
                )?;
            }
        }

        let tail_expand = self.dev_model.tail_expand;
        let tail_project = self.dev_model.tail_project;
        let last = self.dev_model.last;
        self.conv_nhwc(
            proj_ptr,
            if self.half_io() { state_ptr } else { norm_ptr },
            ConvDims {
                h,
                w,
                cin: CHANNELS,
                cout: 2 * CHANNELS,
            },
            tail_expand,
        )?;
        {
            let mut pr = proj_ptr;
            let mut tb = self.dev_ptr(tail_expand.bias);
            self.launch(
                stream,
                KernelFn::BiasSilu96,
                total_pixels * 12,
                &mut [(&mut pr as *mut u64).cast(), (&mut tb as *mut u64).cast()],
            )?;
        }
        self.conv_nhwc(
            norm_ptr,
            proj_ptr,
            ConvDims {
                h,
                w,
                cin: 2 * CHANNELS,
                cout: CHANNELS,
            },
            tail_project,
        )?;
        {
            let mut g = gated_ptr;
            let mut n = norm_ptr;
            let mut tpb = self.dev_ptr(tail_project.bias);
            let mut ini = init_ptr;
            self.launch(
                stream,
                if self.half_io() {
                    KernelFn::TailAddF16
                } else {
                    KernelFn::TailAddMixed
                },
                total_pixels * 6,
                &mut [
                    (&mut g as *mut u64).cast(),
                    (&mut n as *mut u64).cast(),
                    (&mut tpb as *mut u64).cast(),
                    (&mut ini as *mut u64).cast(),
                ],
            )?;
        }
        self.conv_nhwc(
            proj_ptr,
            gated_ptr,
            ConvDims {
                h,
                w,
                cin: CHANNELS,
                cout: 3 * (SCALE as usize) * (SCALE as usize),
            },
            last,
        )?;
        let mut out_ptr = output;
        let mut pr = proj_ptr;
        let mut lb = self.dev_ptr(last.bias);
        let mut h_arg = h;
        let mut w_arg = w;
        self.launch(
            stream,
            if self.half_io() {
                KernelFn::BiasShuffleRgbF16
            } else {
                KernelFn::BiasShuffleRgbF32
            },
            total_pixels * 3 * SCALE * SCALE,
            &mut [
                (&mut out_ptr as *mut u64).cast(),
                (&mut pr as *mut u64).cast(),
                (&mut lb as *mut u64).cast(),
                (&mut h_arg as *mut i32).cast(),
                (&mut w_arg as *mut i32).cast(),
            ],
        )?;
        Ok(())
    }
}
