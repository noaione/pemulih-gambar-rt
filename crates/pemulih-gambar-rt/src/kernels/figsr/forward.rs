//! Forward pass: kernel launches, convolution dispatch, and execution of the captured graph.

use std::ffi::c_void;

use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::{
    CufftPlan, bind_conv_variant, cudnn_backend_execute, cudnn_set_stream, launch_kernel,
    memcpy_d_to_d_async,
};

use super::memory::FigsrShape;
use super::network::Filter;
use super::{FEATURES, FOURIER, FigsrSession, GROUP_BLOCKS, HIDDEN, SCALE};
use crate::error::{Result, narrow};

#[derive(Clone, Copy)]
pub(super) enum Buffer {
    State = 0,
    Normalized = 1,
    Stem = 2,
    Middle = 3,
    Expanded = 4,
    Values = 5,
    Fourier = 6,
    Complex = 7,
    Spectral = 8,
    SpectralWork = 9,
}

#[derive(Clone, Copy)]
/// Indexes `KERNEL_NAMES`, so variants stay in its order with default discriminants.
pub(super) enum KernelFn {
    Pack,
    Bias,
    Rms,
    ResidualNorm,
    Copy,
    Extract,
    SplitSpatial,
    GateSpatial,
    Spectrum,
    Gelu,
    Inverse,
    GateIdentity,
    Shuffle,
    RmsNchw,
    ResidualNormNchw,
    ExtractNchw,
    SplitSpatialNchw,
    GateSpatialNchw,
    InverseNchw,
    GateIdentityNchw,
    ExtractHalf,
    RowConvGate,
    ExpandGateF16,
    ExpandGateF32,
    SpatialBranches,
    ProjectResidualF16,
    ProjectResidualF32,
    SpectralMix,
}

pub(super) const KERNEL_NAMES: [&str; 28] = [
    "pack_rgb",
    "bias_residual",
    "rms_norm",
    "residual_norm",
    "copy_channels",
    "extract_fourier",
    "split_spatial",
    "gate_spatial",
    "spectrum_norm",
    "spectrum_gelu",
    "inverse_norm",
    "gate_identity",
    "shuffle_rgb",
    "rms_norm_nchw",
    "residual_norm_nchw",
    "extract_fourier_nchw",
    "split_spatial_nchw",
    "gate_spatial_nchw",
    "inverse_norm_nchw",
    "gate_identity_nchw",
    "extract_fourier_half",
    "row_conv_gate",
    "expand_gate_f16",
    "expand_gate_f32",
    "spatial_branches",
    "project_residual_f16",
    "project_residual_f32",
    "spectral_mix",
];

const _: () = assert!(KernelFn::SpectralMix as usize + 1 == KERNEL_NAMES.len());

impl FigsrSession {
    /// R2C and C2R plans; `prepare_inner` creates them before any forward pass.
    fn fft_plans(&self) -> &[CufftPlan; 2] {
        self.fft_plans
            .as_ref()
            .expect("prepare_inner creates the FFT plans before the forward pass")
    }

    fn conv(
        &mut self,
        out: CUdeviceptr,
        input: CUdeviceptr,
        filter: Filter,
        grid: FigsrShape,
    ) -> Result<()> {
        let weight_ptr = self.shared.weights.as_ptr() + filter.weight as u64;
        let binding = [input, weight_ptr, out];
        if !self.variants.contains_key(&binding) {
            let variant =
                bind_conv_variant(input, weight_ptr, out, self.conv_workspace.as_ptr(), 0)?;
            self.variants.insert(binding, variant);
        }
        cudnn_backend_execute(
            self.cudnn_raw(),
            &self.plans[&Self::plan_key(grid, filter)].plan,
            &self.variants[&binding],
        )?;
        Ok(())
    }

    fn launch(
        &self,
        target: CUstream,
        kernel: KernelFn,
        count: i32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let threads = 256u32;
        let blocks = narrow::<i32, u32>(count, "FiGSR launch size")?.div_ceil(threads);
        launch_kernel(
            self.shared.functions[kernel as usize],
            target,
            (blocks, 1, 1),
            (threads, 1, 1),
            0,
            params,
        )?;
        Ok(())
    }

    pub(super) fn bind_stream(&self, target: CUstream) -> Result<()> {
        cudnn_set_stream(self.cudnn_raw(), target)?;
        if let Some(plans) = &self.fft_plans {
            for p in plans {
                p.set_stream(target)?;
            }
        }
        Ok(())
    }

    pub(super) fn forward(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        target: CUstream,
    ) -> Result<()> {
        let spatial = self.shape.padded();
        let freq = FigsrShape {
            n: spatial.n,
            h: spatial.h,
            w: spatial.w / 2 + 1,
        };
        let mut area = spatial.area();
        let mut pixels = narrow::<usize, i32>(spatial.pixels(), "FiGSR padded pixel count")?;
        let mut bins = freq.area();
        let mut freq_pixels = narrow::<usize, i32>(freq.pixels(), "FiGSR spectrum pixel count")?;
        let mut ortho = 1.0f32 / (area as f32).sqrt();
        let mut fp16_flag = i32::from(self.fp16);
        let mut fp32_flag = i32::from(self.fp32);
        let mut fuse_exp_flag = i32::from(self.fuse_expand_gate);
        let w_base = self.shared.weights.as_ptr();
        let b = self.buffer_ptrs;

        // Pack RGB
        let mut b_spec = b[Buffer::Spectral as usize];
        let mut in_ptr = input;
        let mut rgb_ptr = w_base + self.net.rgb as u64;
        let mut h_in = self.shape.h;
        let mut w_in = self.shape.w;
        let mut pad_h = spatial.h;
        let mut pad_w = spatial.w;
        let mut pack_count = pixels * 8;
        self.launch(
            target,
            KernelFn::Pack,
            pack_count,
            &mut [
                (&mut b_spec as *mut CUdeviceptr).cast(),
                (&mut in_ptr as *mut CUdeviceptr).cast(),
                (&mut rgb_ptr as *mut CUdeviceptr).cast(),
                (&mut h_in as *mut i32).cast(),
                (&mut w_in as *mut i32).cast(),
                (&mut pad_h as *mut i32).cast(),
                (&mut pad_w as *mut i32).cast(),
                (&mut pack_count as *mut i32).cast(),
                (&mut fp16_flag as *mut i32).cast(),
                (&mut fp32_flag as *mut i32).cast(),
            ],
        )?;

        // Head conv + bias
        self.conv(
            b[Buffer::State as usize],
            b[Buffer::Spectral as usize],
            self.net.head,
            spatial,
        )?;
        let mut head_count = pixels * self.net.head.cout;
        let mut b_state = b[Buffer::State as usize];
        let mut head_bias = w_base + self.net.head.bias as u64;
        let mut zero_ptr: CUdeviceptr = 0;
        let mut head_cout = self.net.head.cout;
        self.launch(
            target,
            KernelFn::Bias,
            head_count,
            &mut [
                (&mut b_state as *mut CUdeviceptr).cast(),
                (&mut b_state as *mut CUdeviceptr).cast(),
                (&mut head_bias as *mut CUdeviceptr).cast(),
                (&mut zero_ptr as *mut CUdeviceptr).cast(),
                (&mut head_cout as *mut i32).cast(),
                (&mut head_count as *mut i32).cast(),
                (&mut fp16_flag as *mut i32).cast(),
                (&mut fp32_flag as *mut i32).cast(),
            ],
        )?;

        let saved_bytes = spatial.pixels() * (FEATURES as usize) * self.element_bytes();
        memcpy_d_to_d_async(
            b[Buffer::Stem as usize],
            b[Buffer::State as usize],
            saved_bytes,
            target,
        )?;

        // Initial RMS norm
        let mut b_norm = b[Buffer::Normalized as usize];
        let mut norm0 = w_base + self.net.blocks[0].norm as u64;
        let rms_count = FEATURES * pixels;
        if self.fp32_nchw {
            self.launch(
                target,
                KernelFn::RmsNchw,
                rms_count,
                &mut [
                    (&mut b_norm as *mut CUdeviceptr).cast(),
                    (&mut b_state as *mut CUdeviceptr).cast(),
                    (&mut norm0 as *mut CUdeviceptr).cast(),
                    (&mut pixels as *mut i32).cast(),
                    (&mut area as *mut i32).cast(),
                ],
            )?;
        } else {
            self.launch(
                target,
                KernelFn::Rms,
                rms_count,
                &mut [
                    (&mut b_norm as *mut CUdeviceptr).cast(),
                    (&mut b_state as *mut CUdeviceptr).cast(),
                    (&mut norm0 as *mut CUdeviceptr).cast(),
                    (&mut pixels as *mut i32).cast(),
                    (&mut fp16_flag as *mut i32).cast(),
                    (&mut fp32_flag as *mut i32).cast(),
                ],
            )?;
        }

        let block_count = self.net.blocks.len();
        for i in 0..block_count {
            let block = self.net.blocks[i];
            let mut expand_bias = w_base + block.expand.bias as u64;
            let mut b_exp = b[Buffer::Expanded as usize];
            let mut b_vals = b[Buffer::Values as usize];
            let mut b_fourier = b[Buffer::Fourier as usize];
            let mut b_complex = b[Buffer::Complex as usize];
            let mut b_spec_work = b[Buffer::SpectralWork as usize];

            if self.fuse_expand_gate {
                let mut tiles_x = (spatial.w + 15) / 16;
                let mut tiles_y = (spatial.h + 3) / 4;
                let mut exp_w = w_base + block.expand.weight as u64;
                let kernel = if self.fp16 || self.fp16_expand_accumulation {
                    KernelFn::ExpandGateF16
                } else {
                    KernelFn::ExpandGateF32
                };
                let grid_threads = spatial.n * tiles_x * tiles_y * 256;
                self.launch(
                    target,
                    kernel,
                    grid_threads,
                    &mut [
                        (&mut b_exp as *mut CUdeviceptr).cast(),
                        (&mut b_vals as *mut CUdeviceptr).cast(),
                        (&mut b_fourier as *mut CUdeviceptr).cast(),
                        (&mut b_norm as *mut CUdeviceptr).cast(),
                        (&mut exp_w as *mut CUdeviceptr).cast(),
                        (&mut expand_bias as *mut CUdeviceptr).cast(),
                        (&mut pad_h as *mut i32).cast(),
                        (&mut pad_w as *mut i32).cast(),
                        (&mut tiles_x as *mut i32).cast(),
                        (&mut tiles_y as *mut i32).cast(),
                        (&mut fp16_flag as *mut i32).cast(),
                    ],
                )?;
            } else {
                self.conv(b_exp, b_norm, block.expand, spatial)?;
                let mut plain = pixels * (HIDDEN - 4 * FOURIER);
                if self.fp32_nchw {
                    self.launch(
                        target,
                        KernelFn::GateIdentityNchw,
                        plain,
                        &mut [
                            (&mut b_vals as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut plain as *mut i32).cast(),
                            (&mut area as *mut i32).cast(),
                        ],
                    )?;
                } else {
                    self.launch(
                        target,
                        KernelFn::GateIdentity,
                        plain,
                        &mut [
                            (&mut b_vals as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut plain as *mut i32).cast(),
                            (&mut fp16_flag as *mut i32).cast(),
                            (&mut fp32_flag as *mut i32).cast(),
                        ],
                    )?;
                }
            }

            let mut fourier_count = pixels * FOURIER;
            if !self.fuse_expand_gate {
                if self.fp32_nchw {
                    self.launch(
                        target,
                        KernelFn::ExtractNchw,
                        fourier_count,
                        &mut [
                            (&mut b_fourier as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut area as *mut i32).cast(),
                            (&mut fourier_count as *mut i32).cast(),
                        ],
                    )?;
                } else if !self.fp32 {
                    self.launch(
                        target,
                        KernelFn::ExtractHalf,
                        pixels,
                        &mut [
                            (&mut b_fourier as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut area as *mut i32).cast(),
                            (&mut pixels as *mut i32).cast(),
                            (&mut fp16_flag as *mut i32).cast(),
                        ],
                    )?;
                } else {
                    self.launch(
                        target,
                        KernelFn::Extract,
                        fourier_count,
                        &mut [
                            (&mut b_fourier as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut area as *mut i32).cast(),
                            (&mut fourier_count as *mut i32).cast(),
                            (&mut fp16_flag as *mut i32).cast(),
                            (&mut fp32_flag as *mut i32).cast(),
                        ],
                    )?;
                }
            }

            self.fft_plans()[0].exec_r2c(b_fourier, b_complex)?;

            let mut spec_norm = w_base + block.spectral_norm as u64;
            let mut fpe_bias = w_base + block.fpe.bias as u64;
            let mut fdc_bias = w_base + block.fdc.bias as u64;
            if self.fp32 {
                let spec_count = 2 * FOURIER * freq_pixels;
                self.launch(
                    target,
                    KernelFn::Spectrum,
                    spec_count,
                    &mut [
                        (&mut b_spec as *mut CUdeviceptr).cast(),
                        (&mut b_complex as *mut CUdeviceptr).cast(),
                        (&mut spec_norm as *mut CUdeviceptr).cast(),
                        (&mut bins as *mut i32).cast(),
                        (&mut freq_pixels as *mut i32).cast(),
                        (&mut ortho as *mut f32).cast(),
                        (&mut fp16_flag as *mut i32).cast(),
                        (&mut fp32_flag as *mut i32).cast(),
                    ],
                )?;

                self.conv(b_spec_work, b_spec, block.fpe, freq)?;
                let mut spec_elems = freq_pixels * 2 * FOURIER;
                let mut f2 = 2 * FOURIER;
                self.launch(
                    target,
                    KernelFn::Bias,
                    spec_elems,
                    &mut [
                        (&mut b_spec_work as *mut CUdeviceptr).cast(),
                        (&mut b_spec_work as *mut CUdeviceptr).cast(),
                        (&mut fpe_bias as *mut CUdeviceptr).cast(),
                        (&mut b_spec as *mut CUdeviceptr).cast(),
                        (&mut f2 as *mut i32).cast(),
                        (&mut spec_elems as *mut i32).cast(),
                        (&mut fp16_flag as *mut i32).cast(),
                        (&mut fp32_flag as *mut i32).cast(),
                    ],
                )?;

                self.conv(b_spec, b_spec_work, block.fdc, freq)?;
                let mut gelu_count = freq_pixels * FOURIER;
                self.launch(
                    target,
                    KernelFn::Gelu,
                    gelu_count,
                    &mut [
                        (&mut b_complex as *mut CUdeviceptr).cast(),
                        (&mut b_spec as *mut CUdeviceptr).cast(),
                        (&mut fdc_bias as *mut CUdeviceptr).cast(),
                        (&mut bins as *mut i32).cast(),
                        (&mut gelu_count as *mut i32).cast(),
                        (&mut fp16_flag as *mut i32).cast(),
                        (&mut fp32_flag as *mut i32).cast(),
                    ],
                )?;

                self.fft_plans()[1].exec_c2r(b_complex, b_fourier)?;
            } else {
                let mut fpe_w = w_base + block.fpe.weight as u64;
                let mut fdc_w = w_base + block.fdc.weight as u64;
                let mut bins_w = freq.w;
                launch_kernel(
                    self.shared.functions[KernelFn::SpectralMix as usize],
                    target,
                    (
                        freq.w.cast_unsigned().div_ceil(16),
                        freq.h.cast_unsigned().div_ceil(16),
                        freq.n.cast_unsigned(),
                    ),
                    (256, 1, 1),
                    0,
                    &mut [
                        (&mut b_fourier as *mut CUdeviceptr).cast(),
                        (&mut b_complex as *mut CUdeviceptr).cast(),
                        (&mut spec_norm as *mut CUdeviceptr).cast(),
                        (&mut fpe_w as *mut CUdeviceptr).cast(),
                        (&mut fpe_bias as *mut CUdeviceptr).cast(),
                        (&mut fdc_w as *mut CUdeviceptr).cast(),
                        (&mut fdc_bias as *mut CUdeviceptr).cast(),
                        (&mut pad_h as *mut i32).cast(),
                        (&mut bins_w as *mut i32).cast(),
                        (&mut ortho as *mut f32).cast(),
                    ],
                )?;
                self.fft_plans()[1].exec_c2r(b_fourier, b_complex)?;
            }
            let mut b_inverse = if self.fp32 { b_fourier } else { b_complex };

            let mut inv_norm = w_base + block.inverse_norm as u64;
            if self.fp32_nchw {
                self.launch(
                    target,
                    KernelFn::InverseNchw,
                    fourier_count,
                    &mut [
                        (&mut b_vals as *mut CUdeviceptr).cast(),
                        (&mut b_inverse as *mut CUdeviceptr).cast(),
                        (&mut inv_norm as *mut CUdeviceptr).cast(),
                        (&mut b_exp as *mut CUdeviceptr).cast(),
                        (&mut expand_bias as *mut CUdeviceptr).cast(),
                        (&mut area as *mut i32).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut ortho as *mut f32).cast(),
                    ],
                )?;
            } else if !self.fuse_spatial_branch {
                self.launch(
                    target,
                    KernelFn::Inverse,
                    fourier_count,
                    &mut [
                        (&mut b_vals as *mut CUdeviceptr).cast(),
                        (&mut b_inverse as *mut CUdeviceptr).cast(),
                        (&mut inv_norm as *mut CUdeviceptr).cast(),
                        (&mut b_exp as *mut CUdeviceptr).cast(),
                        (&mut expand_bias as *mut CUdeviceptr).cast(),
                        (&mut area as *mut i32).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut ortho as *mut f32).cast(),
                        (&mut fp16_flag as *mut i32).cast(),
                        (&mut fp32_flag as *mut i32).cast(),
                        (&mut fuse_exp_flag as *mut i32).cast(),
                    ],
                )?;
            }

            let branches = [block.square, block.row, block.column];
            let unfused: &[_] = if self.fuse_spatial_branch {
                let mut weights = w_base + self.net.spatial_weights(i) as u64;
                let [mut square_bias, mut row_bias, mut column_bias] =
                    branches.map(|filter| w_base + filter.bias as u64);
                launch_kernel(
                    self.shared.functions[KernelFn::SpatialBranches as usize],
                    target,
                    (
                        spatial.w.cast_unsigned().div_ceil(16),
                        spatial.h.cast_unsigned().div_ceil(16),
                        spatial.n.cast_unsigned(),
                    ),
                    (256, 1, 1),
                    0,
                    &mut [
                        (&mut b_vals as *mut CUdeviceptr).cast(),
                        (&mut b_exp as *mut CUdeviceptr).cast(),
                        (&mut weights as *mut CUdeviceptr).cast(),
                        (&mut square_bias as *mut CUdeviceptr).cast(),
                        (&mut row_bias as *mut CUdeviceptr).cast(),
                        (&mut column_bias as *mut CUdeviceptr).cast(),
                        (&mut expand_bias as *mut CUdeviceptr).cast(),
                        (&mut b_inverse as *mut CUdeviceptr).cast(),
                        (&mut inv_norm as *mut CUdeviceptr).cast(),
                        (&mut ortho as *mut f32).cast(),
                        (&mut pad_h as *mut i32).cast(),
                        (&mut pad_w as *mut i32).cast(),
                        (&mut fuse_exp_flag as *mut i32).cast(),
                        (&mut fp16_flag as *mut i32).cast(),
                    ],
                )?;
                &[]
            } else {
                &branches
            };
            let mut offset = HIDDEN - 3 * FOURIER;
            for (kind_idx, &filter) in unfused.iter().enumerate() {
                let mut count = pixels * FOURIER;
                let mut f_weight = w_base + filter.weight as u64;
                let mut f_bias = w_base + filter.bias as u64;
                if self.fp32_nchw {
                    self.launch(
                        target,
                        KernelFn::SplitSpatialNchw,
                        count,
                        &mut [
                            (&mut b_spec as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut offset as *mut i32).cast(),
                            (&mut count as *mut i32).cast(),
                            (&mut area as *mut i32).cast(),
                        ],
                    )?;
                } else {
                    self.launch(
                        target,
                        KernelFn::SplitSpatial,
                        count,
                        &mut [
                            (&mut b_spec as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut offset as *mut i32).cast(),
                            (&mut count as *mut i32).cast(),
                            (&mut fp16_flag as *mut i32).cast(),
                            (&mut fp32_flag as *mut i32).cast(),
                            (&mut fuse_exp_flag as *mut i32).cast(),
                        ],
                    )?;
                }

                if self.fuse_row_gate && kind_idx == 1 {
                    let threads = 32 * ((spatial.w + 15) / 16) * spatial.h * spatial.n;
                    let mut rows_total = spatial.h * spatial.n;
                    self.launch(
                        target,
                        KernelFn::RowConvGate,
                        threads,
                        &mut [
                            (&mut b_vals as *mut CUdeviceptr).cast(),
                            (&mut b_spec as *mut CUdeviceptr).cast(),
                            (&mut f_weight as *mut CUdeviceptr).cast(),
                            (&mut f_bias as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut pad_w as *mut i32).cast(),
                            (&mut rows_total as *mut i32).cast(),
                            (&mut offset as *mut i32).cast(),
                            (&mut fuse_exp_flag as *mut i32).cast(),
                        ],
                    )?;
                } else {
                    self.conv(b_fourier, b_spec, filter, spatial)?;
                    if self.fp32_nchw {
                        self.launch(
                            target,
                            KernelFn::GateSpatialNchw,
                            count,
                            &mut [
                                (&mut b_vals as *mut CUdeviceptr).cast(),
                                (&mut b_fourier as *mut CUdeviceptr).cast(),
                                (&mut f_bias as *mut CUdeviceptr).cast(),
                                (&mut b_exp as *mut CUdeviceptr).cast(),
                                (&mut expand_bias as *mut CUdeviceptr).cast(),
                                (&mut offset as *mut i32).cast(),
                                (&mut count as *mut i32).cast(),
                                (&mut area as *mut i32).cast(),
                            ],
                        )?;
                    } else {
                        self.launch(
                            target,
                            KernelFn::GateSpatial,
                            count,
                            &mut [
                                (&mut b_vals as *mut CUdeviceptr).cast(),
                                (&mut b_fourier as *mut CUdeviceptr).cast(),
                                (&mut f_bias as *mut CUdeviceptr).cast(),
                                (&mut b_exp as *mut CUdeviceptr).cast(),
                                (&mut expand_bias as *mut CUdeviceptr).cast(),
                                (&mut offset as *mut i32).cast(),
                                (&mut count as *mut i32).cast(),
                                (&mut fp16_flag as *mut i32).cast(),
                                (&mut fp32_flag as *mut i32).cast(),
                                (&mut fuse_exp_flag as *mut i32).cast(),
                            ],
                        )?;
                    }
                }
                offset += FOURIER;
            }

            let mut proj_bias = w_base + block.project.bias as u64;
            if self.fp32 {
                self.conv(b_norm, b_vals, block.project, spatial)?;
            }
            if self.fp32_nchw {
                let mut next_norm = if i + 1 < block_count {
                    w_base + self.net.blocks[i + 1].norm as u64
                } else {
                    0
                };
                self.launch(
                    target,
                    KernelFn::ResidualNormNchw,
                    pixels * 8,
                    &mut [
                        (&mut b_state as *mut CUdeviceptr).cast(),
                        (&mut b_norm as *mut CUdeviceptr).cast(),
                        (&mut proj_bias as *mut CUdeviceptr).cast(),
                        (&mut next_norm as *mut CUdeviceptr).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut area as *mut i32).cast(),
                    ],
                )?;
            } else if !self.fp32 {
                let mut weights = w_base + self.net.project_weights(i) as u64;
                // Nothing reads the last block's normalized output, so its scale does not matter.
                let mut next_norm =
                    w_base + self.net.blocks[(i + 1).min(block_count - 1)].norm as u64;
                let kernel = if self.fp16 {
                    KernelFn::ProjectResidualF16
                } else {
                    KernelFn::ProjectResidualF32
                };
                launch_kernel(
                    self.shared.functions[kernel as usize],
                    target,
                    (
                        spatial.w.cast_unsigned().div_ceil(16),
                        spatial.h.cast_unsigned().div_ceil(16),
                        spatial.n.cast_unsigned(),
                    ),
                    (128, 1, 1),
                    0,
                    &mut [
                        (&mut b_state as *mut CUdeviceptr).cast(),
                        (&mut b_norm as *mut CUdeviceptr).cast(),
                        (&mut b_vals as *mut CUdeviceptr).cast(),
                        (&mut weights as *mut CUdeviceptr).cast(),
                        (&mut proj_bias as *mut CUdeviceptr).cast(),
                        (&mut next_norm as *mut CUdeviceptr).cast(),
                        (&mut pad_h as *mut i32).cast(),
                        (&mut pad_w as *mut i32).cast(),
                    ],
                )?;
            } else if i + 1 < block_count {
                let mut next_norm = w_base + self.net.blocks[i + 1].norm as u64;
                self.launch(
                    target,
                    KernelFn::ResidualNorm,
                    pixels * FEATURES,
                    &mut [
                        (&mut b_state as *mut CUdeviceptr).cast(),
                        (&mut b_norm as *mut CUdeviceptr).cast(),
                        (&mut proj_bias as *mut CUdeviceptr).cast(),
                        (&mut next_norm as *mut CUdeviceptr).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut fp16_flag as *mut i32).cast(),
                        (&mut fp32_flag as *mut i32).cast(),
                    ],
                )?;
            } else {
                let mut res_count = pixels * FEATURES;
                let mut feat_c = FEATURES;
                self.launch(
                    target,
                    KernelFn::Bias,
                    res_count,
                    &mut [
                        (&mut b_state as *mut CUdeviceptr).cast(),
                        (&mut b_norm as *mut CUdeviceptr).cast(),
                        (&mut proj_bias as *mut CUdeviceptr).cast(),
                        (&mut b_state as *mut CUdeviceptr).cast(),
                        (&mut feat_c as *mut i32).cast(),
                        (&mut res_count as *mut i32).cast(),
                        (&mut fp16_flag as *mut i32).cast(),
                        (&mut fp32_flag as *mut i32).cast(),
                    ],
                )?;
            }

            if i + 1 == GROUP_BLOCKS as usize {
                memcpy_d_to_d_async(
                    b[Buffer::Middle as usize],
                    b[Buffer::State as usize],
                    saved_bytes,
                    target,
                )?;
            }
        }

        // Tail
        self.conv(
            b[Buffer::Normalized as usize],
            b[Buffer::State as usize],
            self.net.end,
            spatial,
        )?;
        let mut end_count = pixels * self.net.end.cout;
        let mut end_bias = w_base + self.net.end.bias as u64;
        let mut end_cout = self.net.end.cout;
        let mut b_norm = b[Buffer::Normalized as usize];
        self.launch(
            target,
            KernelFn::Bias,
            end_count,
            &mut [
                (&mut b_norm as *mut CUdeviceptr).cast(),
                (&mut b_norm as *mut CUdeviceptr).cast(),
                (&mut end_bias as *mut CUdeviceptr).cast(),
                (&mut zero_ptr as *mut CUdeviceptr).cast(),
                (&mut end_cout as *mut i32).cast(),
                (&mut end_count as *mut i32).cast(),
                (&mut fp16_flag as *mut i32).cast(),
                (&mut fp32_flag as *mut i32).cast(),
            ],
        )?;

        let mut b_exp = b[Buffer::Expanded as usize];
        let mut copy_count = pixels * FEATURES;
        let mut s3 = 3 * FEATURES;
        let mut s1 = FEATURES;
        let mut w_feat = FEATURES;
        for (out_off, src_buf) in [
            (0i32, Buffer::Normalized),
            (FEATURES, Buffer::Stem),
            (2 * FEATURES, Buffer::Middle),
        ] {
            let mut src_ptr = b[src_buf as usize];
            let mut oo = out_off;
            let mut io = 0i32;
            self.launch(
                target,
                KernelFn::Copy,
                copy_count,
                &mut [
                    (&mut b_exp as *mut CUdeviceptr).cast(),
                    (&mut src_ptr as *mut CUdeviceptr).cast(),
                    (&mut s3 as *mut i32).cast(),
                    (&mut s1 as *mut i32).cast(),
                    (&mut oo as *mut i32).cast(),
                    (&mut io as *mut i32).cast(),
                    (&mut w_feat as *mut i32).cast(),
                    (&mut copy_count as *mut i32).cast(),
                    (&mut fp32_flag as *mut i32).cast(),
                ],
            )?;
        }

        self.conv(
            b[Buffer::State as usize],
            b[Buffer::Expanded as usize],
            self.net.combine,
            spatial,
        )?;
        let mut comb_count = pixels * self.net.combine.cout;
        let mut comb_bias = w_base + self.net.combine.bias as u64;
        let mut comb_cout = self.net.combine.cout;
        let mut b_state = b[Buffer::State as usize];
        self.launch(
            target,
            KernelFn::Bias,
            comb_count,
            &mut [
                (&mut b_state as *mut CUdeviceptr).cast(),
                (&mut b_state as *mut CUdeviceptr).cast(),
                (&mut comb_bias as *mut CUdeviceptr).cast(),
                (&mut zero_ptr as *mut CUdeviceptr).cast(),
                (&mut comb_cout as *mut i32).cast(),
                (&mut comb_count as *mut i32).cast(),
                (&mut fp16_flag as *mut i32).cast(),
                (&mut fp32_flag as *mut i32).cast(),
            ],
        )?;

        self.conv(b_norm, b_state, self.net.tail, spatial)?;
        let mut out_ptr = output;
        let mut tail_bias = w_base + self.net.tail.bias as u64;
        let mut shuffle_count = narrow::<usize, i32>(
            self.shape.pixels() * 3 * (SCALE as usize) * (SCALE as usize),
            "FiGSR output element count",
        )?;
        self.launch(
            target,
            KernelFn::Shuffle,
            shuffle_count,
            &mut [
                (&mut out_ptr as *mut CUdeviceptr).cast(),
                (&mut b_norm as *mut CUdeviceptr).cast(),
                (&mut tail_bias as *mut CUdeviceptr).cast(),
                (&mut rgb_ptr as *mut CUdeviceptr).cast(),
                (&mut h_in as *mut i32).cast(),
                (&mut w_in as *mut i32).cast(),
                (&mut pad_h as *mut i32).cast(),
                (&mut pad_w as *mut i32).cast(),
                (&mut shuffle_count as *mut i32).cast(),
                (&mut fp16_flag as *mut i32).cast(),
                (&mut fp32_flag as *mut i32).cast(),
            ],
        )?;
        Ok(())
    }

    pub(super) fn execute(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        target: CUstream,
    ) -> Result<()> {
        if let Some(exec) = &self.executable {
            let bytes = self.rgb_bytes(self.shape);
            if input != self.stage_in.as_ptr() {
                memcpy_d_to_d_async(self.stage_in.as_ptr(), input, bytes, target)?;
            }
            exec.launch(target)?;
            if output != self.stage_out.as_ptr() {
                memcpy_d_to_d_async(
                    output,
                    self.stage_out.as_ptr(),
                    bytes * (SCALE as usize) * (SCALE as usize),
                    target,
                )?;
            }
            return Ok(());
        }
        self.bind_stream(target)?;
        self.forward(input, output, target)
    }
}
