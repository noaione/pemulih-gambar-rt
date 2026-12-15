//! Forward pass for the NCHW FP32 reference path.

use super::network::UpsamplerKind;
use super::{KernelFn, MosrSession};
use crate::error::{Result, narrow};
use pemulih_gambar_cuda::launch_kernel;
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use std::ffi::c_void;

impl MosrSession {
    pub(super) fn forward_fp32(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        let h = self.shape.h;
        let w = self.shape.w;
        let hw = h * w;
        let pixels = self.shape.pixels_i32();
        // Bounded by `parse_architecture`; see `Architecture`.
        let d = self.arch.dim;
        let hd = self.arch.hidden;
        let k = self.arch.kernel_size;
        let s = self.arch.scale;

        {
            let mut dst = self.rgb_buf;
            let mut src = input;
            self.elementwise(
                stream,
                KernelFn::CopyNchwF32,
                pixels * 3,
                &mut [(&mut dst as *mut u64).cast(), (&mut src as *mut u64).cast()],
            )?;
        }

        let stem = self.device_model.stem;
        self.conv(self.state, self.rgb_buf, h, w, stem)?;

        let norm_f32_smem = if d <= 64 { (128 * d) as u32 * 4 } else { 0 };
        let norm_f32_threads: i32 = if d <= 64 { 128 } else { 256 };
        let norm_f32_grid = ((pixels + norm_f32_threads - 1) / norm_f32_threads) as u32;
        if self.device_model.blocks.is_empty() {
            let mut st = self.state;
            let mut sb = self.weights + (stem.bias as u64);
            let mut d_arg = d;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::AddBiasNchwF32,
                pixels * d,
                &mut [
                    (&mut st as *mut u64).cast(),
                    (&mut st as *mut u64).cast(),
                    (&mut sb as *mut u64).cast(),
                    (&mut d_arg as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        } else {
            let b0 = self.device_model.blocks[0];
            let mut st = self.state;
            let mut no = self.norm_out;
            let mut sb = self.weights + (stem.bias as u64);
            let mut nw = self.weights + (b0.norm_weight as u64);
            let mut nb = self.weights + (b0.norm_bias as u64);
            let mut d_arg = d;
            let mut hw_arg = hw;
            let mut pix_arg = pixels;
            let mut params: [*mut c_void; 8] = [
                (&mut st as *mut u64).cast(),
                (&mut no as *mut u64).cast(),
                (&mut sb as *mut u64).cast(),
                (&mut nw as *mut u64).cast(),
                (&mut nb as *mut u64).cast(),
                (&mut d_arg as *mut i32).cast(),
                (&mut hw_arg as *mut i32).cast(),
                (&mut pix_arg as *mut i32).cast(),
            ];
            launch_kernel(
                self.shared.functions[KernelFn::BiasNormNchwF32 as usize],
                stream,
                (norm_f32_grid, 1, 1),
                (norm_f32_threads as u32, 1, 1),
                norm_f32_smem,
                &mut params,
            )?;
        }

        let tiles_x = (w + 15) / 16;
        let tiles_y = (h + 15) / 16;
        let radius = k / 2;
        let smem_bytes = (((16 + 2 * radius) * (16 + 2 * radius)) as u32) * 4;
        let plain = hd - d;
        let dw_f32_kernel = if k == 7 {
            KernelFn::DwGateNchwF32K7
        } else if k == 17 {
            KernelFn::DwGateNchwF32K17
        } else {
            KernelFn::DwGateNchwF32
        };
        let dw_f32_threads = if k == 7 || k == 17 { 128u32 } else { 256u32 };

        let num_blocks = self.device_model.blocks.len();
        for idx in 0..num_blocks {
            let blk = self.device_model.blocks[idx];
            self.conv(self.projected, self.norm_out, h, w, blk.fc1)?;
            if plain > 0 {
                let mut g = self.gated;
                let mut p = self.projected;
                let mut b = self.weights + (blk.fc1.bias as u64);
                let mut d_arg = d;
                let mut hd_arg = hd;
                let mut hw_arg = hw;
                self.elementwise(
                    stream,
                    KernelFn::PlainGateNchwF32,
                    pixels * plain,
                    &mut [
                        (&mut g as *mut u64).cast(),
                        (&mut p as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut d_arg as *mut i32).cast(),
                        (&mut hd_arg as *mut i32).cast(),
                        (&mut hw_arg as *mut i32).cast(),
                    ],
                )?;
            }
            {
                let mut g_out = self.gated;
                let mut p_in = self.projected;
                let mut fc1_b = self.weights + (blk.fc1.bias as u64);
                let mut dw_w = self.weights + (blk.dw.weight as u64);
                let mut dw_b = self.weights + (blk.dw.bias as u64);
                let mut d_arg = d;
                let mut hd_arg = hd;
                let mut k_arg = k;
                let mut h_arg = h;
                let mut w_arg = w;
                let mut tx_arg = tiles_x;
                let mut params: [*mut c_void; 11] = [
                    (&mut g_out as *mut u64).cast(),
                    (&mut p_in as *mut u64).cast(),
                    (&mut fc1_b as *mut u64).cast(),
                    (&mut dw_w as *mut u64).cast(),
                    (&mut dw_b as *mut u64).cast(),
                    (&mut d_arg as *mut i32).cast(),
                    (&mut hd_arg as *mut i32).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                    (&mut tx_arg as *mut i32).cast(),
                ];
                launch_kernel(
                    self.shared.functions[dw_f32_kernel as usize],
                    stream,
                    ((tiles_x * tiles_y) as u32, d as u32, self.shape.n as u32),
                    (dw_f32_threads, 1, 1),
                    smem_bytes,
                    &mut params,
                )?;
            }
            self.conv(self.norm_out, self.gated, h, w, blk.fc2)?;
            if idx + 1 < num_blocks {
                let next_blk = self.device_model.blocks[idx + 1];
                let mut st = self.state;
                let mut no = self.norm_out;
                let mut fc2_b = self.weights + (blk.fc2.bias as u64);
                let mut nw = self.weights + (next_blk.norm_weight as u64);
                let mut nb = self.weights + (next_blk.norm_bias as u64);
                let mut d_arg = d;
                let mut hw_arg = hw;
                let mut pix_arg = pixels;
                let mut params: [*mut c_void; 9] = [
                    (&mut st as *mut u64).cast(),
                    (&mut no as *mut u64).cast(),
                    (&mut no as *mut u64).cast(),
                    (&mut fc2_b as *mut u64).cast(),
                    (&mut nw as *mut u64).cast(),
                    (&mut nb as *mut u64).cast(),
                    (&mut d_arg as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                    (&mut pix_arg as *mut i32).cast(),
                ];
                launch_kernel(
                    self.shared.functions[KernelFn::MishResidualNormNchwF32 as usize],
                    stream,
                    (norm_f32_grid, 1, 1),
                    (norm_f32_threads as u32, 1, 1),
                    norm_f32_smem,
                    &mut params,
                )?;
            } else {
                let mut st = self.state;
                let mut no = self.norm_out;
                let mut fc2_b = self.weights + (blk.fc2.bias as u64);
                let mut d_arg = d;
                let mut hw_arg = hw;
                self.elementwise(
                    stream,
                    KernelFn::MishBiasResidualNchwF32,
                    pixels * d,
                    &mut [
                        (&mut st as *mut u64).cast(),
                        (&mut no as *mut u64).cast(),
                        (&mut fc2_b as *mut u64).cast(),
                        (&mut d_arg as *mut i32).cast(),
                        (&mut hw_arg as *mut i32).cast(),
                    ],
                )?;
            }
        }

        let tail0 = self.device_model.tail0;
        let tail1 = self.device_model.tail1;
        let tail2 = self.device_model.tail2;
        let sc0 = self.device_model.sc0;
        let sc1 = self.device_model.sc1;
        let sc11 = self.device_model.sc11;

        self.conv(self.projected, self.state, h, w, tail0)?;
        {
            let mut p = self.projected;
            let mut b = self.weights + (tail0.bias as u64);
            let mut ch = 2 * d;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::MishBiasInplaceNchwF32,
                pixels * 2 * d,
                &mut [
                    (&mut p as *mut u64).cast(),
                    (&mut b as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        }
        self.conv(self.gated, self.projected, h, w, tail1)?;
        {
            let mut g = self.gated;
            let mut b = self.weights + (tail1.bias as u64);
            let mut ch = d;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::MishBiasInplaceNchwF32,
                pixels * d,
                &mut [
                    (&mut g as *mut u64).cast(),
                    (&mut b as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        }
        self.conv(self.state, self.gated, h, w, tail2)?;

        self.conv(self.norm_out, self.rgb_buf, h, w, sc0)?;
        {
            let mut no = self.norm_out;
            let mut b = self.weights + (sc0.bias as u64);
            let mut ch = d;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::MishBiasInplaceNchwF32,
                pixels * d,
                &mut [
                    (&mut no as *mut u64).cast(),
                    (&mut b as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        }
        self.conv(self.gated, self.norm_out, h, w, sc1)?;
        {
            let mut g = self.gated;
            let mut b = self.weights + (sc1.bias as u64);
            let mut ch = d;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::MishBiasInplaceNchwF32,
                pixels * d,
                &mut [
                    (&mut g as *mut u64).cast(),
                    (&mut b as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        }
        self.conv(self.projected, self.rgb_buf, h, w, sc11)?;
        {
            let mut st = self.state;
            let mut t2b = self.weights + (tail2.bias as u64);
            let mut g = self.gated;
            let mut p = self.projected;
            let mut scb = self.weights + (sc11.bias as u64);
            let mut d_arg = d;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::CombineBodyShortcutNchwF32,
                pixels * d,
                &mut [
                    (&mut st as *mut u64).cast(),
                    (&mut t2b as *mut u64).cast(),
                    (&mut g as *mut u64).cast(),
                    (&mut p as *mut u64).cast(),
                    (&mut scb as *mut u64).cast(),
                    (&mut d_arg as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        }

        if self.arch.upsampler == UpsamplerKind::Dys as u32 {
            let dys_off = self.device_model.dys_offset;
            let dys_scp = self.device_model.dys_scope;
            let dys_end = self.device_model.dys_end;
            self.conv(self.dys_off_buf, self.state, h, w, dys_off)?;
            self.conv(self.dys_scp_buf, self.state, h, w, dys_scp)?;
            {
                let mut smp = self.dys_smp_buf;
                let mut st = self.state;
                let mut off = self.dys_off_buf;
                let mut ob = self.weights + (dys_off.bias as u64);
                let mut scp = self.dys_scp_buf;
                let mut d_arg = d;
                let mut grp = self.arch.dysample_groups;
                let mut s_arg = s;
                let mut h_arg = h;
                let mut w_arg = w;
                self.elementwise(
                    stream,
                    KernelFn::DysampleNchwF32,
                    pixels * d * s * s,
                    &mut [
                        (&mut smp as *mut u64).cast(),
                        (&mut st as *mut u64).cast(),
                        (&mut off as *mut u64).cast(),
                        (&mut ob as *mut u64).cast(),
                        (&mut scp as *mut u64).cast(),
                        (&mut d_arg as *mut i32).cast(),
                        (&mut grp as *mut i32).cast(),
                        (&mut s_arg as *mut i32).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut w_arg as *mut i32).cast(),
                    ],
                )?;
            }
            self.conv(self.dys_end_buf, self.dys_smp_buf, s * h, s * w, dys_end)?;
            {
                let mut out_ptr = output;
                let mut end_ptr = self.dys_end_buf;
                let mut eb = self.weights + (dys_end.bias as u64);
                let mut ch = 3i32;
                let mut hw_s = hw * s * s;
                self.elementwise(
                    stream,
                    KernelFn::AddBiasNchwF32,
                    pixels * 3 * s * s,
                    &mut [
                        (&mut out_ptr as *mut u64).cast(),
                        (&mut end_ptr as *mut u64).cast(),
                        (&mut eb as *mut u64).cast(),
                        (&mut ch as *mut i32).cast(),
                        (&mut hw_s as *mut i32).cast(),
                    ],
                )?;
            }
        } else {
            let up = self.device_model.upsample_conv;
            self.conv(self.upsample_buf, self.state, h, w, up)?;
            let mut out_ptr = output;
            let mut up_ptr = self.upsample_buf;
            let mut ub = self.weights + (up.bias as u64);
            let mut ch = 3i32;
            let mut s_arg = s;
            let mut h_arg = h;
            let mut w_arg = w;
            let mut ens: i32 = narrow(self.arch.gps_ensemble(), "MoSR GPS ensemble")?;
            self.elementwise(
                stream,
                KernelFn::GpsShuffleNchwF32,
                pixels * 3 * s * s,
                &mut [
                    (&mut out_ptr as *mut u64).cast(),
                    (&mut up_ptr as *mut u64).cast(),
                    (&mut ub as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut s_arg as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                    (&mut ens as *mut i32).cast(),
                ],
            )?;
        }
        Ok(())
    }
}
