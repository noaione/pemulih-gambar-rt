//! Forward pass for the NHWC FP16/mixed path, kernel launch helpers, and `execute`.

use super::network::{Filter, UpsamplerKind};
use super::{KernelFn, MosrSession, RGB_LANES_I32, THREADS, lanes_i32};
use crate::error::{Result, narrow};
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::{
    bind_conv_variant, cudnn_backend_execute, launch_kernel, memcpy_d_to_d_async,
};
use std::collections::hash_map::Entry;
use std::ffi::c_void;

impl MosrSession {
    fn launch(
        &self,
        stream: CUstream,
        kernel: KernelFn,
        count: i32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let grid_x = ((count + THREADS - 1) / THREADS) as u32;
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            (grid_x, 1, 1),
            (THREADS as u32, 1, 1),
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
        h: i32,
        w: i32,
        filter: Filter,
    ) -> Result<()> {
        let key = Self::shape_key(h, w, filter.cin, filter.cout, filter.k)?;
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

    pub(super) fn forward(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        if self.fp32 {
            return self.forward_fp32(input, output, stream);
        }
        let h = self.shape.h;
        let w = self.shape.w;
        let pixels = self.shape.pixels_i32();
        // Bounded by `parse_architecture`; see `Architecture`.
        let d = self.arch.dim;
        let hd = self.arch.hidden;
        let k = self.arch.kernel_size;
        let s = self.arch.scale;
        let fc1_stride = lanes_i32(2 * hd);
        let gated_stride = lanes_i32(hd);

        {
            let mut rgb = self.rgb_buf;
            let mut inp = input;
            let mut h_arg = h;
            let mut w_arg = w;
            self.elementwise(
                stream,
                if self.fp16 {
                    KernelFn::PackRgbNhwcF16
                } else {
                    KernelFn::PackRgbNhwcF32
                },
                pixels * RGB_LANES_I32,
                &mut [
                    (&mut rgb as *mut u64).cast(),
                    (&mut inp as *mut u64).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                ],
            )?;
        }

        let stem = self.device_model.stem;
        self.conv(self.state, self.rgb_buf, h, w, stem)?;
        if self.device_model.blocks.is_empty() {
            let mut st = self.state;
            let mut sb = self.weights + (stem.bias as u64);
            let mut d_arg = d;
            let mut cnt = (pixels * d) / 2;
            let mut params: [*mut c_void; 4] = [
                (&mut st as *mut u64).cast(),
                (&mut sb as *mut u64).cast(),
                (&mut d_arg as *mut i32).cast(),
                (&mut cnt as *mut i32).cast(),
            ];
            self.launch(stream, KernelFn::AddBiasNhwc, (pixels * d) / 2, &mut params)?;
        } else {
            let b0 = self.device_model.blocks[0];
            let mut st = self.state;
            let mut no = self.norm_out;
            let mut sb = self.weights + (stem.bias as u64);
            let mut nw = self.weights + (b0.norm_weight as u64);
            let mut nb = self.weights + (b0.norm_bias as u64);
            let mut d_arg = d;
            let mut pix = pixels;
            let mut params: [*mut c_void; 7] = [
                (&mut st as *mut u64).cast(),
                (&mut no as *mut u64).cast(),
                (&mut sb as *mut u64).cast(),
                (&mut nw as *mut u64).cast(),
                (&mut nb as *mut u64).cast(),
                (&mut d_arg as *mut i32).cast(),
                (&mut pix as *mut i32).cast(),
            ];
            self.launch(stream, KernelFn::BiasNormNhwc, pixels * 32, &mut params)?;
        }

        let tiles_x = (w + 15) / 16;
        let tiles_y = (h + 15) / 16;
        let num_blocks = self.device_model.blocks.len();
        if self.fused_gate {
            let exp_tx = (w + 15) / 16;
            let exp_ty = (h + 7) / 8;
            let (dw_tile_w, dw_tile_h) = (32, if k == 17 { 32 } else { 16 });
            let dw_tx = (w + dw_tile_w - 1) / dw_tile_w;
            let dw_ty = (h + dw_tile_h - 1) / dw_tile_h;
            // Each thread computes four rows.
            let dw_threads = (dw_tile_w * dw_tile_h / 4) as u32;
            let exp_grid = (exp_tx * exp_ty * self.shape.n) as u32;
            let dw_grid = (dw_tx * dw_ty) as u32;
            let proj_grid = (tiles_x * tiles_y * self.shape.n) as u32;
            let d64 = d == 64;
            let exp_smem = if d64 { 48384u32 } else { 39168u32 };
            let dw_smem = ((dw_tile_h + k - 1) * (dw_tile_w + k - 1) * 16
                + k * k * if self.dw_fp16 { 16 } else { 32 }) as u32;
            let proj_smem = if d64 { 33024u32 } else { 29952u32 };
            let elem = 2usize;
            let px = self.shape.pixels();
            let (du, hdu) = (self.arch.d(), self.arch.hd());
            let mut gated_planar_buf = self.projected;
            let mut dw_gated_buf = gated_planar_buf + (px * (hdu - du) * elem) as u64;
            let mut dw_v_buf = gated_planar_buf + (px * hdu * elem) as u64;
            let mut dw_g_buf = dw_v_buf + (px * du * elem) as u64;

            let expand_k = match (d64, self.fp16) {
                (true, true) => KernelFn::MosrExpandGateFp16,
                (true, false) => KernelFn::MosrExpandGateMixed,
                (false, true) => KernelFn::MosrExpandGateD48Fp16,
                (false, false) => KernelFn::MosrExpandGateD48Mixed,
            };
            let dw_planar_k = match (k == 7, self.dw_fp16) {
                (true, true) => KernelFn::MosrDwGatePlanarK7F16,
                (true, false) => KernelFn::MosrDwGatePlanarK7F32,
                (false, true) => KernelFn::MosrDwGatePlanarK17F16,
                (false, false) => KernelFn::MosrDwGatePlanarK17F32,
            };
            let proj_norm_k = match (d64, self.fp16) {
                (true, true) => KernelFn::MosrProjectResNormFp16,
                (true, false) => KernelFn::MosrProjectResNormMixed,
                (false, true) => KernelFn::MosrProjectResNormD48Fp16,
                (false, false) => KernelFn::MosrProjectResNormD48Mixed,
            };
            let proj_last_k = match (d64, self.fp16) {
                (true, true) => KernelFn::MosrProjectResFp16,
                (true, false) => KernelFn::MosrProjectResMixed,
                (false, true) => KernelFn::MosrProjectResD48Fp16,
                (false, false) => KernelFn::MosrProjectResD48Mixed,
            };

            for idx in 0..num_blocks {
                let blk = self.device_model.blocks[idx];
                {
                    let mut no = self.norm_out;
                    let mut fc1_w = self.weights + (blk.fc1.weight as u64);
                    let mut fc1_b = self.weights + (blk.fc1.bias as u64);
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut ex_arg = exp_tx;
                    let mut ey_arg = exp_ty;
                    let mut pix_arg = pixels;
                    let mut params: [*mut c_void; 11] = [
                        (&mut gated_planar_buf as *mut u64).cast(),
                        (&mut dw_v_buf as *mut u64).cast(),
                        (&mut dw_g_buf as *mut u64).cast(),
                        (&mut no as *mut u64).cast(),
                        (&mut fc1_w as *mut u64).cast(),
                        (&mut fc1_b as *mut u64).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut w_arg as *mut i32).cast(),
                        (&mut ex_arg as *mut i32).cast(),
                        (&mut ey_arg as *mut i32).cast(),
                        (&mut pix_arg as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.shared.functions[expand_k as usize],
                        stream,
                        (exp_grid, 1, 1),
                        (384, 1, 1),
                        exp_smem,
                        &mut params,
                    )?;
                }
                {
                    let mut dw_w = self.weights + (blk.dw.weight as u64);
                    let mut dw_b = self.weights + (blk.dw.bias as u64);
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut tx_arg = dw_tx;
                    let mut pix_arg = pixels;
                    let mut params: [*mut c_void; 9] = [
                        (&mut dw_gated_buf as *mut u64).cast(),
                        (&mut dw_v_buf as *mut u64).cast(),
                        (&mut dw_g_buf as *mut u64).cast(),
                        (&mut dw_w as *mut u64).cast(),
                        (&mut dw_b as *mut u64).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut w_arg as *mut i32).cast(),
                        (&mut tx_arg as *mut i32).cast(),
                        (&mut pix_arg as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.shared.functions[dw_planar_k as usize],
                        stream,
                        (dw_grid, (d / 8) as u32, self.shape.n as u32),
                        (dw_threads, 1, 1),
                        dw_smem,
                        &mut params,
                    )?;
                }
                {
                    let do_norm = idx + 1 < num_blocks;
                    let pk = if do_norm { proj_norm_k } else { proj_last_k };
                    let mut st = self.state;
                    let mut no = self.norm_out;
                    let mut fc2_w = self.weights + (blk.fc2.weight as u64);
                    let mut fc2_b = self.weights + (blk.fc2.bias as u64);
                    let mut nw = if do_norm {
                        self.weights + (self.device_model.blocks[idx + 1].norm_weight as u64)
                    } else {
                        self.weights
                    };
                    let mut nb = if do_norm {
                        self.weights + (self.device_model.blocks[idx + 1].norm_bias as u64)
                    } else {
                        self.weights
                    };
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut tx_arg = tiles_x;
                    let mut ty_arg = tiles_y;
                    let mut pix_arg = pixels;
                    let mut params: [*mut c_void; 12] = [
                        (&mut st as *mut u64).cast(),
                        (&mut no as *mut u64).cast(),
                        (&mut gated_planar_buf as *mut u64).cast(),
                        (&mut fc2_w as *mut u64).cast(),
                        (&mut fc2_b as *mut u64).cast(),
                        (&mut nw as *mut u64).cast(),
                        (&mut nb as *mut u64).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut w_arg as *mut i32).cast(),
                        (&mut tx_arg as *mut i32).cast(),
                        (&mut ty_arg as *mut i32).cast(),
                        (&mut pix_arg as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.shared.functions[pk as usize],
                        stream,
                        (proj_grid, 1, 1),
                        (256, 1, 1),
                        proj_smem,
                        &mut params,
                    )?;
                }
            }
        } else {
            let radius = k / 2;
            let plain = hd - d;
            let use_plain_vec8 = plain > 0
                && (plain % 8 == 0)
                && (fc1_stride % 8 == 0)
                && (gated_stride % 8 == 0)
                && (gated_stride == hd);
            let use_dw_8ch = (d % 8 == 0)
                && ((2 * hd - d) % 8 == 0)
                && ((hd - d) % 8 == 0)
                && (fc1_stride % 8 == 0)
                && (gated_stride % 8 == 0)
                && (k == 7 || k == 17);
            let smem_bytes =
                (((16 + 2 * radius) * (16 + 2 * radius) * if use_dw_8ch { 8 } else { 4 }) as u32)
                    * 4;
            for idx in 0..num_blocks {
                let blk = self.device_model.blocks[idx];
                self.conv(self.projected, self.norm_out, h, w, blk.fc1)?;
                if plain > 0 {
                    let mut g = self.gated;
                    let mut p = self.projected;
                    let mut b = self.weights + (blk.fc1.bias as u64);
                    let mut d_arg = d;
                    let mut hd_arg = hd;
                    let mut fs_arg = fc1_stride;
                    let mut gs_arg = gated_stride;
                    let (pk, count) = if use_plain_vec8 {
                        (KernelFn::PlainGateNhwcVec8, pixels * (plain >> 3))
                    } else {
                        (KernelFn::PlainGateNhwc, pixels * plain)
                    };
                    self.elementwise(
                        stream,
                        pk,
                        count,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut p as *mut u64).cast(),
                            (&mut b as *mut u64).cast(),
                            (&mut d_arg as *mut i32).cast(),
                            (&mut hd_arg as *mut i32).cast(),
                            (&mut fs_arg as *mut i32).cast(),
                            (&mut gs_arg as *mut i32).cast(),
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
                    let mut fs_arg = fc1_stride;
                    let mut gs_arg = gated_stride;
                    let mut k_arg = k;
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut tx_arg = tiles_x;
                    if use_dw_8ch {
                        let dw_8ch = if k == 7 {
                            KernelFn::DwGateNhwc8chK7
                        } else {
                            KernelFn::DwGateNhwc8chK17
                        };
                        let mut params: [*mut c_void; 12] = [
                            (&mut g_out as *mut u64).cast(),
                            (&mut p_in as *mut u64).cast(),
                            (&mut fc1_b as *mut u64).cast(),
                            (&mut dw_w as *mut u64).cast(),
                            (&mut dw_b as *mut u64).cast(),
                            (&mut d_arg as *mut i32).cast(),
                            (&mut hd_arg as *mut i32).cast(),
                            (&mut fs_arg as *mut i32).cast(),
                            (&mut gs_arg as *mut i32).cast(),
                            (&mut h_arg as *mut i32).cast(),
                            (&mut w_arg as *mut i32).cast(),
                            (&mut tx_arg as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.shared.functions[dw_8ch as usize],
                            stream,
                            (
                                (tiles_x * tiles_y) as u32,
                                (d / 8) as u32,
                                self.shape.n as u32,
                            ),
                            (256, 1, 1),
                            smem_bytes,
                            &mut params,
                        )?;
                    } else {
                        let mut params: [*mut c_void; 13] = [
                            (&mut g_out as *mut u64).cast(),
                            (&mut p_in as *mut u64).cast(),
                            (&mut fc1_b as *mut u64).cast(),
                            (&mut dw_w as *mut u64).cast(),
                            (&mut dw_b as *mut u64).cast(),
                            (&mut d_arg as *mut i32).cast(),
                            (&mut hd_arg as *mut i32).cast(),
                            (&mut fs_arg as *mut i32).cast(),
                            (&mut gs_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                            (&mut h_arg as *mut i32).cast(),
                            (&mut w_arg as *mut i32).cast(),
                            (&mut tx_arg as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.shared.functions[KernelFn::DwGateNhwc as usize],
                            stream,
                            (
                                (tiles_x * tiles_y) as u32,
                                (d / 4) as u32,
                                self.shape.n as u32,
                            ),
                            (256, 1, 1),
                            smem_bytes,
                            &mut params,
                        )?;
                    }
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
                    let mut pix = pixels;
                    let mut params: [*mut c_void; 8] = [
                        (&mut st as *mut u64).cast(),
                        (&mut no as *mut u64).cast(),
                        (&mut no as *mut u64).cast(),
                        (&mut fc2_b as *mut u64).cast(),
                        (&mut nw as *mut u64).cast(),
                        (&mut nb as *mut u64).cast(),
                        (&mut d_arg as *mut i32).cast(),
                        (&mut pix as *mut i32).cast(),
                    ];
                    self.launch(
                        stream,
                        KernelFn::MishResidualNormNhwc,
                        pixels * 32,
                        &mut params,
                    )?;
                } else {
                    let mut st = self.state;
                    let mut no = self.norm_out;
                    let mut fc2_b = self.weights + (blk.fc2.bias as u64);
                    let mut d_arg = d;
                    let mut cnt = (pixels * d) / 2;
                    let mut params: [*mut c_void; 5] = [
                        (&mut st as *mut u64).cast(),
                        (&mut no as *mut u64).cast(),
                        (&mut fc2_b as *mut u64).cast(),
                        (&mut d_arg as *mut i32).cast(),
                        (&mut cnt as *mut i32).cast(),
                    ];
                    self.launch(
                        stream,
                        KernelFn::MishBiasResidualNhwc,
                        (pixels * d) / 2,
                        &mut params,
                    )?;
                }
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
            let mut cnt = pixels * d;
            let mut params: [*mut c_void; 4] = [
                (&mut p as *mut u64).cast(),
                (&mut b as *mut u64).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut cnt as *mut i32).cast(),
            ];
            self.launch(
                stream,
                KernelFn::MishBiasInplaceNhwc,
                pixels * d,
                &mut params,
            )?;
        }
        self.conv(self.gated, self.projected, h, w, tail1)?;
        {
            let mut g = self.gated;
            let mut b = self.weights + (tail1.bias as u64);
            let mut ch = d;
            let mut cnt = (pixels * d) / 2;
            let mut params: [*mut c_void; 4] = [
                (&mut g as *mut u64).cast(),
                (&mut b as *mut u64).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut cnt as *mut i32).cast(),
            ];
            self.launch(
                stream,
                KernelFn::MishBiasInplaceNhwc,
                (pixels * d) / 2,
                &mut params,
            )?;
        }
        self.conv(self.state, self.gated, h, w, tail2)?;

        self.conv(self.norm_out, self.rgb_buf, h, w, sc0)?;
        {
            let mut no = self.norm_out;
            let mut b = self.weights + (sc0.bias as u64);
            let mut ch = d;
            let mut cnt = (pixels * d) / 2;
            let mut params: [*mut c_void; 4] = [
                (&mut no as *mut u64).cast(),
                (&mut b as *mut u64).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut cnt as *mut i32).cast(),
            ];
            self.launch(
                stream,
                KernelFn::MishBiasInplaceNhwc,
                (pixels * d) / 2,
                &mut params,
            )?;
        }
        self.conv(self.gated, self.norm_out, h, w, sc1)?;
        {
            let mut g = self.gated;
            let mut b = self.weights + (sc1.bias as u64);
            let mut ch = d;
            let mut cnt = (pixels * d) / 2;
            let mut params: [*mut c_void; 4] = [
                (&mut g as *mut u64).cast(),
                (&mut b as *mut u64).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut cnt as *mut i32).cast(),
            ];
            self.launch(
                stream,
                KernelFn::MishBiasInplaceNhwc,
                (pixels * d) / 2,
                &mut params,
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
            let mut cnt = (pixels * d) / 2;
            let mut params: [*mut c_void; 7] = [
                (&mut st as *mut u64).cast(),
                (&mut t2b as *mut u64).cast(),
                (&mut g as *mut u64).cast(),
                (&mut p as *mut u64).cast(),
                (&mut scb as *mut u64).cast(),
                (&mut d_arg as *mut i32).cast(),
                (&mut cnt as *mut i32).cast(),
            ];
            self.launch(
                stream,
                KernelFn::CombineBodyShortcutNhwc,
                (pixels * d) / 2,
                &mut params,
            )?;
        }

        if self.arch.upsampler == UpsamplerKind::Dys as u32 {
            let dys_off = self.device_model.dys_offset;
            let dys_scp = self.device_model.dys_scope;
            let dys_end = self.device_model.dys_end;
            let mut off_stride = lanes_i32(2 * self.arch.dysample_groups * s * s);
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
                    KernelFn::DysampleNhwc,
                    pixels * s * s * grp,
                    &mut [
                        (&mut smp as *mut u64).cast(),
                        (&mut st as *mut u64).cast(),
                        (&mut off as *mut u64).cast(),
                        (&mut ob as *mut u64).cast(),
                        (&mut scp as *mut u64).cast(),
                        (&mut off_stride as *mut i32).cast(),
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
                let mut lanes_arg = RGB_LANES_I32;
                let mut sh = s * h;
                let mut sw = s * w;
                self.elementwise(
                    stream,
                    if self.fp16 {
                        KernelFn::UnpackRgbNhwcF16
                    } else {
                        KernelFn::UnpackRgbNhwcF32
                    },
                    pixels * 3 * s * s,
                    &mut [
                        (&mut out_ptr as *mut u64).cast(),
                        (&mut end_ptr as *mut u64).cast(),
                        (&mut eb as *mut u64).cast(),
                        (&mut ch as *mut i32).cast(),
                        (&mut lanes_arg as *mut i32).cast(),
                        (&mut sh as *mut i32).cast(),
                        (&mut sw as *mut i32).cast(),
                    ],
                )?;
            }
        } else {
            let up_ens: i32 = narrow(
                if self.fold_gps {
                    1
                } else {
                    self.arch.gps_ensemble()
                },
                "MoSR GPS ensemble",
            )?;
            let mut up_stride = lanes_i32(3 * s * s * up_ens);
            let up = self.device_model.upsample_conv;
            self.conv(self.upsample_buf, self.state, h, w, up)?;
            let mut out_ptr = output;
            let mut up_ptr = self.upsample_buf;
            let mut ub = self.weights + (up.bias as u64);
            let mut ch = 3i32;
            let mut s_arg = s;
            let mut h_arg = h;
            let mut w_arg = w;
            let mut ens_arg = up_ens;
            self.elementwise(
                stream,
                if self.fp16 {
                    KernelFn::GpsShuffleNhwcF16
                } else {
                    KernelFn::GpsShuffleNhwcF32
                },
                pixels * 3 * s * s,
                &mut [
                    (&mut out_ptr as *mut u64).cast(),
                    (&mut up_ptr as *mut u64).cast(),
                    (&mut ub as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut s_arg as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                    (&mut ens_arg as *mut i32).cast(),
                    (&mut up_stride as *mut i32).cast(),
                ],
            )?;
        }
        Ok(())
    }

    pub(super) fn execute(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        target: CUstream,
    ) -> Result<()> {
        if let Some(exec) = &self.executable {
            let input_bytes = self.shape.rgb_bytes(self.fp16);
            let s = self.arch.s();
            if input != self.stage_in.as_ptr() {
                memcpy_d_to_d_async(self.stage_in.as_ptr(), input, input_bytes, target)?;
            }
            exec.launch(target)?;
            if output != self.stage_out.as_ptr() {
                memcpy_d_to_d_async(output, self.stage_out.as_ptr(), input_bytes * s * s, target)?;
            }
            return Ok(());
        }
        self.bind_stream(target)?;
        self.forward(input, output, target)
    }
}
