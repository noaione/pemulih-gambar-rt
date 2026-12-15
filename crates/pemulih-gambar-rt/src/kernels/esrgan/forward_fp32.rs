//! Forward pass for the NCHW FP32 reference ESRGAN path.

use super::plan::PlanKind;
use super::{EsrganSession, KernelFn};
use crate::error::Result;
use pemulih_gambar_cuda::memcpy_d_to_d_async;
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use std::ffi::c_void;

impl EsrganSession {
    pub(super) fn forward_fp32(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        let n = self.shape.n;
        let h = self.shape.h;
        let w = self.shape.w;
        let hb = self.shape.hb;
        let wb = self.shape.wb;
        let hw = hb * wb;
        let pb = self.shape.body_pixels_i32();
        let sf = self.arch.shuffle_factor;
        let nf = self.arch.num_filters;
        let gc = self.arch.growth_channels;
        let batch_nchw = n == 1;

        // 1. Pack + optional pixel_unshuffle into rgb_buf [N, in_nc, hb, wb]
        {
            let mut dst = self.rgb_buf;
            let mut inp = input;
            let mut n_arg = n;
            let mut h_arg = h;
            let mut w_arg = w;
            let mut hb_arg = hb;
            let mut wb_arg = wb;
            let mut sf_arg = sf;
            let count = pb * (self.arch.in_nc_internal() as i32);
            let mut params: [*mut c_void; 8] = [
                (&mut dst as *mut u64).cast(),
                (&mut inp as *mut u64).cast(),
                (&mut n_arg as *mut i32).cast(),
                (&mut h_arg as *mut i32).cast(),
                (&mut w_arg as *mut i32).cast(),
                (&mut hb_arg as *mut i32).cast(),
                (&mut wb_arg as *mut i32).cast(),
                (&mut sf_arg as *mut i32).cast(),
            ];
            self.launch(stream, KernelFn::PackUnshuffleNchwF32, count, &mut params)?;
        }

        // 2. conv_first -> fea_buf, add bias
        let stem = self.device_model.conv_first;
        self.conv(
            self.fea_buf,
            self.rgb_buf,
            hb,
            wb,
            stem,
            PlanKind::Unfused,
            0,
        )?;
        {
            let mut buf = self.fea_buf;
            let mut b = self.weights + stem.bias as u64;
            let mut ch = nf;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::AddBiasNchwF32,
                pb * nf,
                &mut [
                    (&mut buf as *mut u64).cast(),
                    (&mut b as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        }

        let fea_bytes = self.shape.body_pixels() * self.arch.nf() * 4;
        memcpy_d_to_d_async(self.rrdb_buf, self.fea_buf, fea_bytes, stream)?;
        if batch_nchw {
            memcpy_d_to_d_async(self.cat_buf, self.fea_buf, fea_bytes, stream)?;
        } else {
            let plane_bytes = (hw as usize) * 4;
            for batch in 0..(n as usize) {
                memcpy_d_to_d_async(
                    self.cat_buf + (batch * self.arch.cat_channels() * plane_bytes) as u64,
                    self.fea_buf + (batch * (nf as usize) * plane_bytes) as u64,
                    (nf as usize) * plane_bytes,
                    stream,
                )?;
            }
        }

        let num_blocks = self.device_model.blocks.len();
        for b_idx in 0..num_blocks {
            let rrdb = self.device_model.blocks[b_idx];
            for (rdb_idx, &rdb) in rrdb.rdbs.iter().enumerate() {
                for (i, &c) in rdb.convs.iter().enumerate().take(4) {
                    let cin = nf + (i as i32) * gc;
                    if batch_nchw {
                        let out_ptr =
                            self.cat_buf + (self.shape.body_pixels() * (cin as usize) * 4) as u64;
                        self.conv(out_ptr, self.cat_buf, hb, wb, c, PlanKind::Unfused, 0)?;
                        let mut buf = out_ptr;
                        let mut b = self.weights + c.bias as u64;
                        let mut ch = gc;
                        let mut hw_arg = hw;
                        self.elementwise(
                            stream,
                            KernelFn::BiasLeakyReluNchwF32,
                            pb * gc,
                            &mut [
                                (&mut buf as *mut u64).cast(),
                                (&mut b as *mut u64).cast(),
                                (&mut ch as *mut i32).cast(),
                                (&mut hw_arg as *mut i32).cast(),
                            ],
                        )?;
                    } else {
                        // N > 1: copy existing planes for this batch from cat_buf into packed_in_buf
                        let plane_bytes = (hw as usize) * 4;
                        for batch in 0..(n as usize) {
                            let dst_off = (batch * (cin as usize) * plane_bytes) as u64;
                            memcpy_d_to_d_async(
                                self.packed_in_buf + dst_off,
                                self.cat_buf
                                    + (batch * self.arch.cat_channels() * plane_bytes) as u64,
                                (cin as usize) * plane_bytes,
                                stream,
                            )?;
                        }
                        self.conv(
                            self.tmp_gc_buf,
                            self.packed_in_buf,
                            hb,
                            wb,
                            c,
                            PlanKind::Unfused,
                            0,
                        )?;
                        let mut buf = self.tmp_gc_buf;
                        let mut b = self.weights + c.bias as u64;
                        let mut ch = gc;
                        let mut hw_arg = hw;
                        self.elementwise(
                            stream,
                            KernelFn::BiasLeakyReluNchwF32,
                            pb * gc,
                            &mut [
                                (&mut buf as *mut u64).cast(),
                                (&mut b as *mut u64).cast(),
                                (&mut ch as *mut i32).cast(),
                                (&mut hw_arg as *mut i32).cast(),
                            ],
                        )?;
                        for batch in 0..(n as usize) {
                            memcpy_d_to_d_async(
                                self.cat_buf
                                    + ((batch * self.arch.cat_channels() + (cin as usize))
                                        * plane_bytes) as u64,
                                self.tmp_gc_buf + (batch * (gc as usize) * plane_bytes) as u64,
                                (gc as usize) * plane_bytes,
                                stream,
                            )?;
                        }
                    }
                }
                let c5 = rdb.convs[4];
                self.conv(
                    self.conv5_buf,
                    self.cat_buf,
                    hb,
                    wb,
                    c5,
                    PlanKind::Unfused,
                    0,
                )?;
                let mut c5_bias = self.weights + c5.bias as u64;
                if rdb_idx < 2 {
                    if batch_nchw {
                        let mut dst = self.cat_buf;
                        let mut rin = self.cat_buf;
                        let mut c5o = self.conv5_buf;
                        let mut nf_arg = nf;
                        let mut hw_arg = hw;
                        self.elementwise(
                            stream,
                            KernelFn::RdbResidualNchwF32,
                            pb * nf,
                            &mut [
                                (&mut dst as *mut u64).cast(),
                                (&mut rin as *mut u64).cast(),
                                (&mut c5o as *mut u64).cast(),
                                (&mut c5_bias as *mut u64).cast(),
                                (&mut nf_arg as *mut i32).cast(),
                                (&mut hw_arg as *mut i32).cast(),
                            ],
                        )?;
                    } else {
                        // Extract first nf planes per batch into packed_in_buf, update, write back
                        let plane_bytes = (hw as usize) * 4;
                        for batch in 0..(n as usize) {
                            memcpy_d_to_d_async(
                                self.packed_in_buf + (batch * (nf as usize) * plane_bytes) as u64,
                                self.cat_buf
                                    + (batch * self.arch.cat_channels() * plane_bytes) as u64,
                                (nf as usize) * plane_bytes,
                                stream,
                            )?;
                        }
                        let mut dst = self.packed_in_buf;
                        let mut rin = self.packed_in_buf;
                        let mut c5o = self.conv5_buf;
                        let mut nf_arg = nf;
                        let mut hw_arg = hw;
                        self.elementwise(
                            stream,
                            KernelFn::RdbResidualNchwF32,
                            pb * nf,
                            &mut [
                                (&mut dst as *mut u64).cast(),
                                (&mut rin as *mut u64).cast(),
                                (&mut c5o as *mut u64).cast(),
                                (&mut c5_bias as *mut u64).cast(),
                                (&mut nf_arg as *mut i32).cast(),
                                (&mut hw_arg as *mut i32).cast(),
                            ],
                        )?;
                        for batch in 0..(n as usize) {
                            memcpy_d_to_d_async(
                                self.cat_buf
                                    + (batch * self.arch.cat_channels() * plane_bytes) as u64,
                                self.packed_in_buf + (batch * (nf as usize) * plane_bytes) as u64,
                                (nf as usize) * plane_bytes,
                                stream,
                            )?;
                        }
                    }
                } else {
                    if !batch_nchw {
                        let plane_bytes = (hw as usize) * 4;
                        for batch in 0..(n as usize) {
                            memcpy_d_to_d_async(
                                self.packed_in_buf + (batch * (nf as usize) * plane_bytes) as u64,
                                self.cat_buf
                                    + (batch * self.arch.cat_channels() * plane_bytes) as u64,
                                (nf as usize) * plane_bytes,
                                stream,
                            )?;
                        }
                    }
                    let mut rr = self.rrdb_buf;
                    let mut rx = if batch_nchw {
                        self.cat_buf
                    } else {
                        self.packed_in_buf
                    };
                    let mut c5o = self.conv5_buf;
                    let mut nf_arg = nf;
                    let mut hw_arg = hw;
                    self.elementwise(
                        stream,
                        KernelFn::RrdbResidualNchwF32,
                        pb * nf,
                        &mut [
                            (&mut rr as *mut u64).cast(),
                            (&mut rx as *mut u64).cast(),
                            (&mut c5o as *mut u64).cast(),
                            (&mut c5_bias as *mut u64).cast(),
                            (&mut nf_arg as *mut i32).cast(),
                            (&mut hw_arg as *mut i32).cast(),
                        ],
                    )?;
                    if b_idx + 1 < num_blocks {
                        if batch_nchw {
                            memcpy_d_to_d_async(self.cat_buf, self.rrdb_buf, fea_bytes, stream)?;
                        } else {
                            let plane_bytes = (hw as usize) * 4;
                            for batch in 0..(n as usize) {
                                memcpy_d_to_d_async(
                                    self.cat_buf
                                        + (batch * self.arch.cat_channels() * plane_bytes) as u64,
                                    self.rrdb_buf + (batch * (nf as usize) * plane_bytes) as u64,
                                    (nf as usize) * plane_bytes,
                                    stream,
                                )?;
                            }
                        }
                    }
                }
            }
        }

        // 5. conv_body + shortcut -> tail_a
        let cb = self.device_model.conv_body;
        self.conv(
            self.conv5_buf,
            self.rrdb_buf,
            hb,
            wb,
            cb,
            PlanKind::Unfused,
            0,
        )?;
        {
            let mut dst = self.tail_a;
            let mut fea = self.fea_buf;
            let mut cbo = self.conv5_buf;
            let mut cbb = self.weights + cb.bias as u64;
            let mut nf_arg = nf;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::BodyShortcutNchwF32,
                pb * nf,
                &mut [
                    (&mut dst as *mut u64).cast(),
                    (&mut fea as *mut u64).cast(),
                    (&mut cbo as *mut u64).cast(),
                    (&mut cbb as *mut u64).cast(),
                    (&mut nf_arg as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        }

        // 6. Upsample stages
        let mut cur_h = hb;
        let mut cur_w = wb;
        let upconvs = self.device_model.upconvs.clone();
        for up in upconvs {
            {
                let mut dst = self.tail_b;
                let mut src = self.tail_a;
                let mut planes = n * nf;
                let mut ch_arg = cur_h;
                let mut cw_arg = cur_w;
                let count = planes * (cur_h * 2) * (cur_w * 2);
                let mut params: [*mut c_void; 5] = [
                    (&mut dst as *mut u64).cast(),
                    (&mut src as *mut u64).cast(),
                    (&mut planes as *mut i32).cast(),
                    (&mut ch_arg as *mut i32).cast(),
                    (&mut cw_arg as *mut i32).cast(),
                ];
                self.launch(stream, KernelFn::Nearest2xNchwF32, count, &mut params)?;
            }
            cur_h *= 2;
            cur_w *= 2;
            self.conv(
                self.tail_a,
                self.tail_b,
                cur_h,
                cur_w,
                up,
                PlanKind::Unfused,
                0,
            )?;
            let mut buf = self.tail_a;
            let mut b = self.weights + up.bias as u64;
            let mut ch = nf;
            let mut cur_hw = cur_h * cur_w;
            self.elementwise(
                stream,
                KernelFn::BiasLeakyReluNchwF32,
                n * cur_hw * nf,
                &mut [
                    (&mut buf as *mut u64).cast(),
                    (&mut b as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut cur_hw as *mut i32).cast(),
                ],
            )?;
        }

        // 7. hr_conv0
        let hr0 = self.device_model.hr_conv0;
        self.conv(
            self.tail_b,
            self.tail_a,
            cur_h,
            cur_w,
            hr0,
            PlanKind::Unfused,
            0,
        )?;
        {
            let mut buf = self.tail_b;
            let mut b = self.weights + hr0.bias as u64;
            let mut ch = nf;
            let mut cur_hw = cur_h * cur_w;
            self.elementwise(
                stream,
                KernelFn::BiasLeakyReluNchwF32,
                n * cur_hw * nf,
                &mut [
                    (&mut buf as *mut u64).cast(),
                    (&mut b as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut cur_hw as *mut i32).cast(),
                ],
            )?;
        }

        // 8. hr_conv1 -> tail_a
        let hr1 = self.device_model.hr_conv1;
        self.conv(
            self.tail_a,
            self.tail_b,
            cur_h,
            cur_w,
            hr1,
            PlanKind::Unfused,
            0,
        )?;

        // 9. Crop + bias -> output
        {
            let mut out = output;
            let mut src = self.tail_a;
            let mut b = self.weights + hr1.bias as u64;
            let mut n_arg = n;
            let mut oh_arg = h * self.arch.scale;
            let mut ow_arg = w * self.arch.scale;
            let mut fh_arg = cur_h;
            let mut fw_arg = cur_w;
            let count = n * 3 * oh_arg * ow_arg;
            let mut params: [*mut c_void; 8] = [
                (&mut out as *mut u64).cast(),
                (&mut src as *mut u64).cast(),
                (&mut b as *mut u64).cast(),
                (&mut n_arg as *mut i32).cast(),
                (&mut oh_arg as *mut i32).cast(),
                (&mut ow_arg as *mut i32).cast(),
                (&mut fh_arg as *mut i32).cast(),
                (&mut fw_arg as *mut i32).cast(),
            ];
            self.launch(stream, KernelFn::CropNchwF32, count, &mut params)?;
        }
        Ok(())
    }
}
