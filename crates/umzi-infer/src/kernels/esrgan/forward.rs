//! Forward pass for the NHWC FP16/mixed ESRGAN path.

use super::memory::RdbPath;
use super::network::{Filter, tail_strips};
use super::plan::PlanKind;
use super::{EsrganSession, KernelFn, RGB_OUT_LANES_I32, THREADS, lanes_i32};
use crate::error::Result;
use std::collections::hash_map::Entry;
use std::ffi::c_void;
use umzi_cuda::sys::cuda::{CUdeviceptr, CUstream};
use umzi_cuda::{bind_conv_variant, cudnn_backend_execute, launch_kernel, memcpy_d_to_d_async};

impl EsrganSession {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_direct_rdb_conv(
        &self,
        stream: CUstream,
        cat_buf: CUdeviceptr,
        filter: Filter,
        h: i32,
        w: i32,
        s_cat: i32,
        dst_off: i32,
        half_acc: bool,
    ) -> Result<()> {
        let mut cat = cat_buf;
        let mut pw = self.weights + filter.tail_weight as u64;
        let mut b = self.weights + filter.bias as u64;
        let mut n_arg = self.shape.n;
        let mut h_arg = h;
        let mut w_arg = w;
        let mut cin_arg = filter.cin as i32;
        let mut scat_arg = s_cat;
        let mut doff_arg = dst_off;
        let mut params: [*mut c_void; 9] = [
            (&mut cat as *mut u64).cast(),
            (&mut pw as *mut u64).cast(),
            (&mut b as *mut u64).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut h_arg as *mut i32).cast(),
            (&mut w_arg as *mut i32).cast(),
            (&mut cin_arg as *mut i32).cast(),
            (&mut scat_arg as *mut i32).cast(),
            (&mut doff_arg as *mut i32).cast(),
        ];
        let gx = ((w + 15) / 16) as u32;
        let gy = ((h + 7) / 8) as u32;
        let gz = self.shape.n as u32;
        let kernel = if half_acc {
            KernelFn::Direct3x3StridedXyF16
        } else {
            KernelFn::Direct3x3StridedXyF32
        };
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            (gx, gy, gz),
            (128, 1, 1),
            0,
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_conv64_res(
        &self,
        stream: CUstream,
        src: CUdeviceptr,
        res_in: CUdeviceptr,
        dst: CUdeviceptr,
        rrdb_buf: CUdeviceptr,
        filter: Filter,
        h: i32,
        w: i32,
        src_stride: i32,
        res_stride: i32,
        dst_stride: i32,
        conv_scale: f32,
        half_acc: bool,
    ) -> Result<()> {
        let mut s = src;
        let mut ri = res_in;
        let mut d = dst;
        let mut rr = rrdb_buf;
        let mut pw = self.weights + filter.tail_weight as u64;
        let mut b = self.weights + filter.bias as u64;
        let mut n_arg = self.shape.n;
        let mut h_arg = h;
        let mut w_arg = w;
        let mut cin_arg = filter.cin as i32;
        let mut ss = src_stride;
        let mut rs = res_stride;
        let mut ds = dst_stride;
        let mut sc = conv_scale;
        let mut params: [*mut c_void; 14] = [
            (&mut s as *mut u64).cast(),
            (&mut ri as *mut u64).cast(),
            (&mut d as *mut u64).cast(),
            (&mut rr as *mut u64).cast(),
            (&mut pw as *mut u64).cast(),
            (&mut b as *mut u64).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut h_arg as *mut i32).cast(),
            (&mut w_arg as *mut i32).cast(),
            (&mut cin_arg as *mut i32).cast(),
            (&mut ss as *mut i32).cast(),
            (&mut rs as *mut i32).cast(),
            (&mut ds as *mut i32).cast(),
            (&mut sc as *mut f32).cast(),
        ];
        let gx = ((w + 15) / 16) as u32;
        let gy = ((h + 7) / 8) as u32;
        let gz = self.shape.n as u32;
        let kernel = if half_acc {
            KernelFn::Conv64ResF16
        } else {
            KernelFn::Conv64ResF32
        };
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            (gx, gy, gz),
            (128, 1, 1),
            0,
            &mut params,
        )?;
        Ok(())
    }

    pub(super) fn launch_upconv_nearest2x(
        &self,
        stream: CUstream,
        dst: CUdeviceptr,
        src: CUdeviceptr,
        filter: Filter,
        h: i32,
        w: i32,
    ) -> Result<()> {
        let mut d = dst;
        let mut s = src;
        let mut tw = self.weights + filter.tail_weight as u64;
        let mut b = self.weights + filter.bias as u64;
        let mut n_arg = 1i32;
        let mut h_arg = h;
        let mut w_arg = w;
        let mut params: [*mut c_void; 7] = [
            (&mut d as *mut u64).cast(),
            (&mut s as *mut u64).cast(),
            (&mut tw as *mut u64).cast(),
            (&mut b as *mut u64).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut h_arg as *mut i32).cast(),
            (&mut w_arg as *mut i32).cast(),
        ];
        let gx = ((w + 7) / 8) as u32;
        let gy = ((h + 7) / 8) as u32;
        launch_kernel(
            self.shared.functions[KernelFn::UpconvNearest2xLeakyF16 as usize],
            stream,
            (gx, gy, 1),
            (128, 1, 1),
            0,
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_hr1_unpack(
        &self,
        stream: CUstream,
        out: CUdeviceptr,
        src: CUdeviceptr,
        filter: Filter,
        src_row: i32,
        rows: i32,
        out_h: i32,
        out_w: i32,
        full_h: i32,
        full_w: i32,
    ) -> Result<()> {
        let mut o = out;
        let mut s = src;
        let mut tw = self.weights + filter.tail_weight as u64;
        let mut b = self.weights + filter.bias as u64;
        let mut sr_arg = src_row;
        let mut rows_arg = rows;
        let mut oh_arg = out_h;
        let mut ow_arg = out_w;
        let mut fh_arg = full_h;
        let mut fw_arg = full_w;
        let mut params: [*mut c_void; 10] = [
            (&mut o as *mut u64).cast(),
            (&mut s as *mut u64).cast(),
            (&mut tw as *mut u64).cast(),
            (&mut b as *mut u64).cast(),
            (&mut sr_arg as *mut i32).cast(),
            (&mut rows_arg as *mut i32).cast(),
            (&mut oh_arg as *mut i32).cast(),
            (&mut ow_arg as *mut i32).cast(),
            (&mut fh_arg as *mut i32).cast(),
            (&mut fw_arg as *mut i32).cast(),
        ];
        let gx = ((out_w + 15) / 16) as u32;
        let gy = ((rows + 3) / 4) as u32;
        let kernel = if self.fp16 {
            KernelFn::HrConv1UnpackF16
        } else {
            KernelFn::HrConv1UnpackF32
        };
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            (gx, gy, 1),
            (128, 1, 1),
            0,
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_winograd(
        &self,
        stream: CUstream,
        kernel: KernelFn,
        tile_h: i32,
        tile_w: i32,
        dst: CUdeviceptr,
        src: CUdeviceptr,
        filter: Filter,
        aux0: CUdeviceptr,
        h: i32,
        w: i32,
        src_stride: i32,
        dst_stride: i32,
        dst_offset: i32,
        aux_stride: i32,
    ) -> Result<()> {
        let mut d = dst;
        let mut s = src;
        let mut ww = self.weights + filter.winograd_weight as u64;
        let mut b = self.weights + filter.bias as u64;
        let mut a0 = aux0;
        let mut n_arg = self.shape.n;
        let mut h_arg = h;
        let mut w_arg = w;
        let mut cin_arg = filter.cin as i32;
        let mut ss = src_stride;
        let mut ds = dst_stride;
        let mut doff = dst_offset;
        let mut axs = aux_stride;
        let mut params: [*mut c_void; 13] = [
            (&mut d as *mut u64).cast(),
            (&mut s as *mut u64).cast(),
            (&mut ww as *mut u64).cast(),
            (&mut b as *mut u64).cast(),
            (&mut a0 as *mut u64).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut h_arg as *mut i32).cast(),
            (&mut w_arg as *mut i32).cast(),
            (&mut cin_arg as *mut i32).cast(),
            (&mut ss as *mut i32).cast(),
            (&mut ds as *mut i32).cast(),
            (&mut doff as *mut i32).cast(),
            (&mut axs as *mut i32).cast(),
        ];
        let gx = ((w + tile_w - 1) / tile_w) as u32;
        let gy = ((h + tile_h - 1) / tile_h) as u32;
        let gz = self.shape.n as u32;
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            (gx, gy, gz),
            (256, 1, 1),
            0,
            &mut params,
        )?;
        Ok(())
    }

    pub(super) fn launch(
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn conv(
        &mut self,
        out: CUdeviceptr,
        input: CUdeviceptr,
        h: i32,
        w: i32,
        filter: Filter,
        kind: PlanKind,
        bias: CUdeviceptr,
    ) -> Result<()> {
        let key = Self::shape_key(h, w, filter.cin, filter.cout, kind)?;
        let weight_ptr = self.weights + (filter.weight as u64);
        let run_bias = if kind.is_fused() { bias } else { 0 };
        let scratch_ptr = self.scratch.as_ptr();
        let binding = [out, input, weight_ptr, run_bias];
        let cudnn = self.cudnn_raw();
        let variant = match self.variants.entry(binding) {
            Entry::Occupied(slot) => slot.into_mut(),
            Entry::Vacant(slot) => {
                slot.insert(bind_conv_variant(input, weight_ptr, out, scratch_ptr, run_bias)?)
            }
        };
        cudnn_backend_execute(cudnn, &self.plans[&key].plan, variant)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_strided_nhwc(
        &self,
        stream: CUstream,
        dst: CUdeviceptr,
        dst_stride: i32,
        dst_offset: i32,
        src: CUdeviceptr,
        src_stride: i32,
        src_offset: i32,
        copy_ch: i32,
        pixels: i32,
    ) -> Result<()> {
        let mut d = dst;
        let mut ds = dst_stride;
        let mut doff = dst_offset;
        let mut s = src;
        let mut ss = src_stride;
        let mut soff = src_offset;
        let mut ch = copy_ch;
        let mut pix = pixels;
        let count = pixels * (copy_ch >> 3);
        let mut params: [*mut c_void; 8] = [
            (&mut d as *mut u64).cast(),
            (&mut ds as *mut i32).cast(),
            (&mut doff as *mut i32).cast(),
            (&mut s as *mut u64).cast(),
            (&mut ss as *mut i32).cast(),
            (&mut soff as *mut i32).cast(),
            (&mut ch as *mut i32).cast(),
            (&mut pix as *mut i32).cast(),
        ];
        self.launch(stream, KernelFn::CopyStridedNhwc, count, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn bias_leakyrelu_nhwc(
        &self,
        stream: CUstream,
        dst: CUdeviceptr,
        src: CUdeviceptr,
        bias: CUdeviceptr,
        dst_stride: i32,
        dst_offset: i32,
        src_stride: i32,
        channels: i32,
        pixels: i32,
    ) -> Result<()> {
        let mut d = dst;
        let mut s = src;
        let mut b = bias;
        let mut ds = dst_stride;
        let mut doff = dst_offset;
        let mut ss = src_stride;
        let mut ch = channels;
        let mut pix = pixels;
        let count = pixels * (channels >> 3);
        let mut params: [*mut c_void; 8] = [
            (&mut d as *mut u64).cast(),
            (&mut s as *mut u64).cast(),
            (&mut b as *mut u64).cast(),
            (&mut ds as *mut i32).cast(),
            (&mut doff as *mut i32).cast(),
            (&mut ss as *mut i32).cast(),
            (&mut ch as *mut i32).cast(),
            (&mut pix as *mut i32).cast(),
        ];
        self.launch(stream, KernelFn::BiasLeakyReluNhwc, count, &mut params)
    }

    fn fused_bias_ptr(&self, filter: Filter) -> CUdeviceptr {
        self.weights
            + if self.fp16 {
                filter.bias_half as u64
            } else {
                filter.bias as u64
            }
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
        let n = self.shape.n;
        let h = self.shape.h;
        let w = self.shape.w;
        let hb = self.shape.hb;
        let wb = self.shape.wb;
        let pb = self.shape.body_pixels_i32();
        let sf = self.arch.shuffle_factor;
        let nf = self.arch.num_filters;
        let gc = self.arch.growth_channels;
        let s_cat = self.arch.cat_channels() as i32;
        let in_lanes = lanes_i32(self.arch.in_nc_internal() as i32);

        // 1. Pack + optional pixel_unshuffle into rgb_buf [N, hb, wb, in_lanes]
        {
            let mut dst = self.rgb_buf;
            let mut inp = input;
            let mut n_arg = n;
            let mut h_arg = h;
            let mut w_arg = w;
            let mut hb_arg = hb;
            let mut wb_arg = wb;
            let mut sf_arg = sf;
            let mut il_arg = in_lanes;
            let count = pb * in_lanes;
            let mut params: [*mut c_void; 9] = [
                (&mut dst as *mut u64).cast(),
                (&mut inp as *mut u64).cast(),
                (&mut n_arg as *mut i32).cast(),
                (&mut h_arg as *mut i32).cast(),
                (&mut w_arg as *mut i32).cast(),
                (&mut hb_arg as *mut i32).cast(),
                (&mut wb_arg as *mut i32).cast(),
                (&mut sf_arg as *mut i32).cast(),
                (&mut il_arg as *mut i32).cast(),
            ];
            self.launch(
                stream,
                if self.fp16 {
                    KernelFn::PackUnshuffleNhwcF16
                } else {
                    KernelFn::PackUnshuffleNhwcF32
                },
                count,
                &mut params,
            )?;
        }

        // 2. conv_first -> fea_buf, add bias
        let stem = self.device_model.conv_first;
        self.conv(self.fea_buf, self.rgb_buf, hb, wb, stem, PlanKind::Unfused, 0)?;
        {
            let mut buf = self.fea_buf;
            let mut b = self.weights + stem.bias as u64;
            let mut ch = nf;
            self.elementwise(
                stream,
                KernelFn::AddBiasNhwc,
                (pb * nf) >> 3,
                &mut [(&mut buf as *mut u64).cast(), (&mut b as *mut u64).cast(), (&mut ch as *mut i32).cast()],
            )?;
        }

        // 3. Copy fea_buf -> rrdb_buf and fea_buf -> cat_buf[0..nf]
        self.copy_strided_nhwc(stream, self.rrdb_buf, nf, 0, self.fea_buf, nf, 0, nf, pb)?;
        self.copy_strided_nhwc(stream, self.cat_buf, s_cat, 0, self.fea_buf, nf, 0, nf, pb)?;

        // 4-8. Trunk, upsample, and HR tail
        let num_blocks = self.device_model.blocks.len();
        let cb = self.device_model.conv_body;
        let hr0 = self.device_model.hr_conv0;
        let hr1 = self.device_model.hr_conv1;
        let fast_tail = self.use_fast_tail();
        let body_out = if fast_tail { self.fea_buf } else { self.tail_a };
        let mut cur_h = hb;
        let mut cur_w = wb;
        let tail_src = if self.use_winograd() {
            for b_idx in 0..num_blocks {
                let rrdb = self.device_model.blocks[b_idx];
                for (rdb_idx, &rdb) in rrdb.rdbs.iter().enumerate() {
                    for (i, &c) in rdb.convs.iter().enumerate().take(4) {
                        let dst_off_elem = (i as i32) * gc + nf;
                        self.launch_winograd(
                            stream,
                            KernelFn::WinogradF2x2Leaky32,
                            8,
                            16,
                            self.cat_buf,
                            self.cat_buf,
                            c,
                            0,
                            hb,
                            wb,
                            s_cat,
                            s_cat,
                            dst_off_elem,
                            0,
                        )?;
                    }
                    let c5 = rdb.convs[4];
                    if rdb_idx < 2 {
                        self.launch_winograd(
                            stream,
                            KernelFn::WinogradF2x2RdbRes64,
                            8,
                            16,
                            0,
                            self.cat_buf,
                            c5,
                            self.cat_buf,
                            hb,
                            wb,
                            s_cat,
                            s_cat,
                            0,
                            s_cat,
                        )?;
                    } else {
                        let cdst = if b_idx + 1 < num_blocks {
                            self.cat_buf
                        } else {
                            0
                        };
                        self.launch_winograd(
                            stream,
                            KernelFn::WinogradF2x2RrdbRes64,
                            8,
                            16,
                            cdst,
                            self.cat_buf,
                            c5,
                            self.rrdb_buf,
                            hb,
                            wb,
                            s_cat,
                            s_cat,
                            0,
                            nf,
                        )?;
                    }
                }
            }

            self.launch_winograd(
                stream,
                KernelFn::WinogradF2x2Body64,
                8,
                16,
                self.tail_a,
                self.rrdb_buf,
                cb,
                self.fea_buf,
                hb,
                wb,
                nf,
                nf,
                0,
                nf,
            )?;

            let mut cur_ptr = self.tail_a;
            let mut other_ptr = self.tail_b;
            for up in self.device_model.upconvs.clone() {
                cur_h *= 2;
                cur_w *= 2;
                self.launch_winograd(
                    stream,
                    KernelFn::WinogradF2x2Upconv64,
                    8,
                    16,
                    other_ptr,
                    cur_ptr,
                    up,
                    0,
                    cur_h,
                    cur_w,
                    nf,
                    nf,
                    0,
                    0,
                )?;
                std::mem::swap(&mut cur_ptr, &mut other_ptr);
            }

            self.launch_winograd(
                stream,
                KernelFn::WinogradF2x2Leaky64,
                8,
                16,
                other_ptr,
                cur_ptr,
                hr0,
                0,
                cur_h,
                cur_w,
                nf,
                nf,
                0,
                0,
            )?;
            std::mem::swap(&mut cur_ptr, &mut other_ptr);

            self.conv(
                other_ptr,
                cur_ptr,
                cur_h,
                cur_w,
                hr1,
                PlanKind::Unfused,
                0,
            )?;
            other_ptr
        } else {
            let mut cat_cur = self.cat_buf;
            let mut cat_alt = self.tmp_gc_buf;
            let direct_c5 = self.use_direct_c5();
            let c5_half = self.direct_c5_opt == 2;
            for b_idx in 0..num_blocks {
                let rrdb = self.device_model.blocks[b_idx];
                for (rdb_idx, &rdb) in rrdb.rdbs.iter().enumerate() {
                    if self.use_direct_rdb() {
                        let half_acc = self.direct_rdb_opt == 2;
                        for (i, &c) in rdb.convs.iter().enumerate().take(4) {
                            let dst_off_elem = (i as i32) * gc + nf;
                            self.launch_direct_rdb_conv(
                                stream,
                                cat_cur,
                                c,
                                hb,
                                wb,
                                s_cat,
                                dst_off_elem,
                                half_acc,
                            )?;
                        }
                    } else {
                        for (i, &c) in rdb.convs.iter().enumerate().take(4) {
                            let cin = nf + (i as i32) * gc;
                            let dst_off_elem = (i as i32) * gc + nf;
                            let dst_off_bytes = (dst_off_elem as u64) * 2;
                            let bias_fused = self.fused_bias_ptr(c);
                            let bias_f32 = self.weights + c.bias as u64;
                            match self.rdb_path {
                            RdbPath::StridedXyFused => {
                                self.conv(
                                    self.cat_buf + dst_off_bytes,
                                    self.cat_buf,
                                    hb,
                                    wb,
                                    c,
                                    PlanKind::StridedXyLeaky,
                                    bias_fused,
                                )?;
                            }
                            RdbPath::StridedXFused => {
                                self.conv(
                                    self.tmp_gc_buf,
                                    self.cat_buf,
                                    hb,
                                    wb,
                                    c,
                                    PlanKind::StridedXLeaky,
                                    bias_fused,
                                )?;
                                self.copy_strided_nhwc(
                                    stream,
                                    self.cat_buf,
                                    s_cat,
                                    dst_off_elem,
                                    self.tmp_gc_buf,
                                    gc,
                                    0,
                                    gc,
                                    pb,
                                )?;
                            }
                            RdbPath::StridedXUnfused => {
                                self.conv(
                                    self.tmp_gc_buf,
                                    self.cat_buf,
                                    hb,
                                    wb,
                                    c,
                                    PlanKind::StridedXUnfused,
                                    0,
                                )?;
                                self.bias_leakyrelu_nhwc(
                                    stream,
                                    self.cat_buf,
                                    self.tmp_gc_buf,
                                    bias_f32,
                                    s_cat,
                                    dst_off_elem,
                                    gc,
                                    gc,
                                    pb,
                                )?;
                            }
                            RdbPath::PackedFused => {
                                self.copy_strided_nhwc(
                                    stream,
                                    self.packed_in_buf,
                                    cin,
                                    0,
                                    self.cat_buf,
                                    s_cat,
                                    0,
                                    cin,
                                    pb,
                                )?;
                                self.conv(
                                    self.tmp_gc_buf,
                                    self.packed_in_buf,
                                    hb,
                                    wb,
                                    c,
                                    PlanKind::FusedLeaky,
                                    bias_fused,
                                )?;
                                self.copy_strided_nhwc(
                                    stream,
                                    self.cat_buf,
                                    s_cat,
                                    dst_off_elem,
                                    self.tmp_gc_buf,
                                    gc,
                                    0,
                                    gc,
                                    pb,
                                )?;
                            }
                            RdbPath::PackedUnfused => {
                                self.copy_strided_nhwc(
                                    stream,
                                    self.packed_in_buf,
                                    cin,
                                    0,
                                    self.cat_buf,
                                    s_cat,
                                    0,
                                    cin,
                                    pb,
                                )?;
                                self.conv(
                                    self.tmp_gc_buf,
                                    self.packed_in_buf,
                                    hb,
                                    wb,
                                    c,
                                    PlanKind::Unfused,
                                    0,
                                )?;
                                self.bias_leakyrelu_nhwc(
                                    stream,
                                    self.cat_buf,
                                    self.tmp_gc_buf,
                                    bias_f32,
                                    s_cat,
                                    dst_off_elem,
                                    gc,
                                    gc,
                                    pb,
                                )?;
                            }
                        }
                        }
                    }
                    let c5 = rdb.convs[4];
                    if direct_c5 {
                        if rdb_idx < 2 {
                            self.launch_conv64_res(
                                stream,
                                cat_cur,
                                cat_cur,
                                cat_alt,
                                0,
                                c5,
                                hb,
                                wb,
                                s_cat,
                                s_cat,
                                s_cat,
                                0.2,
                                c5_half,
                            )?;
                        } else {
                            let cdst = if b_idx + 1 < num_blocks { cat_alt } else { 0 };
                            self.launch_conv64_res(
                                stream,
                                cat_cur,
                                cat_cur,
                                cdst,
                                self.rrdb_buf,
                                c5,
                                hb,
                                wb,
                                s_cat,
                                s_cat,
                                s_cat,
                                0.2,
                                c5_half,
                            )?;
                        }
                        std::mem::swap(&mut cat_cur, &mut cat_alt);
                    } else {
                        self.conv(
                            self.conv5_buf,
                            cat_cur,
                            hb,
                            wb,
                            c5,
                            PlanKind::Unfused,
                            0,
                        )?;
                        let mut c5_bias = self.weights + c5.bias as u64;
                        if rdb_idx < 2 {
                            let mut rx = cat_cur;
                            let mut rs = s_cat;
                            let mut cdst = 0u64;
                            let mut cs = s_cat;
                            let mut c5o = self.conv5_buf;
                            let mut nf_arg = nf;
                            let mut pix = pb;
                            let mut params: [*mut c_void; 8] = [
                                (&mut rx as *mut u64).cast(),
                                (&mut rs as *mut i32).cast(),
                                (&mut cdst as *mut u64).cast(),
                                (&mut cs as *mut i32).cast(),
                                (&mut c5o as *mut u64).cast(),
                                (&mut c5_bias as *mut u64).cast(),
                                (&mut nf_arg as *mut i32).cast(),
                                (&mut pix as *mut i32).cast(),
                            ];
                            self.launch(
                                stream,
                                KernelFn::RdbResidualNhwc,
                                (pb * nf) >> 3,
                                &mut params,
                            )?;
                        } else {
                            let mut rr = self.rrdb_buf;
                            let mut cdst = if b_idx + 1 < num_blocks {
                                cat_cur
                            } else {
                                0
                            };
                            let mut cs = s_cat;
                            let mut rx = cat_cur;
                            let mut rs = s_cat;
                            let mut c5o = self.conv5_buf;
                            let mut nf_arg = nf;
                            let mut pix = pb;
                            let mut params: [*mut c_void; 9] = [
                                (&mut rr as *mut u64).cast(),
                                (&mut cdst as *mut u64).cast(),
                                (&mut cs as *mut i32).cast(),
                                (&mut rx as *mut u64).cast(),
                                (&mut rs as *mut i32).cast(),
                                (&mut c5o as *mut u64).cast(),
                                (&mut c5_bias as *mut u64).cast(),
                                (&mut nf_arg as *mut i32).cast(),
                                (&mut pix as *mut i32).cast(),
                            ];
                            self.launch(
                                stream,
                                KernelFn::RrdbResidualNhwc,
                                (pb * nf) >> 3,
                                &mut params,
                            )?;
                        }
                    }
                }
            }

            // 5. conv_body + shortcut -> body_out
            if direct_c5 {
                self.launch_conv64_res(
                    stream,
                    self.rrdb_buf,
                    self.fea_buf,
                    body_out,
                    0,
                    cb,
                    hb,
                    wb,
                    nf,
                    nf,
                    nf,
                    1.0,
                    c5_half,
                )?;
            } else {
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
                    let mut dst = body_out;
                    let mut fea = self.fea_buf;
                    let mut cbo = self.conv5_buf;
                    let mut cbb = self.weights + cb.bias as u64;
                    let mut nf_arg = nf;
                    let mut pix = pb;
                    let mut params: [*mut c_void; 6] = [
                        (&mut dst as *mut u64).cast(),
                        (&mut fea as *mut u64).cast(),
                        (&mut cbo as *mut u64).cast(),
                        (&mut cbb as *mut u64).cast(),
                        (&mut nf_arg as *mut i32).cast(),
                        (&mut pix as *mut i32).cast(),
                    ];
                    self.launch(stream, KernelFn::BodyShortcutNhwc, (pb * nf) >> 3, &mut params)?;
                }
            }

            if fast_tail {
                return self.forward_tail_strips(output, stream);
            }

            // 6. Upsample stages
            let upconvs = self.device_model.upconvs.clone();
            let mut cur_ptr = self.tail_a;
            let mut other_ptr = self.tail_b;
            for (stage, up) in upconvs.into_iter().enumerate() {
                {
                    let mut dst = self.tail_b;
                    let mut src = self.tail_a;
                    let mut n_arg = n;
                    let mut ch_arg = cur_h;
                    let mut cw_arg = cur_w;
                    let mut nf_arg = nf;
                    let count = n * cur_h * cur_w * (nf >> 3);
                    let mut params: [*mut c_void; 6] = [
                        (&mut dst as *mut u64).cast(),
                        (&mut src as *mut u64).cast(),
                        (&mut n_arg as *mut i32).cast(),
                        (&mut ch_arg as *mut i32).cast(),
                        (&mut cw_arg as *mut i32).cast(),
                        (&mut nf_arg as *mut i32).cast(),
                    ];
                    self.launch(stream, KernelFn::Nearest2xNhwc, count, &mut params)?;
                }
                cur_h *= 2;
                cur_w *= 2;
                if self.tail_fused[stage] {
                    self.conv(
                        self.tail_a,
                        self.tail_b,
                        cur_h,
                        cur_w,
                        up,
                        PlanKind::FusedLeaky,
                        self.fused_bias_ptr(up),
                    )?;
                } else {
                    self.conv(
                        self.tail_a,
                        self.tail_b,
                        cur_h,
                        cur_w,
                        up,
                        PlanKind::Unfused,
                        0,
                    )?;
                    self.bias_leakyrelu_nhwc(
                        stream,
                        self.tail_a,
                        self.tail_a,
                        self.weights + up.bias as u64,
                        nf,
                        0,
                        nf,
                        nf,
                        n * cur_h * cur_w,
                    )?;
                }
            }

            // 7. hr_conv0
            let hr0_idx = self.arch.upsample_stages;
            if self.tail_fused[hr0_idx] {
                self.conv(
                    other_ptr,
                    cur_ptr,
                    cur_h,
                    cur_w,
                    hr0,
                    PlanKind::FusedLeaky,
                    self.fused_bias_ptr(hr0),
                )?;
            } else {
                self.conv(
                    other_ptr,
                    cur_ptr,
                    cur_h,
                    cur_w,
                    hr0,
                    PlanKind::Unfused,
                    0,
                )?;
                self.bias_leakyrelu_nhwc(
                    stream,
                    other_ptr,
                    other_ptr,
                    self.weights + hr0.bias as u64,
                    nf,
                    0,
                    nf,
                    nf,
                    n * cur_h * cur_w,
                )?;
            }
            std::mem::swap(&mut cur_ptr, &mut other_ptr);

            self.conv(
                other_ptr,
                cur_ptr,
                cur_h,
                cur_w,
                hr1,
                PlanKind::Unfused,
                0,
            )?;
            other_ptr
        };

        // 9. Unpack + bias + crop -> NCHW RGB output
        {
            let mut out = output;
            let mut src = tail_src;
            let mut b = self.weights + hr1.bias as u64;
            let mut n_arg = n;
            let mut oh_arg = h * self.arch.scale;
            let mut ow_arg = w * self.arch.scale;
            let mut fh_arg = cur_h;
            let mut fw_arg = cur_w;
            let mut lanes_arg = RGB_OUT_LANES_I32;
            let count = n * oh_arg * ow_arg;
            let mut params: [*mut c_void; 9] = [
                (&mut out as *mut u64).cast(),
                (&mut src as *mut u64).cast(),
                (&mut b as *mut u64).cast(),
                (&mut n_arg as *mut i32).cast(),
                (&mut oh_arg as *mut i32).cast(),
                (&mut ow_arg as *mut i32).cast(),
                (&mut fh_arg as *mut i32).cast(),
                (&mut fw_arg as *mut i32).cast(),
                (&mut lanes_arg as *mut i32).cast(),
            ];
            self.launch(
                stream,
                if self.fp16 {
                    KernelFn::UnpackRgbNhwcF16
                } else {
                    KernelFn::UnpackRgbNhwcF32
                },
                count,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Upsampling and HR convolutions over short strips of the body output in `fea_buf`, so the
    /// full-resolution features never exist at once. Strips overlap by their halo.
    fn forward_tail_strips(&mut self, output: CUdeviceptr, stream: CUstream) -> Result<()> {
        let scale = self.arch.internal_scale();
        let (hb, wb, window) = (self.shape.hb, self.shape.wb, self.tail_window);
        let out_h = self.shape.h * self.arch.scale;
        let out_w = self.shape.w * self.arch.scale;
        let out_elem = if self.fp16 { 2 } else { 4 };
        let body_row = (wb * self.arch.num_filters) as u64 * 2;
        let upconvs = self.device_model.upconvs.clone();
        let hr0 = self.device_model.hr_conv0;
        let hr1 = self.device_model.hr_conv1;
        let fused = self.tail_fused[self.arch.upsample_stages];
        for batch in 0..self.shape.n {
            for strip in tail_strips(hb, window) {
                let mut src = self.fea_buf + (batch * hb + strip.start) as u64 * body_row;
                let (mut dst, mut spare) = (self.tail_a, self.tail_b);
                let (mut h, mut w) = (window, wb);
                for &up in &upconvs {
                    self.launch_upconv_nearest2x(stream, dst, src, up, h, w)?;
                    (src, dst, spare) = (dst, spare, dst);
                    h *= 2;
                    w *= 2;
                }
                if fused {
                    let bias = self.fused_bias_ptr(hr0);
                    self.conv(dst, src, h, w, hr0, PlanKind::StripLeaky, bias)?;
                } else {
                    self.conv(dst, src, h, w, hr0, PlanKind::StripUnfused, 0)?;
                    let nf = self.arch.num_filters;
                    let bias = self.weights + hr0.bias as u64;
                    self.bias_leakyrelu_nhwc(stream, dst, dst, bias, nf, 0, nf, nf, h * w)?;
                }
                // Reflection padding can leave the last body rows outside the output.
                let from = strip.from * scale;
                let rows = (strip.to * scale).min(out_h) - from;
                if rows > 0 {
                    let first = (i64::from(batch) * 3 * i64::from(out_h) + i64::from(from))
                        * i64::from(out_w);
                    self.launch_hr1_unpack(
                        stream,
                        output + first as u64 * out_elem,
                        dst,
                        hr1,
                        (strip.from - strip.start) * scale,
                        rows,
                        out_h,
                        out_w,
                        h,
                        w,
                    )?;
                }
            }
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
            let in_bytes = self.shape.rgb_in_bytes(self.fp16);
            let out_bytes = self.shape.rgb_out_bytes(self.arch.scale, self.fp16);
            if input != self.stage_in.as_ptr() {
                memcpy_d_to_d_async(self.stage_in.as_ptr(), input, in_bytes, target)?;
            }
            exec.launch(target)?;
            if output != self.stage_out.as_ptr() {
                memcpy_d_to_d_async(output, self.stage_out.as_ptr(), out_bytes, target)?;
            }
            return Ok(());
        }
        self.bind_stream(target)?;
        self.forward(input, output, target)
    }
}
