//! FP32 forward pass using cuDNN legacy convolutions and cuFFT.

use super::network::{Filter, Fourier, Norm};
use super::{
    BAND, BAND_I32, BLOCKS, CHANNELS, CHANNELS_I32, FOURIER, FOURIER_I32, Gfisrv2Session, HIDDEN,
    HIDDEN_I32, KernelFn, SCALE, conv_channels,
};
use crate::error::Result;
use crate::kernels::ConvDims;
use pemulih_gambar_cuda::memcpy_d_to_d_async;
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};

/// Channel count, pixel count and output channel stride of one RMS norm launch.
#[derive(Clone, Copy)]
struct RmsLayout {
    channels: i32,
    pixels: i32,
    out_stride: i32,
}

impl Gfisrv2Session {
    const fn channel_offset_fp32(&self, base: CUdeviceptr, channel: usize) -> CUdeviceptr {
        base + (channel * self.shape.pixels() * 4) as u64
    }

    fn conv_fp32(
        &self,
        stream: CUstream,
        out: CUdeviceptr,
        input: CUdeviceptr,
        dims: ConvDims,
        k: i32,
        filter: Filter,
    ) -> Result<()> {
        let ConvDims { h, w, .. } = dims;
        let (cin, cout) = conv_channels(dims)?;

        let plan = &self.legacy_plans[&[h, w, cin, cout, k]];
        plan.forward(
            self.cudnn_raw(),
            input,
            self.weights + (filter.weight as u64),
            self.cudnn_scratch.as_ptr(),
            self.cudnn_scratch.len(),
            out,
        )?;
        let mut out_ptr = out;
        let mut bias_ptr = self.weights + (filter.bias as u64);
        let mut c_arg = cout;
        let mut hw_arg = h * w;
        self.launch(
            stream,
            KernelFn::Bias,
            self.shape.n * h * w * cout,
            &mut [
                (&mut out_ptr as *mut u64).cast(),
                (&mut bias_ptr as *mut u64).cast(),
                (&mut c_arg as *mut i32).cast(),
                (&mut hw_arg as *mut i32).cast(),
            ],
        )?;
        Ok(())
    }

    fn rms_fp32(
        &self,
        stream: CUstream,
        mut out: CUdeviceptr,
        mut input: CUdeviceptr,
        params: Norm,
        layout: RmsLayout,
    ) -> Result<()> {
        let RmsLayout {
            channels: c,
            pixels,
            out_stride,
        } = layout;

        let mut s_ptr = self.weights + (params.scale as u64);
        let mut o_ptr = self.weights + (params.offset as u64);
        let mut c1 = c;
        let mut c2 = c;
        let mut os = out_stride;
        let mut px = pixels;
        let mut factor = (1.0f64 / f64::from(c).sqrt()) as f32;
        self.launch(
            stream,
            KernelFn::Rms,
            self.shape.n * pixels,
            &mut [
                (&mut out as *mut u64).cast(),
                (&mut input as *mut u64).cast(),
                (&mut s_ptr as *mut u64).cast(),
                (&mut o_ptr as *mut u64).cast(),
                (&mut c1 as *mut i32).cast(),
                (&mut c2 as *mut i32).cast(),
                (&mut os as *mut i32).cast(),
                (&mut px as *mut i32).cast(),
                (&mut factor as *mut f32).cast(),
            ],
        )?;
        Ok(())
    }

    fn fourier_unit_fp32(
        &self,
        stream: CUstream,
        params: Fourier,
        input: CUdeviceptr,
        output: CUdeviceptr,
    ) -> Result<()> {
        let pixels = self.shape.pixels_i32();
        let spatial = self.shape.n * FOURIER_I32 * pixels;
        let frequency = self.shape.n * FOURIER_I32 * self.bins;
        let spectral_channels = 2 * FOURIER_I32;
        let width = self.shape.w / 2 + 1;

        {
            let mut g_ptr = self.gated.as_ptr();
            let mut in_ptr = input;
            let mut ch = FOURIER_I32;
            let mut stride = 2 * HIDDEN_I32;
            let mut px = pixels;
            self.launch(
                stream,
                KernelFn::CopyChannels,
                spatial,
                &mut [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut in_ptr as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut stride as *mut i32).cast(),
                    (&mut px as *mut i32).cast(),
                ],
            )?;
        }
        let fft = self.fft.as_ref().expect("cuFFT initialized");
        fft.r2c_plan
            .exec_r2c(self.gated.as_ptr(), self.spectrum.as_ptr())?;
        {
            let mut fa = self.freq_a_ptr;
            let mut sp = self.spectrum.as_ptr();
            let mut ch = FOURIER_I32;
            let mut b_arg = self.bins;
            let mut fs = self.fft_scale;
            self.launch(
                stream,
                KernelFn::Pack,
                frequency,
                &mut [
                    (&mut fa as *mut u64).cast(),
                    (&mut sp as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut fs as *mut f32).cast(),
                ],
            )?;
        }
        self.rms_fp32(
            stream,
            self.freq_b_ptr,
            self.freq_a_ptr,
            params.pre,
            RmsLayout {
                channels: spectral_channels,
                pixels: self.bins,
                out_stride: spectral_channels,
            },
        )?;
        {
            let mut fa = self.freq_a_ptr;
            let mut fb = self.freq_b_ptr;
            let mut pw = self.weights + (params.position.weight as u64);
            let mut pb = self.weights + (params.position.bias as u64);
            let mut sc1 = spectral_channels;
            let mut sc2 = spectral_channels;
            let mut sc3 = spectral_channels;
            let mut h_arg = self.shape.h;
            let mut w_arg = width;
            let mut kh = 3i32;
            let mut kw = 3i32;
            let mut res = 1i32;
            self.launch(
                stream,
                KernelFn::Depthwise,
                frequency * 2,
                &mut [
                    (&mut fa as *mut u64).cast(),
                    (&mut fb as *mut u64).cast(),
                    (&mut pw as *mut u64).cast(),
                    (&mut pb as *mut u64).cast(),
                    (&mut sc1 as *mut i32).cast(),
                    (&mut sc2 as *mut i32).cast(),
                    (&mut sc3 as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                    (&mut kh as *mut i32).cast(),
                    (&mut kw as *mut i32).cast(),
                    (&mut res as *mut i32).cast(),
                ],
            )?;
        }
        self.conv_fp32(
            stream,
            self.freq_b_ptr,
            self.freq_a_ptr,
            ConvDims {
                h: self.shape.h,
                w: width,
                cin: 2 * FOURIER,
                cout: 2 * FOURIER,
            },
            1,
            params.project,
        )?;
        {
            let mut sp = self.spectrum.as_ptr();
            let mut fb = self.freq_b_ptr;
            let mut b_arg = self.bins;
            self.launch(
                stream,
                KernelFn::Unpack,
                frequency,
                &mut [
                    (&mut sp as *mut u64).cast(),
                    (&mut fb as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ],
            )?;
        }
        fft.c2r_plan
            .exec_c2r(self.spectrum.as_ptr(), self.gated.as_ptr())?;
        {
            let mut g_ptr = self.gated.as_ptr();
            let mut fs = self.fft_scale;
            self.launch(
                stream,
                KernelFn::ScaleFft,
                spatial,
                &mut [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut fs as *mut f32).cast(),
                ],
            )?;
        }
        self.rms_fp32(
            stream,
            output,
            self.gated.as_ptr(),
            params.post,
            RmsLayout {
                channels: FOURIER_I32,
                pixels,
                out_stride: CHANNELS_I32,
            },
        )?;
        Ok(())
    }

    pub(super) fn forward_fp32(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        let pixels = self.shape.pixels_i32();
        let area = self.shape.area_i32();
        let h = self.shape.h;
        let w = self.shape.w;
        let init_ptr = self.initial.as_ptr();
        let state_ptr = self.state.as_ptr();
        let norm_ptr = self.norm.as_ptr();
        let proj_ptr = self.projected.as_ptr();
        let gated_ptr = self.gated.as_ptr();

        self.conv_fp32(
            stream,
            init_ptr,
            input,
            ConvDims {
                h,
                w,
                cin: 3,
                cout: CHANNELS,
            },
            3,
            self.model.first,
        )?;
        memcpy_d_to_d_async(
            state_ptr,
            init_ptr,
            self.shape.batch() * self.shape.pixels() * CHANNELS * 4,
            stream,
        )?;

        for i in 0..BLOCKS {
            let block = self.model.body[i];
            self.rms_fp32(
                stream,
                norm_ptr,
                state_ptr,
                block.norm,
                RmsLayout {
                    channels: CHANNELS_I32,
                    pixels,
                    out_stride: CHANNELS_I32,
                },
            )?;
            self.conv_fp32(
                stream,
                proj_ptr,
                norm_ptr,
                ConvDims {
                    h,
                    w,
                    cin: CHANNELS,
                    cout: 2 * HIDDEN,
                },
                3,
                block.expand,
            )?;
            let mut offset = 0usize;
            for slot in 0..4 {
                let kind = (slot + i) % 4;
                let in_off = self.channel_offset_fp32(proj_ptr, 2 * HIDDEN - CHANNELS + offset);
                let out_off = self.channel_offset_fp32(norm_ptr, offset);
                if kind == 0 {
                    self.fourier_unit_fp32(stream, block.fft, in_off, out_off)?;
                    offset += FOURIER;
                } else {
                    let filter = block.bands[kind - 1];
                    let mut out_ptr = out_off;
                    let mut in_ptr = in_off;
                    let mut fw = self.weights + (filter.weight as u64);
                    let mut fb = self.weights + (filter.bias as u64);
                    let mut b1 = BAND_I32;
                    let mut s_in = 2 * HIDDEN_I32;
                    let mut s_out = CHANNELS_I32;
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut kh = if kind == 1 {
                        3
                    } else if kind == 2 {
                        1
                    } else {
                        11
                    };
                    let mut kw = if kind == 1 {
                        3
                    } else if kind == 2 {
                        11
                    } else {
                        1
                    };
                    let mut res = 0i32;
                    self.launch(
                        stream,
                        KernelFn::Depthwise,
                        area * BAND_I32,
                        &mut [
                            (&mut out_ptr as *mut u64).cast(),
                            (&mut in_ptr as *mut u64).cast(),
                            (&mut fw as *mut u64).cast(),
                            (&mut fb as *mut u64).cast(),
                            (&mut b1 as *mut i32).cast(),
                            (&mut s_in as *mut i32).cast(),
                            (&mut s_out as *mut i32).cast(),
                            (&mut h_arg as *mut i32).cast(),
                            (&mut w_arg as *mut i32).cast(),
                            (&mut kh as *mut i32).cast(),
                            (&mut kw as *mut i32).cast(),
                            (&mut res as *mut i32).cast(),
                        ],
                    )?;
                    offset += BAND;
                }
            }
            {
                let mut g = gated_ptr;
                let mut p = proj_ptr;
                let mut n = norm_ptr;
                let mut h_ch = HIDDEN_I32;
                let mut ch = CHANNELS_I32;
                let mut px = pixels;
                self.launch(
                    stream,
                    KernelFn::Gate,
                    area * HIDDEN_I32,
                    &mut [
                        (&mut g as *mut u64).cast(),
                        (&mut p as *mut u64).cast(),
                        (&mut n as *mut u64).cast(),
                        (&mut h_ch as *mut i32).cast(),
                        (&mut ch as *mut i32).cast(),
                        (&mut px as *mut i32).cast(),
                    ],
                )?;
            }
            self.conv_fp32(
                stream,
                proj_ptr,
                gated_ptr,
                ConvDims {
                    h,
                    w,
                    cin: HIDDEN,
                    cout: CHANNELS,
                },
                3,
                block.project,
            )?;
            {
                let mut st = state_ptr;
                let mut pr = proj_ptr;
                let mut ga = self.weights + (block.gamma as u64);
                let mut ch = CHANNELS_I32;
                let mut px = pixels;
                self.launch(
                    stream,
                    KernelFn::Residual,
                    area * CHANNELS_I32,
                    &mut [
                        (&mut st as *mut u64).cast(),
                        (&mut pr as *mut u64).cast(),
                        (&mut ga as *mut u64).cast(),
                        (&mut ch as *mut i32).cast(),
                        (&mut px as *mut i32).cast(),
                    ],
                )?;
            }
        }

        self.conv_fp32(
            stream,
            proj_ptr,
            state_ptr,
            ConvDims {
                h,
                w,
                cin: CHANNELS,
                cout: 2 * CHANNELS,
            },
            3,
            self.model.tail_expand,
        )?;
        {
            let mut p = proj_ptr;
            self.launch(
                stream,
                KernelFn::Silu,
                area * 2 * CHANNELS_I32,
                &mut [(&mut p as *mut u64).cast()],
            )?;
        }
        self.conv_fp32(
            stream,
            norm_ptr,
            proj_ptr,
            ConvDims {
                h,
                w,
                cin: 2 * CHANNELS,
                cout: CHANNELS,
            },
            3,
            self.model.tail_project,
        )?;
        {
            let mut st = state_ptr;
            let mut n = norm_ptr;
            let mut ini = init_ptr;
            self.launch(
                stream,
                KernelFn::Add,
                area * CHANNELS_I32,
                &mut [
                    (&mut st as *mut u64).cast(),
                    (&mut n as *mut u64).cast(),
                    (&mut ini as *mut u64).cast(),
                ],
            )?;
        }
        self.conv_fp32(
            stream,
            proj_ptr,
            state_ptr,
            ConvDims {
                h,
                w,
                cin: CHANNELS,
                cout: 3 * (SCALE as usize) * (SCALE as usize),
            },
            3,
            self.model.last,
        )?;
        let mut out_ptr = output;
        let mut p = proj_ptr;
        let mut h_arg = h;
        let mut w_arg = w;
        self.launch(
            stream,
            KernelFn::Shuffle,
            area * 3 * SCALE * SCALE,
            &mut [
                (&mut out_ptr as *mut u64).cast(),
                (&mut p as *mut u64).cast(),
                (&mut h_arg as *mut i32).cast(),
                (&mut w_arg as *mut i32).cast(),
            ],
        )?;
        Ok(())
    }
}
