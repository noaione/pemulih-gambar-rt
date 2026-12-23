//! Forward passes: cuDNN convolutions for FP32, fused Tensor Core kernels otherwise.

use std::ffi::c_void;

use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::{
    bind_conv_variant, cudnn_backend_execute, cudnn_set_stream, launch_kernel, memcpy_d_to_d_async,
};

use super::memory::Buffer;
use super::network::Filter;
use super::{CONFIGURATION, FEATURES, SCALE, SmosrSession};
use crate::error::{InferError, Result, narrow};

#[derive(Clone, Copy)]
pub(super) enum KernelFn {
    PackFull = 0,
    SiluFull = 1,
    GateFull = 2,
    ConcatFull = 3,
    ShuffleFull = 4,
    StemF16 = 5,
    StemF32 = 6,
    ConvRgbSilu = 7,
    Conv = 8,
    ConvSiluF16 = 9,
    ConvSiluF32 = 10,
    ConvGateF16 = 11,
    ConvGateF32 = 12,
    ConvTailF16 = 13,
    ConvTailF32 = 14,
}

pub(super) const KERNELS: usize = 15;
pub(super) const KERNEL_NAMES: [&str; KERNELS] = [
    "pack_full",
    "silu_full",
    "gate_full",
    "concat_full",
    "shuffle_full",
    "stem_f16",
    "stem_f32",
    "conv_rgb_silu",
    "conv",
    "conv_silu_f16",
    "conv_silu_f32",
    "conv_gate_f16",
    "conv_gate_f32",
    "conv_tail_f16",
    "conv_tail_f32",
];

enum Arg {
    Ptr(CUdeviceptr),
    I32(i32),
}

const STARTS_MIDDLE: usize = CONFIGURATION[5] as usize;
const ENDS_MIDDLE: usize = (CONFIGURATION[5] + CONFIGURATION[6] - 1) as usize;

impl SmosrSession {
    fn launch(
        &self,
        target: CUstream,
        kernel: KernelFn,
        grid: (u32, u32, u32),
        threads: u32,
        mut args: Vec<Arg>,
    ) -> Result<()> {
        let mut params: Vec<*mut c_void> = args
            .iter_mut()
            .map(|arg| match arg {
                Arg::Ptr(v) => (v as *mut CUdeviceptr).cast(),
                Arg::I32(v) => (v as *mut i32).cast(),
            })
            .collect();
        launch_kernel(
            self.shared.functions[kernel as usize],
            target,
            grid,
            (threads, 1, 1),
            0,
            &mut params,
        )?;
        Ok(())
    }

    /// Runs a kernel over `count` elements and passes `count` as its last argument.
    fn elementwise(
        &self,
        target: CUstream,
        kernel: KernelFn,
        count: usize,
        mut args: Vec<Arg>,
    ) -> Result<()> {
        let count = narrow::<usize, i32>(count, "SMoSR element count")?;
        args.push(Arg::I32(count));
        self.launch(
            target,
            kernel,
            ((count as u32).div_ceil(256), 1, 1),
            256,
            args,
        )
    }

    fn weight(&self, filter: Filter) -> Arg {
        Arg::Ptr(self.shared.weights.as_ptr() + filter.weight as u64)
    }

    fn bias(&self, filter: Filter) -> Arg {
        Arg::Ptr(self.shared.weights.as_ptr() + filter.bias as u64)
    }

    pub(super) fn forward(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        target: CUstream,
    ) -> Result<()> {
        if self.fp32 {
            self.forward_full(input, output, target)
        } else {
            self.forward_half(input, output, target)
        }
    }

    fn forward_half(
        &self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        target: CUstream,
    ) -> Result<()> {
        let half_acc = self.fp16 || self.fp16_accumulation;
        let pick = |half, full| if half_acc { half } else { full };
        let conv_silu = pick(KernelFn::ConvSiluF16, KernelFn::ConvSiluF32);
        let conv_gate = pick(KernelFn::ConvGateF16, KernelFn::ConvGateF32);
        let (stem, conv_tail) = if self.fp16 {
            (KernelFn::StemF16, KernelFn::ConvTailF16)
        } else {
            (KernelFn::StemF32, KernelFn::ConvTailF32)
        };

        let padded = self.shape.padded();
        // Tiles of 8x16 pixels; `checked_shape` bounds every extent.
        let grid = (
            (padded.w as u32).div_ceil(16),
            (padded.h as u32).div_ceil(8),
            padded.n as u32,
        );
        let rgb_skip = self.buffer(Buffer::RgbSkip);
        let mut saved = self.buffer(Buffer::Saved);
        let mut state = self.buffer(Buffer::State);
        let activated = self.buffer(Buffer::Activated);
        let hidden = self.buffer(Buffer::Hidden);
        // Runs one convolution kernel with `extra` pointers between the bias and the extents.
        let run = |kernel, out, from, filter, extra: &[CUdeviceptr]| {
            let mut args = vec![
                Arg::Ptr(out),
                Arg::Ptr(from),
                self.weight(filter),
                self.bias(filter),
            ];
            args.extend(extra.iter().map(|&p| Arg::Ptr(p)));
            args.extend([Arg::I32(padded.h), Arg::I32(padded.w)]);
            self.launch(target, kernel, grid, 128, args)
        };

        // The first block reads the padded RGB input from `activated`.
        self.elementwise(
            target,
            stem,
            padded.pixels(),
            vec![
                Arg::Ptr(activated),
                Arg::Ptr(rgb_skip),
                Arg::Ptr(saved),
                Arg::Ptr(input),
                self.weight(self.net.rgb),
                self.bias(self.net.rgb),
                self.weight(self.net.first_skip),
                self.bias(self.net.first_skip),
                Arg::I32(self.shape.h),
                Arg::I32(self.shape.w),
            ],
        )?;
        for (i, &[first, second, project]) in self.net.blocks.iter().enumerate() {
            if i == 0 {
                run(KernelFn::ConvRgbSilu, hidden, activated, first, &[])?;
            } else {
                run(conv_silu, hidden, state, first, &[])?;
            }
            run(conv_silu, activated, hidden, second, &[])?;
            let out = if i == STARTS_MIDDLE { saved } else { state };
            let shortcut = if i == 0 { saved } else { state };
            let middle = if i == ENDS_MIDDLE { saved } else { 0 };
            run(conv_gate, out, activated, project, &[shortcut, middle])?;
            if i == STARTS_MIDDLE {
                std::mem::swap(&mut state, &mut saved);
            }
        }
        run(KernelFn::Conv, hidden, state, self.net.end, &[])?;
        self.launch(
            target,
            conv_tail,
            (
                (self.shape.w as u32).div_ceil(16),
                (self.shape.h as u32).div_ceil(8),
                padded.n as u32,
            ),
            128,
            vec![
                Arg::Ptr(output),
                Arg::Ptr(hidden),
                Arg::Ptr(rgb_skip),
                self.weight(self.net.tail),
                self.bias(self.net.tail),
                Arg::I32(self.shape.h),
                Arg::I32(self.shape.w),
            ],
        )
    }

    fn conv_full(&mut self, out: CUdeviceptr, input: CUdeviceptr, filter: Filter) -> Result<()> {
        let plan = self
            .plans
            .get(&[filter.cin, filter.cout, filter.k])
            .ok_or_else(|| {
                InferError::InvalidArgument("Missing prepared SMoSR convolution plan".into())
            })?;
        let weight_ptr = self.shared.weights.as_ptr() + filter.weight as u64;
        let key = [input, weight_ptr, out];
        if !self.variants.contains_key(&key) {
            let desc = bind_conv_variant(input, weight_ptr, out, self.workspace.as_ptr(), 0)?;
            self.variants.insert(key, desc);
        }
        cudnn_backend_execute(self.cudnn_raw()?, &plan.plan, &self.variants[&key])?;
        Ok(())
    }

    fn forward_full(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        target: CUstream,
    ) -> Result<()> {
        let padded = self.shape.padded();
        let area = padded.h * padded.w;
        let pixels = padded.pixels();
        let elements = pixels * (FEATURES as usize);
        let (h, w) = (self.shape.h, self.shape.w);
        let rgb_in = self.buffer(Buffer::RgbInput);
        let rgb_skip = self.buffer(Buffer::RgbSkip);
        let mut state = self.buffer(Buffer::State);
        let mut saved = self.buffer(Buffer::Saved);
        let hidden = self.buffer(Buffer::Hidden);
        let activated = self.buffer(Buffer::Activated);
        let projection = self.buffer(Buffer::Projection);
        let joined = self.buffer(Buffer::Joined);

        self.elementwise(
            target,
            KernelFn::PackFull,
            pixels * 8,
            vec![Arg::Ptr(rgb_in), Arg::Ptr(input), Arg::I32(h), Arg::I32(w)],
        )?;
        self.conv_full(rgb_skip, rgb_in, self.net.rgb)?;
        self.conv_full(saved, rgb_in, self.net.first_skip)?;

        let blocks = self.net.blocks;
        for (i, &[first, second, project]) in blocks.iter().enumerate() {
            let from = if i == 0 { rgb_in } else { state };
            for (out, from, filter) in [(hidden, from, first), (activated, hidden, second)] {
                self.conv_full(out, from, filter)?;
                self.elementwise(
                    target,
                    KernelFn::SiluFull,
                    elements,
                    vec![Arg::Ptr(out), self.bias(filter), Arg::I32(area)],
                )?;
            }
            self.conv_full(projection, activated, project)?;
            self.elementwise(
                target,
                KernelFn::GateFull,
                elements,
                vec![
                    Arg::Ptr(if i == STARTS_MIDDLE { saved } else { state }),
                    Arg::Ptr(projection),
                    Arg::Ptr(if i == 0 { saved } else { state }),
                    self.bias(project),
                    if i == 0 {
                        self.bias(self.net.first_skip)
                    } else {
                        Arg::Ptr(0)
                    },
                    Arg::Ptr(if i == ENDS_MIDDLE { saved } else { 0 }),
                    Arg::I32(area),
                ],
            )?;
            if i == STARTS_MIDDLE {
                std::mem::swap(&mut state, &mut saved);
            }
        }

        self.conv_full(hidden, state, self.net.end)?;
        self.elementwise(
            target,
            KernelFn::ConcatFull,
            pixels * 64,
            vec![
                Arg::Ptr(joined),
                Arg::Ptr(rgb_skip),
                self.bias(self.net.rgb),
                Arg::Ptr(hidden),
                self.bias(self.net.end),
                Arg::I32(area),
            ],
        )?;
        self.conv_full(rgb_skip, joined, self.net.tail)?;
        self.elementwise(
            target,
            KernelFn::ShuffleFull,
            self.shape.pixels() * 3 * (SCALE as usize) * (SCALE as usize),
            vec![
                Arg::Ptr(output),
                Arg::Ptr(rgb_skip),
                self.bias(self.net.tail),
                Arg::I32(h),
                Arg::I32(w),
            ],
        )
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
        if self.fp32 {
            cudnn_set_stream(self.cudnn_raw()?, target)?;
        }
        self.forward(input, output, target)
    }
}
