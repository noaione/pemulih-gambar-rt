//! Forward passes: cuDNN convolutions for FP32, fused Tensor Core kernels otherwise.

use std::ffi::c_void;

use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUstream};
use pemulih_gambar_cuda::{
    bind_conv_variant, cudnn_backend_execute, cudnn_set_stream, launch_kernel, memcpy_d_to_d_async,
};

use super::memory::Buffer;
use super::network::Filter;
use super::{BLOCKS, FEATURES, SCALE, SpanSession};
use crate::error::{InferError, Result, narrow};

#[derive(Clone, Copy)]
pub(super) enum KernelFn {
    PackF16 = 0,
    PackF32 = 1,
    ConvRgb = 2,
    Conv = 3,
    ConvSiluF16 = 4,
    ConvSiluF32 = 5,
    ConvGateF16 = 6,
    ConvGateF32 = 7,
    Mix = 8,
    ConvTailF16 = 9,
    ConvTailF32 = 10,
    BiasFull = 11,
    GateFull = 12,
    MixFull = 13,
    ShuffleFull = 14,
}

pub(super) const KERNELS: usize = 15;
pub(super) const KERNEL_NAMES: [&str; KERNELS] = [
    "pack_f16",
    "pack_f32",
    "conv_rgb",
    "conv",
    "conv_silu_f16",
    "conv_silu_f32",
    "conv_gate_f16",
    "conv_gate_f32",
    "mix",
    "conv_tail_f16",
    "conv_tail_f32",
    "bias_full",
    "gate_full",
    "mix_full",
    "shuffle_full",
];

enum Arg {
    Ptr(CUdeviceptr),
    I32(i32),
}

// Positions in `Network::filters`; the blocks' filters sit in between.
const CONV_1: usize = 0;
const CONV_2: usize = 1 + 3 * BLOCKS;
const CONV_CAT: usize = CONV_2 + 1;
const UPSAMPLER: usize = CONV_2 + 2;

impl SpanSession {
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
        let count = narrow::<usize, i32>(count, "SPAN element count")?;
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

    /// Each block's filters with its output and input buffers. Block 1 writes `Saved`, which
    /// `conv_cat` reads again, and later blocks update `State` in place.
    fn blocks(&self) -> impl Iterator<Item = ([Filter; 3], CUdeviceptr, CUdeviceptr)> {
        let [first, saved, state] =
            [Buffer::First, Buffer::Saved, Buffer::State].map(|b| self.buffer(b));
        let filters = self.net.filters;
        (0..BLOCKS).map(move |i| {
            let (out, from) = match i {
                0 => (saved, first),
                1 => (state, saved),
                _ => (state, state),
            };
            (
                std::array::from_fn(|j| filters[CONV_1 + 1 + 3 * i + j]),
                out,
                from,
            )
        })
    }

    fn forward_half(
        &self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        target: CUstream,
    ) -> Result<()> {
        let (pack, conv_silu, conv_gate, conv_tail) = if self.fp16 {
            (
                KernelFn::PackF16,
                KernelFn::ConvSiluF16,
                KernelFn::ConvGateF16,
                KernelFn::ConvTailF16,
            )
        } else {
            (
                KernelFn::PackF32,
                KernelFn::ConvSiluF32,
                KernelFn::ConvGateF32,
                KernelFn::ConvTailF32,
            )
        };
        let shape = self.shape;
        // Tiles of 8x16 pixels; `checked_shape` bounds every extent.
        let grid = (
            (shape.w as u32).div_ceil(16),
            (shape.h as u32).div_ceil(8),
            shape.n as u32,
        );
        let [first, saved, state, hidden, activated] = [
            Buffer::First,
            Buffer::Saved,
            Buffer::State,
            Buffer::Hidden,
            Buffer::Activated,
        ]
        .map(|b| self.buffer(b));
        // Runs one convolution kernel with `extra` pointers between the bias and the extents.
        let run = |kernel, out, from, filter, extra: &[CUdeviceptr]| {
            let mut args = vec![
                Arg::Ptr(out),
                Arg::Ptr(from),
                self.weight(filter),
                self.bias(filter),
            ];
            args.extend(extra.iter().map(|&p| Arg::Ptr(p)));
            args.extend([Arg::I32(shape.h), Arg::I32(shape.w)]);
            self.launch(target, kernel, grid, 128, args)
        };
        let filters = &self.net.filters;

        self.elementwise(
            target,
            pack,
            shape.pixels(),
            vec![
                Arg::Ptr(activated),
                Arg::Ptr(input),
                Arg::I32(shape.h * shape.w),
            ],
        )?;
        run(KernelFn::ConvRgb, first, activated, filters[CONV_1], &[])?;
        for ([c1, c2, c3], out, from) in self.blocks() {
            run(conv_silu, hidden, from, c1, &[])?;
            run(conv_silu, activated, hidden, c2, &[])?;
            run(conv_gate, out, activated, c3, &[from])?;
        }
        // `hidden` still holds the activated first convolution of the last block.
        run(KernelFn::Conv, activated, state, filters[CONV_2], &[])?;
        let joined = [activated, saved, hidden];
        run(KernelFn::Mix, state, first, filters[CONV_CAT], &joined)?;
        run(conv_tail, output, state, filters[UPSAMPLER], &[])
    }

    fn conv_full(&mut self, out: CUdeviceptr, input: CUdeviceptr, filter: Filter) -> Result<()> {
        let plan = self.plans.get(&[filter.cin, filter.cout]).ok_or_else(|| {
            InferError::InvalidArgument("Missing prepared SPAN convolution plan".into())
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
        let shape = self.shape;
        let area = shape.h * shape.w;
        let elements = shape.pixels() * (FEATURES as usize);
        let [first, saved, state, hidden, activated, projection] = [
            Buffer::First,
            Buffer::Saved,
            Buffer::State,
            Buffer::Hidden,
            Buffer::Activated,
            Buffer::Projection,
        ]
        .map(|b| self.buffer(b));
        let filters = self.net.filters;
        let conv = |this: &mut Self, out, from, filter, silu| {
            this.conv_full(out, from, filter)?;
            this.elementwise(
                target,
                KernelFn::BiasFull,
                elements,
                vec![
                    Arg::Ptr(out),
                    this.bias(filter),
                    Arg::I32(silu),
                    Arg::I32(area),
                ],
            )
        };

        // A fixed input address keeps one cuDNN binding per convolution.
        memcpy_d_to_d_async(activated, input, self.rgb_bytes(shape), target)?;
        conv(self, first, activated, filters[CONV_1], 0)?;
        for ([c1, c2, c3], out, from) in self.blocks().collect::<Vec<_>>() {
            conv(self, hidden, from, c1, 1)?;
            conv(self, activated, hidden, c2, 1)?;
            self.conv_full(projection, activated, c3)?;
            self.elementwise(
                target,
                KernelFn::GateFull,
                elements,
                vec![
                    Arg::Ptr(out),
                    Arg::Ptr(projection),
                    Arg::Ptr(from),
                    self.bias(c3),
                    Arg::I32(area),
                ],
            )?;
        }
        // `hidden` still holds the activated first convolution of the last block.
        conv(self, activated, state, filters[CONV_2], 0)?;
        self.elementwise(
            target,
            KernelFn::MixFull,
            shape.pixels(),
            vec![
                Arg::Ptr(state),
                Arg::Ptr(first),
                self.weight(filters[CONV_CAT]),
                self.bias(filters[CONV_CAT]),
                Arg::Ptr(activated),
                Arg::Ptr(saved),
                Arg::Ptr(hidden),
                Arg::I32(area),
            ],
        )?;
        self.conv_full(projection, state, filters[UPSAMPLER])?;
        self.elementwise(
            target,
            KernelFn::ShuffleFull,
            shape.pixels() * 3 * (SCALE as usize) * (SCALE as usize),
            vec![
                Arg::Ptr(output),
                Arg::Ptr(projection),
                self.bias(filters[UPSAMPLER]),
                Arg::I32(shape.h),
                Arg::I32(shape.w),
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
