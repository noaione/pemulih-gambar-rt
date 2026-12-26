//! Shared NHWC Vulkan execution runtime supporting FP16, mixed, and FP32 modes.
//! Inspired by GateRV3's Vulkan session: device-local weights, single NHWC arena with
//! liveness reuse, cooperative-matrix / portable GEMM / tiled FP32 convolutions,
//! optional SiLU fusion, GPU timestamp profiling, and `VulkanTiler` integration.

use std::{collections::HashMap, time::Instant};

use pemulih_gambar_common::model::{Dtype, IoDesc, TensorDesc};
use pemulih_gambar_common::{ModelInfo, Precision, Shape, TilingConstraints, TilingOptions};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::sys::cuda::CUstream;
use pemulih_gambar_vulkan::ash::vk;
use pemulih_gambar_vulkan::{Buffer, Check, Context, PipelineCacheLoad, VulkanError, shaders};

use crate::error::{InferError, Result, narrow, vk_err};
use crate::kernel::KernelSession;
use crate::kernels::flag_option;
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};
use crate::tiler::PageBuffers;
use crate::tiling::plan_page;
use crate::vulkan_tiler::{ModelBatch, VulkanTiler};

/// Push constants shared by all NHWC shaders (`shaders/common/schedule.glsl`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(in crate::kernels) struct Push {
    pub offsets: [i32; 4],
    pub channels: [i32; 4],
    pub weights: [i32; 4],
    pub output_offset: i32,
    pub output_channels: i32,
    pub h: i32,
    pub w: i32,
    pub batch: i32,
    pub kind: i32,
    pub input_h: i32,
    pub input_w: i32,
    pub kernel_size: i32,
    pub channel_offset: i32,
    pub mixed: i32,
    pub scratch: i32,
    /// Inputs after the first four, for shaders that define `MORE_BUFFERS`.
    pub more: [i32; 8],
}
// Vulkan guarantees 128 bytes.
const _: () = assert!(size_of::<Push>() == 128);

impl Push {
    fn bytes(&self) -> &[u8] {
        // SAFETY: `Push` is `repr(C)` and made only of `i32`s, so it has no padding.
        unsafe { std::slice::from_raw_parts((self as *const Self).cast(), size_of::<Self>()) }
    }
}

/// RADV reports FP16-accumulating cooperative matrices, but on gfx12 those kernels produced
/// large numerical errors (up to negative SSIMULACRA2) instead of the expected small precision
/// loss. Keep the cooperative-matrix path but accumulate in FP32 on RADV; the portable
/// (no cooperative matrix) fallback keeps using FP16 partials as before.
fn radv_half_matrix_quirk(device: &pemulih_gambar_vulkan::AdapterInfo) -> bool {
    device.vendor_id == 0x1002 && device.driver_name.eq_ignore_ascii_case("radv")
}

fn half_matrix_supported(
    context: &pemulih_gambar_vulkan::Context,
    adapter: &pemulih_gambar_vulkan::Adapter,
    tile: u32,
) -> Result<bool> {
    if radv_half_matrix_quirk(&adapter.info) {
        return Ok(false);
    }
    context
        .supports_fp16_matrix(adapter, tile, true)
        .map_err(vk_err)
}

/// Weight & bias packing precision requested from the model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernels) enum WeightPrecision {
    /// FP16 weights and FP16 biases (used by FP16 arithmetic paths).
    Fp16,
    /// FP16 weights and FP32 biases (used by Mixed precision).
    Fp16WeightsFp32Bias,
    /// FP32 weights and FP32 biases (used by FP32 precision).
    Fp32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernels) enum WorkSize {
    Pixels,
    Elements,
    PlanarRgbElements,
    Groups(i32),
}

#[derive(Clone, Copy)]
pub(in crate::kernels) struct Tensor {
    pub id: usize,
    pub c: i32,
    pub h: i32,
    pub w: i32,
    pub fp32: bool,
}

#[derive(Clone)]
enum StepKind {
    Conv {
        silu: bool,
        fp32_out: bool,
    },
    Custom {
        pipe: Option<usize>,
        work: WorkSize,
    },
    /// Only reserves memory for `out`.
    Alloc,
}

#[derive(Clone)]
struct Step {
    kind: StepKind,
    inputs: Vec<Tensor>,
    out: Tensor,
    extra_out: Option<Tensor>,
    /// `out` is an existing tensor updated in place (no new allocation).
    in_place: bool,
    push: Push,
    stage: usize,
}

pub(in crate::kernels) struct Graph {
    n: i32,
    silu_kind: Option<i32>,
    silu_stage: usize,
    steps: Vec<Step>,
    next_id: usize,
    cooperative_matrix: bool,
    half_accumulation: bool,
}

impl Graph {
    pub fn batch(&self) -> i32 {
        self.n
    }

    /// Whether the `coopmat` extra pipelines exist; see [`NhwcModel::matrix`].
    pub fn cooperative_matrix(&self) -> bool {
        self.cooperative_matrix
    }

    /// Whether those pipelines accumulate in FP16, rather than FP32.
    pub fn half_accumulation(&self) -> bool {
        self.half_accumulation
    }

    /// Reserves a tensor that later steps fill in place. It lives until its last use as an input.
    pub fn alloc(&mut self, c: i32, h: i32, w: i32, fp32: bool) -> Tensor {
        let out = Tensor {
            id: self.next_id,
            c,
            h,
            w,
            fp32,
        };
        self.next_id += 1;
        self.steps.push(Step {
            kind: StepKind::Alloc,
            inputs: Vec::new(),
            out,
            extra_out: None,
            in_place: false,
            push: Push::default(),
            stage: 0,
        });
        out
    }

    pub fn new(n: i32, silu_kind: Option<i32>, silu_stage: usize) -> Self {
        Self {
            n,
            silu_kind,
            silu_stage,
            steps: Vec::new(),
            next_id: 1,
            cooperative_matrix: false,
            half_accumulation: false,
        }
    }

    /// Dispatches a custom shader that updates `target` in place; returns `target`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_in_place(
        &mut self,
        pipe: Option<usize>,
        kind: i32,
        inputs: &[Tensor],
        target: Tensor,
        work: WorkSize,
        stage: usize,
        configure: impl FnOnce(&mut Push),
    ) -> Tensor {
        let out = self.dispatch(
            pipe,
            kind,
            inputs,
            target.c,
            target.h,
            target.w,
            target.fp32,
            work,
            stage,
            configure,
        );
        self.next_id -= 1;
        let step = self.steps.last_mut().expect("dispatch pushed a step");
        step.out = Tensor {
            id: target.id,
            ..out
        };
        step.in_place = true;
        target
    }

    pub fn conv(
        &mut self,
        x: Tensor,
        cout: i32,
        k: i32,
        weight: usize,
        bias: Option<usize>,
        stage: usize,
    ) -> Tensor {
        self.conv_impl(x, 0, cout, k, weight, bias, false, stage)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv_slice_f32_out(
        &mut self,
        x: Tensor,
        channel_offset: i32,
        cout: i32,
        k: i32,
        weight: usize,
        bias: Option<usize>,
        stage: usize,
    ) -> Tensor {
        self.conv_impl(x, channel_offset, cout, k, weight, bias, true, stage)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_impl(
        &mut self,
        x: Tensor,
        channel_offset: i32,
        cout: i32,
        k: i32,
        weight: usize,
        bias: Option<usize>,
        fp32_out: bool,
        stage: usize,
    ) -> Tensor {
        let mut push = Push {
            channels: [x.c, 0, 0, 0],
            weights: [
                i32::try_from(weight).expect("weight offset fits i32"),
                bias.map_or(-1, |b| i32::try_from(b).expect("bias offset fits i32")),
                0,
                0,
            ],
            output_channels: cout,
            h: x.h,
            w: x.w,
            batch: self.n,
            input_h: x.h,
            input_w: x.w,
            kernel_size: k,
            channel_offset,
            ..Default::default()
        };
        let out = Tensor {
            id: self.next_id,
            c: cout,
            h: x.h,
            w: x.w,
            fp32: fp32_out,
        };
        self.next_id += 1;
        push.output_channels = cout;
        self.steps.push(Step {
            kind: StepKind::Conv {
                silu: false,
                fp32_out,
            },
            inputs: vec![x],
            out,
            extra_out: None,
            in_place: false,
            push,
            stage,
        });
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn custom(
        &mut self,
        kind: i32,
        inputs: &[Tensor],
        c: i32,
        h: i32,
        w: i32,
        work: WorkSize,
        stage: usize,
        configure: impl FnOnce(&mut Push),
    ) -> Tensor {
        self.dispatch(None, kind, inputs, c, h, w, false, work, stage, configure)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        &mut self,
        pipe: Option<usize>,
        kind: i32,
        inputs: &[Tensor],
        c: i32,
        h: i32,
        w: i32,
        fp32_out: bool,
        work: WorkSize,
        stage: usize,
        configure: impl FnOnce(&mut Push),
    ) -> Tensor {
        let x = inputs[0];
        let mut push = Push {
            output_channels: c,
            h,
            w,
            batch: self.n,
            kind,
            input_h: x.h,
            input_w: x.w,
            ..Default::default()
        };
        for (slot, input) in inputs.iter().take(4).enumerate() {
            push.channels[slot] = input.c;
        }
        configure(&mut push);
        let out = Tensor {
            id: self.next_id,
            c,
            h,
            w,
            fp32: fp32_out,
        };
        self.next_id += 1;
        self.steps.push(Step {
            kind: StepKind::Custom { pipe, work },
            inputs: inputs.to_vec(),
            out,
            extra_out: None,
            in_place: false,
            push,
            stage,
        });
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_pair(
        &mut self,
        pipe: Option<usize>,
        kind: i32,
        inputs: &[Tensor],
        primary: (i32, i32, i32, bool),
        extra: (i32, i32, i32, bool),
        work: WorkSize,
        stage: usize,
        configure: impl FnOnce(&mut Push),
    ) -> (Tensor, Tensor) {
        let x = inputs[0];
        let mut push = Push {
            output_channels: primary.0,
            h: primary.1,
            w: primary.2,
            batch: self.n,
            kind,
            input_h: x.h,
            input_w: x.w,
            ..Default::default()
        };
        for (slot, input) in inputs.iter().take(4).enumerate() {
            push.channels[slot] = input.c;
        }
        configure(&mut push);
        let out = Tensor {
            id: self.next_id,
            c: primary.0,
            h: primary.1,
            w: primary.2,
            fp32: primary.3,
        };
        let extra_out = Tensor {
            id: self.next_id + 1,
            c: extra.0,
            h: extra.1,
            w: extra.2,
            fp32: extra.3,
        };
        self.next_id += 2;
        self.steps.push(Step {
            kind: StepKind::Custom { pipe, work },
            inputs: inputs.to_vec(),
            out,
            extra_out: Some(extra_out),
            in_place: false,
            push,
            stage,
        });
        (out, extra_out)
    }

    pub fn silu(&mut self, x: Tensor) -> Tensor {
        let kind = self.silu_kind.expect("silu_kind must be configured");
        self.custom(
            kind,
            &[x],
            x.c,
            x.h,
            x.w,
            WorkSize::Elements,
            self.silu_stage,
            |_| {},
        )
    }

    fn finish(
        mut self,
        input: Tensor,
        output: Tensor,
        element_bytes: usize,
        fuse_silu: bool,
        mixed: bool,
    ) -> Result<CompiledGraph> {
        if fuse_silu && let Some(silu_kind) = self.silu_kind {
            let mut uses = vec![0usize; self.next_id];
            for step in &self.steps {
                for inp in &step.inputs {
                    uses[inp.id] += 1;
                }
            }
            let mut fused = Vec::with_capacity(self.steps.len());
            let mut i = 0;
            while i < self.steps.len() {
                if let StepKind::Conv {
                    fp32_out: false, ..
                } = self.steps[i].kind
                    && self.steps[i].push.scratch == 0
                    && let Some(next) = self.steps.get(i + 1)
                    && matches!(next.kind, StepKind::Custom { pipe: None, .. })
                    && next.push.kind == silu_kind
                    && next.inputs.len() == 1
                    && next.inputs[0].id == self.steps[i].out.id
                    && uses[self.steps[i].out.id] == 1
                {
                    let mut conv_step = self.steps[i].clone();
                    conv_step.kind = StepKind::Conv {
                        silu: true,
                        fp32_out: false,
                    };
                    conv_step.out = next.out;
                    fused.push(conv_step);
                    i += 2;
                    continue;
                }
                fused.push(self.steps[i].clone());
                i += 1;
            }
            self.steps = fused;
        }

        let mut last = vec![0usize; self.next_id];
        for (i, step) in self.steps.iter().enumerate() {
            last[step.out.id] = last[step.out.id].max(i + 1);
            if let Some(extra) = step.extra_out {
                last[extra.id] = last[extra.id].max(i + 1);
            }
            for inp in &step.inputs {
                last[inp.id] = i + 1;
            }
        }

        let in_rgb_bytes = (self.n as usize)
            .checked_mul(3)
            .and_then(|v| v.checked_mul(input.h as usize))
            .and_then(|v| v.checked_mul(input.w as usize))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| InferError::OutOfMemory("Vulkan input RGB size overflow".into()))?;
        let out_rgb_bytes = (self.n as usize)
            .checked_mul(3)
            .and_then(|v| v.checked_mul(output.h as usize))
            .and_then(|v| v.checked_mul(output.w as usize))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| InferError::OutOfMemory("Vulkan output RGB size overflow".into()))?;
        let nhwc_start = align_up(in_rgb_bytes, 16);

        let mut elem_offsets = vec![0usize; self.next_id];
        let mut live: Vec<(usize, usize, usize)> = Vec::new();
        let mut arena_elems = 0usize;

        let n = self.n as usize;
        for (i, step) in self.steps.iter().enumerate() {
            live.retain(|&(id, _, _)| last[id] > i);
            let out = (!step.in_place).then_some(step.out);
            for tensor in [out, step.extra_out].into_iter().flatten() {
                if tensor.id == output.id {
                    continue;
                }
                let elems = n
                    .checked_mul(tensor.c as usize)
                    .and_then(|v| v.checked_mul(tensor.h as usize))
                    .and_then(|v| v.checked_mul(tensor.w as usize))
                    .ok_or_else(|| {
                        InferError::OutOfMemory("Vulkan tensor element overflow".into())
                    })?;
                let slots = if tensor.fp32 && element_bytes == 2 {
                    elems.checked_mul(2).ok_or_else(|| {
                        InferError::OutOfMemory("Vulkan tensor element overflow".into())
                    })?
                } else {
                    elems
                };
                // 16 bytes, so shaders can move whole blocks of four words.
                let align = 16 / element_bytes;
                let aligned_elems = align_up(slots, align);
                let mut start = 0usize;
                for &(_, a, b) in &live {
                    let aligned_start = align_up(start, align);
                    if a >= aligned_start && a - aligned_start >= aligned_elems {
                        break;
                    }
                    start = b;
                }
                start = align_up(start, align);
                let end = start.checked_add(aligned_elems).ok_or_else(|| {
                    InferError::OutOfMemory("Vulkan arena element overflow".into())
                })?;
                arena_elems = arena_elems.max(end);
                live.push((tensor.id, start, end));
                live.sort_by_key(|x| x.1);
                elem_offsets[tensor.id] = start;
            }
        }

        let arena_bytes = arena_elems
            .checked_mul(element_bytes)
            .ok_or_else(|| InferError::OutOfMemory("Vulkan arena byte overflow".into()))?;
        // Fused kernels load whole tiles, up to 15 pixels past the last row.
        let nhwc_end = align_up(nhwc_start + arena_bytes, 16) + EDGE_READ_BYTES;
        let total_bytes = nhwc_end
            .checked_add(out_rgb_bytes)
            .ok_or_else(|| InferError::OutOfMemory("Vulkan buffer size overflow".into()))?;
        let nhwc_base_elems = nhwc_start / element_bytes;
        let out_rgb_floats = (nhwc_end / 4) as i32;

        let resolve_offset = |id: usize| -> i32 {
            if id == 0 {
                0
            } else if id == output.id {
                out_rgb_floats
            } else {
                (nhwc_base_elems + elem_offsets[id]) as i32
            }
        };

        let mut compiled_steps = Vec::with_capacity(self.steps.len());
        for mut step in self.steps {
            if matches!(step.kind, StepKind::Alloc) {
                continue;
            }
            step.push.offsets = [-1; 4];
            step.push.more = [-1; 8];
            for (slot, inp) in step.inputs.iter().enumerate() {
                let offset = resolve_offset(inp.id);
                match slot {
                    0..4 => step.push.offsets[slot] = offset,
                    _ => step.push.more[slot - 4] = offset,
                }
            }
            if let Some(extra) = step.extra_out {
                step.push.offsets[3] = resolve_offset(extra.id);
            }
            step.push.output_offset = resolve_offset(step.out.id);
            step.push.mixed = i32::from(mixed);
            compiled_steps.push(CompiledStep {
                kind: step.kind,
                push: step.push,
                stage: step.stage,
            });
        }

        Ok(CompiledGraph {
            in_rgb_bytes,
            out_rgb_bytes,
            activation_bytes: arena_bytes,
            output_offset: nhwc_end as u64,
            total_bytes,
            steps: compiled_steps,
        })
    }
}

/// 16 pixels of 256 FP32 channels.
const EDGE_READ_BYTES: usize = 16 * 256 * 4;

struct CompiledStep {
    kind: StepKind,
    push: Push,
    stage: usize,
}

struct CompiledGraph {
    in_rgb_bytes: usize,
    out_rgb_bytes: usize,
    activation_bytes: usize,
    output_offset: u64,
    total_bytes: usize,
    steps: Vec<CompiledStep>,
}

type BuildGraphFn = Box<dyn Fn(&mut Graph, Tensor) -> Tensor + Send + Sync>;

#[derive(Clone, Copy)]
pub(in crate::kernels) struct ExtraPipeline {
    pub fp32: &'static [u8],
    pub mixed: &'static [u8],
    pub fp16: &'static [u8],
    /// `Some(fp16-accumulation code)` marks a cooperative-matrix shader (32-wide subgroups)
    /// whose `fp16` and `mixed` code accumulates in FP32. Built only if [`NhwcModel::matrix`] is
    /// set; check [`Graph::cooperative_matrix`] before dispatching it.
    pub coopmat: Option<&'static [u8]>,
}

pub(in crate::kernels) struct NhwcModel {
    pub info: ModelInfo,
    pub constraints: TilingConstraints,
    pub ops_shader: &'static [u8],
    pub ops_shader_half: &'static [u8],
    pub extra_pipelines: Vec<ExtraPipeline>,
    pub needs_fp32_conv_out: bool,
    /// Builds the `coopmat` extra pipelines. Only valid if the session offered matrix kernels.
    pub matrix: bool,
    pub min_workgroup_size: u32,
    pub silu_kind: Option<i32>,
    pub silu_stage: usize,
    pub stage_names: &'static [&'static str],
    pub weights: Vec<u8>,
    pub check_shape: Box<dyn Fn(Shape) -> Result<()> + Send + Sync>,
    pub build_graph: BuildGraphFn,
}

const OPTION_NAMES: [&str; 11] = [
    "reference",
    "profile",
    "fp16_storage",
    "fp16_math",
    "fuse_silu",
    "gemm_convolution",
    "cooperative_matrix",
    "coopmat_convolution",
    "coopmat_halo",
    "fp16_accumulation",
    "coopmat_fp16_accumulation",
];

const PUBLIC_OPTIONS: [&str; 5] = [
    "reference",
    "profile",
    "cooperative_matrix",
    "fp16_accumulation",
    "coopmat_halo",
];

#[derive(Clone, Copy)]
struct Options {
    values: [bool; OPTION_NAMES.len()],
}

impl Options {
    fn read(config: &SessionOptions) -> Result<Self> {
        let mut values = [true; OPTION_NAMES.len()];
        values[0] = false; // reference
        values[1] = false; // profile
        values[9] = false; // fp16_accumulation
        for (name, &value) in &config.kernel_options {
            let Some(index) = OPTION_NAMES
                .iter()
                .position(|n| n == name)
                .filter(|_| PUBLIC_OPTIONS.contains(&name.as_str()))
            else {
                return Err(InferError::InvalidArgument(format!(
                    "Unknown Vulkan option: {name} (expected one of {})",
                    PUBLIC_OPTIONS.join(", ")
                )));
            };
            values[index] = flag_option("Vulkan option", name, value)?;
        }
        Ok(Self { values })
    }

    fn set(&mut self, index: usize, value: bool) {
        self.values[index] = value;
    }

    fn reference(&self) -> bool {
        self.values[0]
    }
    fn profile(&self) -> bool {
        self.values[1]
    }
    fn fp16_storage(&self) -> bool {
        self.values[2]
    }
    fn fp16_math(&self) -> bool {
        self.values[3]
    }
    fn fuse_silu(&self) -> bool {
        self.values[4]
    }
    fn gemm_convolution(&self) -> bool {
        self.values[5]
    }
    fn cooperative_matrix(&self) -> bool {
        self.values[6]
    }
    fn coopmat_convolution(&self) -> bool {
        self.values[7]
    }
    fn coopmat_halo(&self) -> bool {
        self.values[8]
    }
    fn fp16_accumulation(&self) -> bool {
        self.values[9]
    }
    fn coopmat_fp16_accumulation(&self) -> bool {
        self.values[10]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pipe {
    Ops = 0,
    Conv = 1,
    ConvSilu = 2,
    Gemm8 = 3,
    Gemm16 = 4,
    Gemm32 = 5,
    Gemm64 = 6,
    Gemm8Silu = 7,
    Gemm16Silu = 8,
    Gemm32Silu = 9,
    Gemm64Silu = 10,
    Coopmat32 = 11,
    Coopmat48 = 12,
    Coopmat64 = 13,
    Coopmat32Silu = 14,
    Coopmat48Silu = 15,
    Coopmat64Silu = 16,
    Halo32 = 17,
    Halo48 = 18,
    Halo32Silu = 19,
    Halo48Silu = 20,
    Coopmat32Acc32 = 21,
    Coopmat48Acc32 = 22,
    Coopmat64Acc32 = 23,
    Coopmat32SiluAcc32 = 24,
    Coopmat48SiluAcc32 = 25,
    Coopmat64SiluAcc32 = 26,
    Halo32Acc32 = 27,
    Halo48Acc32 = 28,
    Halo32SiluAcc32 = 29,
    Halo48SiluAcc32 = 30,
    Fp32Halo32 = 31,
    Fp32Halo48 = 32,
    Fp32Halo32Silu = 33,
    Fp32Halo48Silu = 34,
    Gemm8Fp32Out = 35,
    Gemm16Fp32Out = 36,
    Gemm32Fp32Out = 37,
    Gemm64Fp32Out = 38,
    Coopmat32Fp32Out = 39,
    Coopmat64Fp32Out = 40,
    Halo16_32 = 41,
    Halo16_48 = 42,
    Halo16_32Silu = 43,
    Halo16_48Silu = 44,
    Halo16_32Acc32 = 45,
    Halo16_48Acc32 = 46,
    Halo16_32SiluAcc32 = 47,
    Halo16_48SiluAcc32 = 48,
    Halo64 = 49,
    Halo64Silu = 50,
    Halo64Acc32 = 51,
    Halo64SiluAcc32 = 52,
    Halo16_64 = 53,
    Halo16_64Silu = 54,
    Halo16_64Acc32 = 55,
    Halo16_64SiluAcc32 = 56,
    Winograd = 57,
    WinogradSilu = 58,
    WinogradSpan = 59,
}
const PIPELINE_COUNT: usize = Pipe::WinogradSpan as usize + 1;

fn transform_winograd_filters(
    source: &[u8],
    destination: &mut [u8],
    input_channels: usize,
    output_channels: usize,
) -> bool {
    let load = |i: usize| half::f16::from_le_bytes([source[2 * i], source[2 * i + 1]]).to_f32();
    let transform = |a: f32, b: f32, c: f32| [a, (a + b + c) * 0.5, (a - b + c) * 0.5, c];
    for out in 0..output_channels {
        for input in 0..input_channels {
            let rows: [[f32; 4]; 3] = std::array::from_fn(|y| {
                let base = (out * 9 + y * 3) * input_channels + input;
                transform(
                    load(base),
                    load(base + input_channels),
                    load(base + 2 * input_channels),
                )
            });
            for x in 0..4 {
                for (y, value) in transform(rows[0][x], rows[1][x], rows[2][x])
                    .into_iter()
                    .enumerate()
                {
                    let index =
                        (((out / 32 * 4 + y) * input_channels + input) * 32 + out % 32) * 4 + x;
                    let value = half::f16::from_f32(value);
                    if !value.is_finite() {
                        return false;
                    }
                    destination[2 * index..2 * index + 2].copy_from_slice(&value.to_le_bytes());
                }
            }
        }
    }
    true
}

const GEMM_PIPES: [Pipe; 8] = [
    Pipe::Gemm8,
    Pipe::Gemm16,
    Pipe::Gemm32,
    Pipe::Gemm64,
    Pipe::Gemm8Silu,
    Pipe::Gemm16Silu,
    Pipe::Gemm32Silu,
    Pipe::Gemm64Silu,
];

const GEMM_FP32_OUT_PIPES: [Pipe; 4] = [
    Pipe::Gemm8Fp32Out,
    Pipe::Gemm16Fp32Out,
    Pipe::Gemm32Fp32Out,
    Pipe::Gemm64Fp32Out,
];

fn ceil_div(value: i32, divisor: i32) -> i32 {
    (value - 1) / divisor + 1
}

fn align_up(value: usize, align: usize) -> usize {
    value.div_ceil(align) * align
}

fn gemm_dispatch(pixels: i32, channels: i32, silu: bool) -> (Pipe, i32) {
    gemm_dispatch_from(&GEMM_PIPES[if silu { 4 } else { 0 }..], pixels, channels)
}

fn gemm_dispatch_from(table: &[Pipe], pixels: i32, channels: i32) -> (Pipe, i32) {
    let index = (0..4)
        .rev()
        .find(|&i| channels % (8 << i) == 0)
        .unwrap_or(0);
    let bn = 8 << index;
    let groups = ceil_div(pixels, 4096 / bn) * ceil_div(channels, bn);
    (table[index], groups)
}

fn coopmat_rows_64(o: Options) -> u32 {
    if o.coopmat_fp16_accumulation() { 4 } else { 2 }
}

struct Prepared {
    device: pemulih_gambar_vulkan::ash::Device,
    pool: vk::CommandPool,
    shape: Shape,
    arena: Buffer,
    staging: Buffer,
    descriptor_pool: vk::DescriptorPool,
    command: vk::CommandBuffer,
    core: vk::CommandBuffer,
    arena_bytes: u64,
    output_offset: u64,
    queries: vk::QueryPool,
    dispatch_stages: Vec<usize>,
    timestamps: Vec<u64>,
    durations: Vec<i64>,
    durations_valid: bool,
    in_rgb_bytes: usize,
    out_rgb_bytes: usize,
    activation_bytes: usize,
    allocation_ms: f64,
    recording_ms: f64,
    dispatch_count: i64,
}

impl Drop for Prepared {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for command in [self.command, self.core] {
                if command != vk::CommandBuffer::null() {
                    self.device.free_command_buffers(self.pool, &[command]);
                }
            }
            if self.queries != vk::QueryPool::null() {
                self.device.destroy_query_pool(self.queries, None);
            }
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
        }
    }
}

pub(in crate::kernels) struct NhwcSession {
    tiler: Option<VulkanTiler>,
    prepared: Option<Prepared>,
    tile_models: Vec<Prepared>,
    weights: Buffer,
    winograd_weights: HashMap<i32, i32>,
    descriptor_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipelines: [vk::Pipeline; PIPELINE_COUNT],
    cache_status: CacheStatus,
    cache_message: String,
    extra_pipelines: Vec<vk::Pipeline>,
    model: NhwcModel,
    device_description: String,
    precision: Precision,
    timestamp_bits: u32,
    options: Options,
    context: Context,
}

impl Drop for NhwcSession {
    fn drop(&mut self) {
        self.tiler = None;
        self.prepared = None;
        self.tile_models.clear();
        let device = self.context.device();
        unsafe {
            let _ = device.device_wait_idle();
            for &pipeline in self.pipelines.iter().chain(&self.extra_pipelines) {
                if pipeline != vk::Pipeline::null() {
                    device.destroy_pipeline(pipeline, None);
                }
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if self.descriptor_layout != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.descriptor_layout, None);
            }
        }
    }
}

impl NhwcSession {
    /// `build_model` gets the weight precision and the shared memory, in bytes, that fused
    /// cooperative-matrix kernels may use: 0 if the session cannot run them.
    pub fn open<F>(config: &SessionOptions, build_model: F) -> Result<Self>
    where
        F: FnOnce(WeightPrecision, u32) -> Result<NhwcModel>,
    {
        let precision = config.precision;
        let mut options = Options::read(config)?;
        let fp16_math = precision == Precision::Fp16;
        if options.reference() && !fp16_math {
            options.values[2..].fill(false);
        }
        options.set(0, options.reference() && !fp16_math);
        options.set(9, options.fp16_accumulation() && fp16_math);

        let mut context = Context::open_instance().map_err(vk_err)?;
        let adapters = context.adapters().map_err(vk_err)?;
        let selected = usize::try_from(config.device_id)
            .ok()
            .and_then(|i| adapters.get(i))
            .ok_or_else(|| {
                InferError::InvalidArgument(
                    "Vulkan device index is out of range; enumerate Vulkan GPU devices first"
                        .into(),
                )
            })?;
        let timestamp_bits = selected.timestamp_bits;
        options.set(1, options.profile() && timestamp_bits != 0);
        let device = &selected.info;
        if fp16_math && !device.shader_float16 {
            return Err(InferError::InvalidArgument(
                "Vulkan FP16 arithmetic requires shaderFloat16".into(),
            ));
        }
        let fp16_storage = options.fp16_storage()
            && precision != Precision::Fp32
            && device.shader_float16
            && device.storage_buffer16;
        options.set(2, fp16_storage);
        options.set(3, fp16_math && fp16_storage);
        options.set(4, options.fuse_silu() && !options.reference());
        options.set(5, options.gemm_convolution() && !options.reference());
        options.set(9, options.fp16_accumulation() && options.fp16_math());

        // Mixed runs cooperative matrices with FP16 inputs and FP32 accumulation.
        let matrix = options.cooperative_matrix()
            && options.fp16_storage()
            && context
                .supports_fp16_matrix(selected, 16, false)
                .map_err(vk_err)?;
        options.set(6, matrix);
        options.set(7, options.coopmat_convolution() && matrix);
        options.set(8, options.coopmat_halo() && matrix);
        let half_matrix = options.fp16_accumulation()
            && options.coopmat_convolution()
            && half_matrix_supported(&context, selected, 16)?;
        options.set(10, half_matrix);

        context
            .open_device(
                selected,
                options.fp16_storage(),
                fp16_math || options.fp16_storage(),
                options.cooperative_matrix(),
            )
            .map_err(vk_err)?;
        let device_description = format!(
            "{} / {} {}",
            device.device_name, device.driver_name, device.driver_info
        );
        let limits = context.limits;
        let weight_precision = if options.fp16_math() {
            WeightPrecision::Fp16
        } else if options.fp16_storage() {
            WeightPrecision::Fp16WeightsFp32Bias
        } else {
            WeightPrecision::Fp32
        };
        let matrix_shared = if options.coopmat_halo() {
            limits.max_compute_shared_memory_size
        } else {
            0
        };
        let mut model = build_model(weight_precision, matrix_shared)?;
        let required_wg = model.min_workgroup_size.max(128);
        if limits.max_compute_work_group_invocations < required_wg
            || limits.max_compute_work_group_size[0] < required_wg
            || limits.max_push_constants_size < size_of::<Push>() as u32
            || limits.max_per_stage_descriptor_storage_buffers
                < if options.fp16_storage() { 3 } else { 2 }
        {
            return Err(InferError::InvalidArgument(
                "Vulkan GPU does not meet NHWC compute limits".into(),
            ));
        }
        let mut winograd_weights = HashMap::new();
        if device.vendor_id == 0x106b
            && matches!(model.info.kernel, "gaterv3" | "figsr" | "smosr")
            && (model.info.kernel == "gaterv3" || device.driver_name == "MoltenVK")
            && options.fp16_math()
            && !options.cooperative_matrix()
            && !options.reference()
            && limits.max_compute_shared_memory_size
                >= match model.info.kernel {
                    "smosr" => 6144,
                    _ => 4096,
                }
        {
            let mut graph = Graph::new(1, model.silu_kind, model.silu_stage);
            (model.build_graph)(
                &mut graph,
                Tensor {
                    id: 0,
                    c: 3,
                    h: 128,
                    w: 128,
                    fp32: true,
                },
            );
            for step in &graph.steps {
                let p = step.push;
                if matches!(
                    step.kind,
                    StepKind::Conv {
                        fp32_out: false,
                        ..
                    }
                ) && p.kernel_size == 3
                    && match model.info.kernel {
                        "smosr" => p.channels[0] == 48,
                        _ => p.channels[0] == 32,
                    }
                    && p.channel_offset == 0
                    && match model.info.kernel {
                        "gaterv3" => p.output_channels == 32,
                        "figsr" => p.output_channels % 32 == 0,
                        _ => true,
                    }
                    && !winograd_weights.contains_key(&p.weights[0])
                {
                    let offset = align_up(model.weights.len(), 8);
                    let end = offset
                        + p.channels[0] as usize
                            * align_up(p.output_channels as usize, 32)
                            * 16
                            * 2;
                    if end > (limits.max_storage_buffer_range as usize).min(i32::MAX as usize) {
                        break;
                    }
                    let mut transformed = vec![0; end - offset];
                    if !transform_winograd_filters(
                        &model.weights[p.weights[0] as usize..],
                        &mut transformed,
                        p.channels[0] as usize,
                        p.output_channels as usize,
                    ) {
                        continue;
                    }
                    model.weights.resize(offset, 0);
                    model.weights.extend_from_slice(&transformed);
                    winograd_weights.insert(p.weights[0], offset as i32);
                }
            }
        }
        let weight_bytes = model.weights.len();
        if weight_bytes > limits.max_storage_buffer_range as usize {
            return Err(InferError::OutOfMemory(
                "Weights exceed the Vulkan storage buffer limit".into(),
            ));
        }

        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let src = vk::BufferUsageFlags::TRANSFER_SRC;
        let dst = vk::BufferUsageFlags::TRANSFER_DST;
        let weights = Buffer::allocate(&context, weight_bytes.max(4) as u64, storage | dst, false)
            .map_err(vk_err)?;
        if weight_bytes > 0 {
            let mut upload =
                Buffer::allocate(&context, weight_bytes as u64, src, true).map_err(vk_err)?;
            upload.mapped()[..weight_bytes].copy_from_slice(&model.weights);
            upload.flush().map_err(vk_err)?;
            let command = context.allocate_command().map_err(vk_err)?;
            let recorded = (|| {
                context.begin(command, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;
                let copy = [vk::BufferCopy::default().size(weight_bytes as u64)];
                let dev = context.device();
                unsafe { dev.cmd_copy_buffer(command, upload.handle, weights.handle, &copy) };
                context.barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                );
                unsafe { dev.end_command_buffer(command) }.check("Finish Vulkan weight upload")?;
                context.submit(command)
            })();
            context.free_command(command);
            recorded.map_err(vk_err)?;
        }

        let dev = context.device();
        let binding_count = if options.fp16_storage() { 3 } else { 2 };
        let bindings: Vec<_> = (0..binding_count)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let descriptor_layout = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .check("Create Vulkan descriptor layout")
        .map_err(vk_err)?;

        let mut session = Self {
            tiler: None,
            prepared: None,
            tile_models: Vec::new(),
            weights,
            winograd_weights,
            descriptor_layout,
            pipeline_layout: vk::PipelineLayout::null(),
            pipelines: [vk::Pipeline::null(); PIPELINE_COUNT],
            cache_status: CacheStatus::Disabled,
            cache_message: String::new(),
            extra_pipelines: Vec::with_capacity(model.extra_pipelines.len()),
            model,
            device_description,
            precision,
            timestamp_bits,
            options,
            context,
        };
        if let Some(dir) = config
            .cache_dir
            .as_deref()
            .filter(|d| !d.as_os_str().is_empty())
        {
            session.cache_status = match session.context.load_pipeline_cache(dir).map_err(vk_err)? {
                PipelineCacheLoad::Loaded => CacheStatus::Hit,
                PipelineCacheLoad::Missing => CacheStatus::Miss,
                PipelineCacheLoad::Rejected => CacheStatus::Rebuilt,
            };
        }
        session.build_pipelines().map_err(vk_err)?;
        session.save_pipeline_cache();
        Ok(session)
    }

    /// Saves newly compiled pipelines; a cache that grew after a hit counts as rebuilt.
    fn save_pipeline_cache(&mut self) {
        match self.context.save_pipeline_cache() {
            Ok(true) if self.cache_status == CacheStatus::Hit => {
                self.cache_status = CacheStatus::Rebuilt;
            }
            Ok(_) => {}
            Err(e) => {
                self.cache_status = CacheStatus::Unavailable;
                self.cache_message = e;
            }
        }
    }

    fn build_pipelines(&mut self) -> pemulih_gambar_vulkan::Result<()> {
        let context = &self.context;
        let device = context.device();
        let constants = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<Push>() as u32)];
        let layouts = [self.descriptor_layout];
        self.pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&constants),
                None,
            )
        }
        .check("Create Vulkan pipeline layout")?;

        let o = self.options;
        let mut build = |pipe: Pipe, code: &[u8], spec: Option<&vk::SpecializationInfo>| {
            let subgroup32 = matches!(
                pipe,
                Pipe::Coopmat32
                    | Pipe::Coopmat48
                    | Pipe::Coopmat64
                    | Pipe::Coopmat32Silu
                    | Pipe::Coopmat48Silu
                    | Pipe::Coopmat64Silu
                    | Pipe::Halo32
                    | Pipe::Halo48
                    | Pipe::Halo32Silu
                    | Pipe::Halo48Silu
                    | Pipe::Coopmat32Acc32
                    | Pipe::Coopmat48Acc32
                    | Pipe::Coopmat64Acc32
                    | Pipe::Coopmat32SiluAcc32
                    | Pipe::Coopmat48SiluAcc32
                    | Pipe::Coopmat64SiluAcc32
                    | Pipe::Halo32Acc32
                    | Pipe::Halo48Acc32
                    | Pipe::Halo32SiluAcc32
                    | Pipe::Halo48SiluAcc32
                    | Pipe::Coopmat32Fp32Out
                    | Pipe::Coopmat64Fp32Out
                    | Pipe::Halo16_32
                    | Pipe::Halo16_48
                    | Pipe::Halo16_32Silu
                    | Pipe::Halo16_48Silu
                    | Pipe::Halo16_32Acc32
                    | Pipe::Halo16_48Acc32
                    | Pipe::Halo16_32SiluAcc32
                    | Pipe::Halo16_48SiluAcc32
            );
            self.pipelines[pipe as usize] = context.create_pipeline(
                self.pipeline_layout,
                context.pipeline_cache,
                code,
                spec,
                subgroup32,
            )?;
            pemulih_gambar_vulkan::Result::Ok(())
        };

        let ops_code = if o.fp16_storage() {
            self.model.ops_shader_half
        } else {
            self.model.ops_shader
        };
        build(Pipe::Ops, ops_code, None)?;

        let conv_code = if o.fp16_math() {
            shaders::COMMON_CONV_HALF_BIAS
        } else if o.fp16_storage() {
            shaders::COMMON_CONV_HALF
        } else {
            shaders::COMMON_CONV
        };
        let entry1 = [vk::SpecializationMapEntry::default()
            .constant_id(1)
            .offset(0)
            .size(4)];
        let one_bytes = 1u32.to_ne_bytes();
        let spec_silu = vk::SpecializationInfo::default()
            .map_entries(&entry1)
            .data(&one_bytes);
        build(Pipe::Conv, conv_code, None)?;
        if o.fuse_silu() {
            build(Pipe::ConvSilu, conv_code, Some(&spec_silu))?;
        }

        if o.gemm_convolution() {
            let gemm_entries = [0u32, 1].map(|id| {
                vk::SpecializationMapEntry::default()
                    .constant_id(id)
                    .offset(id * 4)
                    .size(4)
            });
            let portable_half = o.fp16_accumulation() && !o.cooperative_matrix();
            let gemm_code = if !o.fp16_storage() {
                shaders::COMMON_CONV_FP32
            } else if !o.fp16_math() {
                shaders::COMMON_CONV_GEMM_MIXED
            } else if portable_half {
                shaders::COMMON_CONV_GEMM_FULL_HALF
            } else {
                shaders::COMMON_CONV_GEMM
            };
            for (i, &pipe) in GEMM_PIPES.iter().enumerate() {
                // BN=8 requires more than 32 KiB of shared memory in FP32.
                let bn = if !o.fp16_storage() && i % 4 == 0 {
                    16
                } else {
                    8u32 << (i % 4)
                };
                let silu = u32::from(i >= 4);
                if silu == 1 && !o.fuse_silu() {
                    continue;
                }
                let data: Vec<u8> = [bn, silu].iter().flat_map(|v| v.to_ne_bytes()).collect();
                let spec = vk::SpecializationInfo::default()
                    .map_entries(&gemm_entries)
                    .data(&data);
                build(pipe, gemm_code, Some(&spec))?;
            }
        }

        if !self.winograd_weights.is_empty() {
            let code = match (self.model.info.kernel, o.fp16_accumulation()) {
                ("smosr", true) => shaders::COMMON_WINOGRAD_48_FULL_HALF,
                ("smosr", false) => shaders::COMMON_WINOGRAD_48,
                ("figsr", true) => shaders::COMMON_WINOGRAD_WIDE_FULL_HALF,
                ("figsr", false) => shaders::COMMON_WINOGRAD_WIDE,
                (_, true) => shaders::COMMON_WINOGRAD_FULL_HALF,
                (_, false) => shaders::COMMON_WINOGRAD,
            };
            build(Pipe::Winograd, code, None)?;
            if o.fuse_silu() {
                build(Pipe::WinogradSilu, code, Some(&spec_silu))?;
            }
            if self.model.info.kernel == "gaterv3" {
                let span_code = if o.fp16_accumulation() {
                    shaders::COMMON_WINOGRAD_SPAN_FULL_HALF
                } else {
                    shaders::COMMON_WINOGRAD_SPAN
                };
                build(Pipe::WinogradSpan, span_code, None)?;
            }
        }

        if o.coopmat_convolution() {
            let coopmat_code = if o.coopmat_fp16_accumulation() {
                shaders::COMMON_CONV_COOPMAT_FULL_HALF
            } else if !o.fp16_math() {
                shaders::COMMON_CONV_COOPMAT_MIXED
            } else {
                shaders::COMMON_CONV_COOPMAT
            };
            let coopmat_entries = [1u32, 2, 3].map(|id| {
                vk::SpecializationMapEntry::default()
                    .constant_id(id)
                    .offset(4 * (id - 1))
                    .size(4)
            });
            let configs = [
                (Pipe::Coopmat32, 0u32, 32u32, 2u32),
                (Pipe::Coopmat48, 0, 48, 2),
                (Pipe::Coopmat64, 0, 64, coopmat_rows_64(o)),
                (Pipe::Coopmat32Silu, 1, 32, 2),
                (Pipe::Coopmat48Silu, 1, 48, 2),
                (Pipe::Coopmat64Silu, 1, 64, coopmat_rows_64(o)),
            ];
            for (pipe, silu, bn, tm) in configs {
                if silu == 1 && !o.fuse_silu() {
                    continue;
                }
                let data: Vec<u8> = [silu, bn, tm]
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect();
                let spec = vk::SpecializationInfo::default()
                    .map_entries(&coopmat_entries)
                    .data(&data);
                build(pipe, coopmat_code, Some(&spec))?;
            }
            if o.coopmat_fp16_accumulation() {
                let acc32_configs = [
                    (Pipe::Coopmat32Acc32, 0u32, 32u32, 2u32),
                    (Pipe::Coopmat48Acc32, 0, 48, 2),
                    (Pipe::Coopmat64Acc32, 0, 64, 2),
                    (Pipe::Coopmat32SiluAcc32, 1, 32, 2),
                    (Pipe::Coopmat48SiluAcc32, 1, 48, 2),
                    (Pipe::Coopmat64SiluAcc32, 1, 64, 2),
                ];
                for (pipe, silu, bn, tm) in acc32_configs {
                    if silu == 1 && !o.fuse_silu() {
                        continue;
                    }
                    let data: Vec<u8> = [silu, bn, tm]
                        .iter()
                        .flat_map(|v| v.to_ne_bytes())
                        .collect();
                    let spec = vk::SpecializationInfo::default()
                        .map_entries(&coopmat_entries)
                        .data(&data);
                    build(pipe, shaders::COMMON_CONV_COOPMAT, Some(&spec))?;
                }
            }
        }

        if o.coopmat_halo() {
            let halo_code = if o.coopmat_fp16_accumulation() {
                shaders::COMMON_CONV_COOPMAT_HALO_FULL_HALF
            } else if !o.fp16_math() {
                shaders::COMMON_CONV_COOPMAT_HALO_MIXED
            } else {
                shaders::COMMON_CONV_COOPMAT_HALO
            };
            let halo_entries = [1u32, 2].map(|id| {
                vk::SpecializationMapEntry::default()
                    .constant_id(id)
                    .offset(4 * (id - 1))
                    .size(4)
            });
            for (pipe, silu, bn) in [
                (Pipe::Halo32, 0u32, 32u32),
                (Pipe::Halo48, 0, 48),
                (Pipe::Halo64, 0, 64),
                (Pipe::Halo32Silu, 1, 32),
                (Pipe::Halo48Silu, 1, 48),
                (Pipe::Halo64Silu, 1, 64),
            ] {
                if silu == 1 && !o.fuse_silu() {
                    continue;
                }
                let data: Vec<u8> = [silu, bn].iter().flat_map(|v| v.to_ne_bytes()).collect();
                let spec = vk::SpecializationInfo::default()
                    .map_entries(&halo_entries)
                    .data(&data);
                build(pipe, halo_code, Some(&spec))?;
            }
            if o.coopmat_fp16_accumulation() {
                for (pipe, silu, bn) in [
                    (Pipe::Halo32Acc32, 0u32, 32u32),
                    (Pipe::Halo48Acc32, 0, 48),
                    (Pipe::Halo64Acc32, 0, 64),
                    (Pipe::Halo32SiluAcc32, 1, 32),
                    (Pipe::Halo48SiluAcc32, 1, 48),
                    (Pipe::Halo64SiluAcc32, 1, 64),
                ] {
                    if silu == 1 && !o.fuse_silu() {
                        continue;
                    }
                    let data: Vec<u8> = [silu, bn].iter().flat_map(|v| v.to_ne_bytes()).collect();
                    let spec = vk::SpecializationInfo::default()
                        .map_entries(&halo_entries)
                        .data(&data);
                    build(pipe, shaders::COMMON_CONV_COOPMAT_HALO, Some(&spec))?;
                }
            }
            let halo16_code = if o.coopmat_fp16_accumulation() {
                shaders::COMMON_CONV_COOPMAT_HALO16_FULL_HALF
            } else if !o.fp16_math() {
                shaders::COMMON_CONV_COOPMAT_HALO16_MIXED
            } else {
                shaders::COMMON_CONV_COOPMAT_HALO16
            };
            for (pipe, silu, bn) in [
                (Pipe::Halo16_32, 0u32, 32u32),
                (Pipe::Halo16_48, 0, 48),
                (Pipe::Halo16_64, 0, 64),
                (Pipe::Halo16_32Silu, 1, 32),
                (Pipe::Halo16_48Silu, 1, 48),
                (Pipe::Halo16_64Silu, 1, 64),
            ] {
                if silu == 1 && !o.fuse_silu() {
                    continue;
                }
                let data: Vec<u8> = [silu, bn].iter().flat_map(|v| v.to_ne_bytes()).collect();
                let spec = vk::SpecializationInfo::default()
                    .map_entries(&halo_entries)
                    .data(&data);
                build(pipe, halo16_code, Some(&spec))?;
            }
            if o.coopmat_fp16_accumulation() {
                for (pipe, silu, bn) in [
                    (Pipe::Halo16_32Acc32, 0u32, 32u32),
                    (Pipe::Halo16_48Acc32, 0, 48),
                    (Pipe::Halo16_64Acc32, 0, 64),
                    (Pipe::Halo16_32SiluAcc32, 1, 32),
                    (Pipe::Halo16_48SiluAcc32, 1, 48),
                    (Pipe::Halo16_64SiluAcc32, 1, 64),
                ] {
                    if silu == 1 && !o.fuse_silu() {
                        continue;
                    }
                    let data: Vec<u8> = [silu, bn].iter().flat_map(|v| v.to_ne_bytes()).collect();
                    let spec = vk::SpecializationInfo::default()
                        .map_entries(&halo_entries)
                        .data(&data);
                    build(pipe, shaders::COMMON_CONV_COOPMAT_HALO16, Some(&spec))?;
                }
            }
        }

        if !o.fp16_storage() && !o.reference() {
            let fp32_halo_entries = [0u32, 1, 2].map(|id| {
                vk::SpecializationMapEntry::default()
                    .constant_id(id)
                    .offset(id * 4)
                    .size(4)
            });
            let allow_192 = context.limits.max_compute_work_group_invocations >= 192
                && context.limits.max_compute_work_group_size[0] >= 192;
            for (pipe, silu, bn, wg) in [
                (Pipe::Fp32Halo32, 0u32, 32u32, 128u32),
                (Pipe::Fp32Halo32Silu, 1, 32, 128),
                (Pipe::Fp32Halo48, 0, 48, 192),
                (Pipe::Fp32Halo48Silu, 1, 48, 192),
            ] {
                if (silu == 1 && !o.fuse_silu()) || (wg == 192 && !allow_192) {
                    continue;
                }
                let data: Vec<u8> = [wg, silu, bn]
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect();
                let spec = vk::SpecializationInfo::default()
                    .map_entries(&fp32_halo_entries)
                    .data(&data);
                build(pipe, shaders::COMMON_CONV_FP32_HALO, Some(&spec))?;
            }
        }

        if self.model.needs_fp32_conv_out && o.fp16_storage() {
            if o.gemm_convolution() {
                let gemm_entries = [0u32, 1].map(|id| {
                    vk::SpecializationMapEntry::default()
                        .constant_id(id)
                        .offset(id * 4)
                        .size(4)
                });
                let gemm_code = if o.fp16_math() {
                    shaders::COMMON_CONV_GEMM_HALF_OUT_FP32
                } else {
                    shaders::COMMON_CONV_GEMM_OUT_FP32
                };
                for (i, &pipe) in GEMM_FP32_OUT_PIPES.iter().enumerate() {
                    let bn = 8u32 << i;
                    let data: Vec<u8> = [bn, 0u32].iter().flat_map(|v| v.to_ne_bytes()).collect();
                    let spec = vk::SpecializationInfo::default()
                        .map_entries(&gemm_entries)
                        .data(&data);
                    build(pipe, gemm_code, Some(&spec))?;
                }
            }
            if o.coopmat_convolution() {
                let coopmat_entries = [1u32, 2, 3].map(|id| {
                    vk::SpecializationMapEntry::default()
                        .constant_id(id)
                        .offset(4 * (id - 1))
                        .size(4)
                });
                for (pipe, bn) in [
                    (Pipe::Coopmat32Fp32Out, 32u32),
                    (Pipe::Coopmat64Fp32Out, 64),
                ] {
                    let data: Vec<u8> = [0u32, bn, 2u32]
                        .iter()
                        .flat_map(|v| v.to_ne_bytes())
                        .collect();
                    let spec = vk::SpecializationInfo::default()
                        .map_entries(&coopmat_entries)
                        .data(&data);
                    build(pipe, shaders::COMMON_CONV_COOPMAT_OUT_FP32, Some(&spec))?;
                }
            }
        }

        self.extra_pipelines.clear();
        for extra in &self.model.extra_pipelines {
            let code = match extra.coopmat {
                Some(_) if !self.model.matrix => {
                    self.extra_pipelines.push(vk::Pipeline::null());
                    continue;
                }
                Some(half) if o.coopmat_fp16_accumulation() => half,
                _ if o.fp16_math() => extra.fp16,
                _ if o.fp16_storage() => extra.mixed,
                _ => extra.fp32,
            };
            let handle = context.create_pipeline(
                self.pipeline_layout,
                self.context.pipeline_cache,
                code,
                None,
                extra.coopmat.is_some(),
            )?;
            self.extra_pipelines.push(handle);
        }
        Ok(())
    }

    fn element_bytes(&self) -> usize {
        if self.options.fp16_storage() { 2 } else { 4 }
    }

    fn compile_graph(&self, shape: Shape) -> Result<CompiledGraph> {
        (self.model.check_shape)(shape)?;
        let [n, _, h, w] = shape.dimensions.map(|v| v as i32);
        let mut g = Graph::new(n, self.model.silu_kind, self.model.silu_stage);
        g.cooperative_matrix = self.model.matrix;
        g.half_accumulation = self.model.matrix && self.options.coopmat_fp16_accumulation();
        let input = Tensor {
            id: 0,
            c: 3,
            h,
            w,
            fp32: true,
        };
        let output = (self.model.build_graph)(&mut g, input);
        if self.model.info.kernel == "gaterv3" && !self.winograd_weights.is_empty() {
            let mut uses = vec![0usize; g.next_id];
            for step in &g.steps {
                for input in &step.inputs {
                    uses[input.id] += 1;
                }
            }
            let mut fused = Vec::with_capacity(g.steps.len());
            let mut i = 0;
            while i < g.steps.len() {
                let conv = &g.steps[i];
                if matches!(
                    conv.kind,
                    StepKind::Conv {
                        fp32_out: false,
                        ..
                    }
                ) && self.winograd_weights.contains_key(&conv.push.weights[0])
                    && let Some(next) = g.steps.get(i + 1)
                    && matches!(next.kind, StepKind::Custom { pipe: None, .. })
                    && next.push.kind == 11
                    && next.inputs.len() == 2
                    && next.inputs[0].id == conv.out.id
                    && uses[conv.out.id] == 1
                    && next.inputs[1].c == conv.out.c
                    && next.inputs[1].h == conv.out.h
                    && next.inputs[1].w == conv.out.w
                {
                    let mut step = conv.clone();
                    step.inputs.push(next.inputs[1]);
                    step.out = next.out;
                    step.push.scratch = 1;
                    fused.push(step);
                    i += 2;
                } else {
                    fused.push(conv.clone());
                    i += 1;
                }
            }
            g.steps = fused;
        }
        let compiled = g.finish(
            input,
            output,
            self.element_bytes(),
            self.options.fuse_silu(),
            self.precision != Precision::Fp32,
        )?;
        if compiled.total_bytes > self.context.limits.max_storage_buffer_range as usize
            || compiled.total_bytes > i32::MAX as usize
        {
            return Err(InferError::OutOfMemory(
                "Vulkan activations exceed the storage buffer limit; try a smaller tile or batch"
                    .into(),
            ));
        }
        Ok(compiled)
    }

    fn select_conv(&self, push: &Push, silu: bool, fp32_out: bool) -> (Pipe, i32) {
        let o = self.options;
        let cin = push.channels[0] - push.channel_offset;
        let cout = push.output_channels;
        let pixels = push.batch * push.h * push.w;
        if fp32_out && o.fp16_storage() && !o.reference() && cin % 4 == 0 && cout % 4 == 0 {
            if o.cooperative_matrix()
                && o.coopmat_convolution()
                && (push.kernel_size == 1 || push.kernel_size == 3)
            {
                if cout >= 64 {
                    return (
                        Pipe::Coopmat64Fp32Out,
                        ceil_div(pixels, 64) * ceil_div(cout, 64),
                    );
                }
                return (
                    Pipe::Coopmat32Fp32Out,
                    ceil_div(pixels, 128) * ceil_div(cout, 32),
                );
            }
            if (push.kernel_size == 1 || push.kernel_size == 3) && o.gemm_convolution() {
                return gemm_dispatch_from(&GEMM_FP32_OUT_PIPES, pixels, cout);
            }
        }
        if !o.reference() && cin % 4 == 0 && cout % 4 == 0 {
            if o.cooperative_matrix() {
                // Keep shallow/boundary layers (cin < 32 or cout < 32) on FP32 accumulation
                // even when fp16_accumulation=1 to preserve PSNR at minimal FLOP cost.
                let force_acc32 = o.coopmat_fp16_accumulation() && (cin < 32 || cout < 32);
                if push.kernel_size == 3 && o.coopmat_halo() && push.h >= 8 && push.w >= 16 {
                    // BN=64 cuts halo tile reloads in half under FP16 accumulation without spilling,
                    // whereas FP32 accumulation stays faster on BN=32/48.
                    let fp16_acc = o.coopmat_fp16_accumulation() && !force_acc32;
                    let bn_choice = if fp16_acc && cout >= 64 && (cout % 64 == 0 || cout % 48 != 0)
                    {
                        64
                    } else if cout % 48 == 0 {
                        48
                    } else {
                        32
                    };
                    let th16 = push.h >= 16;
                    let pipes = match (th16, force_acc32, bn_choice) {
                        (true, true, 64) => (Pipe::Halo16_64Acc32, Pipe::Halo16_64SiluAcc32, 64),
                        (true, true, 48) => (Pipe::Halo16_48Acc32, Pipe::Halo16_48SiluAcc32, 48),
                        (true, true, _) => (Pipe::Halo16_32Acc32, Pipe::Halo16_32SiluAcc32, 32),
                        (true, false, 64) => (Pipe::Halo16_64, Pipe::Halo16_64Silu, 64),
                        (true, false, 48) => (Pipe::Halo16_48, Pipe::Halo16_48Silu, 48),
                        (true, false, _) => (Pipe::Halo16_32, Pipe::Halo16_32Silu, 32),
                        (false, true, 64) => (Pipe::Halo64Acc32, Pipe::Halo64SiluAcc32, 64),
                        (false, true, 48) => (Pipe::Halo48Acc32, Pipe::Halo48SiluAcc32, 48),
                        (false, true, _) => (Pipe::Halo32Acc32, Pipe::Halo32SiluAcc32, 32),
                        (false, false, 64) => (Pipe::Halo64, Pipe::Halo64Silu, 64),
                        (false, false, 48) => (Pipe::Halo48, Pipe::Halo48Silu, 48),
                        (false, false, _) => (Pipe::Halo32, Pipe::Halo32Silu, 32),
                    };
                    let th = if th16 { 16 } else { 8 };
                    let groups = push.batch
                        * ceil_div(push.h, th)
                        * ceil_div(push.w, 16)
                        * ceil_div(cout, pipes.2);
                    return (if silu { pipes.1 } else { pipes.0 }, groups);
                }
                if (push.kernel_size == 1 || push.kernel_size == 3) && o.coopmat_convolution() {
                    if cout >= 64 && (cout % 64 == 0 || cout % 48 != 0) {
                        let pipe = match (force_acc32, silu) {
                            (true, true) => Pipe::Coopmat64SiluAcc32,
                            (true, false) => Pipe::Coopmat64Acc32,
                            (false, true) => Pipe::Coopmat64Silu,
                            (false, false) => Pipe::Coopmat64,
                        };
                        let rows = if force_acc32 { 2 } else { coopmat_rows_64(o) };
                        let tile = 32 * rows as i32;
                        return (pipe, ceil_div(pixels, tile) * ceil_div(cout, 64));
                    }
                    if cout % 48 == 0 {
                        let pipe = match (force_acc32, silu) {
                            (true, true) => Pipe::Coopmat48SiluAcc32,
                            (true, false) => Pipe::Coopmat48Acc32,
                            (false, true) => Pipe::Coopmat48Silu,
                            (false, false) => Pipe::Coopmat48,
                        };
                        return (pipe, ceil_div(pixels, 128) * ceil_div(cout, 48));
                    }
                    if cout == 32 {
                        let pipe = match (force_acc32, silu) {
                            (true, true) => Pipe::Coopmat32SiluAcc32,
                            (true, false) => Pipe::Coopmat32Acc32,
                            (false, true) => Pipe::Coopmat32Silu,
                            (false, false) => Pipe::Coopmat32,
                        };
                        return (pipe, ceil_div(pixels, 128));
                    }
                }
            }
            let fp32_aligned = o.fp16_storage()
                || (push.weights[0] % 16 == 0
                    && (push.weights[1] < 0 || push.weights[1] % 16 == 0));
            if !o.fp16_storage() && push.kernel_size == 3 && fp32_aligned {
                let allow_192 = self.context.limits.max_compute_work_group_invocations >= 192
                    && self.context.limits.max_compute_work_group_size[0] >= 192;
                let (pipe, bn) = if cout % 48 == 0 && allow_192 {
                    (
                        if silu {
                            Pipe::Fp32Halo48Silu
                        } else {
                            Pipe::Fp32Halo48
                        },
                        48,
                    )
                } else {
                    (
                        if silu {
                            Pipe::Fp32Halo32Silu
                        } else {
                            Pipe::Fp32Halo32
                        },
                        32,
                    )
                };
                let groups =
                    push.batch * ceil_div(push.h, 8) * ceil_div(push.w, 16) * ceil_div(cout, bn);
                return (pipe, groups);
            }
            if (push.kernel_size == 1 || push.kernel_size == 3)
                && o.gemm_convolution()
                && fp32_aligned
            {
                if !o.fp16_storage() && cout % 16 != 0 {
                    let pipe = if silu { Pipe::Gemm8Silu } else { Pipe::Gemm8 };
                    return (pipe, ceil_div(pixels, 256) * ceil_div(cout, 16));
                }
                return gemm_dispatch(pixels, cout, silu);
            }
        }
        let pipe = if silu { Pipe::ConvSilu } else { Pipe::Conv };
        (pipe, ceil_div(pixels, 32) * ceil_div(cout, 32))
    }

    fn prepare(&mut self, shape: Shape) -> Result<()> {
        if self.prepared.as_ref().is_some_and(|p| p.shape == shape) {
            return Ok(());
        }
        self.prepared = None;
        self.prepared = Some(self.record_shape(shape, self.options.profile())?);
        Ok(())
    }

    fn record_shape(&self, shape: Shape, profile: bool) -> Result<Prepared> {
        let compiled = self.compile_graph(shape)?;
        self.record(shape, compiled, profile).map_err(|e| match e {
            Recorded::Vulkan(e) => vk_err(e),
            Recorded::Infer(e) => e,
        })
    }

    fn record(
        &self,
        shape: Shape,
        compiled: CompiledGraph,
        profile: bool,
    ) -> std::result::Result<Prepared, Recorded> {
        let started = Instant::now();
        let context = &self.context;
        let device = context.device();
        let o = self.options;
        let bytes = compiled.total_bytes;

        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let arena = Buffer::allocate(context, bytes as u64, usage, false)?;
        let staging_bytes = compiled.in_rgb_bytes.max(compiled.out_rgb_bytes);
        let staging = Buffer::allocate(
            context,
            staging_bytes as u64,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            true,
        )?;
        let descriptor_count: u32 = if o.fp16_storage() { 3 } else { 2 };
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(descriptor_count)];
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .check("Create Vulkan descriptor pool")?;

        let mut plan = Prepared {
            device: device.clone(),
            pool: context.pool,
            shape,
            arena,
            staging,
            descriptor_pool,
            command: vk::CommandBuffer::null(),
            core: vk::CommandBuffer::null(),
            arena_bytes: bytes as u64,
            output_offset: compiled.output_offset,
            queries: vk::QueryPool::null(),
            dispatch_stages: Vec::new(),
            timestamps: Vec::new(),
            durations: vec![0; self.model.stage_names.len()],
            durations_valid: false,
            in_rgb_bytes: compiled.in_rgb_bytes,
            out_rgb_bytes: compiled.out_rgb_bytes,
            activation_bytes: compiled.activation_bytes,
            allocation_ms: 0.0,
            recording_ms: 0.0,
            dispatch_count: 0,
        };

        let layouts = [self.descriptor_layout];
        let set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(plan.descriptor_pool)
                    .set_layouts(&layouts),
            )
        }
        .check("Allocate Vulkan descriptor set")?[0];
        let infos = [
            [vk::DescriptorBufferInfo::default()
                .buffer(plan.arena.handle)
                .range(bytes as u64)],
            [vk::DescriptorBufferInfo::default()
                .buffer(self.weights.handle)
                .range(self.weights.bytes)],
            [vk::DescriptorBufferInfo::default()
                .buffer(plan.arena.handle)
                .range(bytes as u64)],
        ];
        let writes: Vec<_> = (0..descriptor_count as usize)
            .map(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&infos[i])
            })
            .collect();
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        plan.allocation_ms = started.elapsed().as_secs_f64() * 1000.0;

        let recording = Instant::now();
        let command = context.allocate_command()?;
        plan.command = command;
        context.begin(command, vk::CommandBufferUsageFlags::empty())?;
        if profile {
            let count = (compiled.steps.len() + 1) as u32;
            plan.queries = unsafe {
                device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(count),
                    None,
                )
            }
            .check("Create Vulkan timestamp pool")?;
            unsafe { device.cmd_reset_query_pool(command, plan.queries, 0, count) };
        }
        let input_copy = [vk::BufferCopy::default().size(compiled.in_rgb_bytes as u64)];
        unsafe {
            device.cmd_copy_buffer(command, plan.staging.handle, plan.arena.handle, &input_copy);
        }
        context.barrier(
            command,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
        );

        let primary = command;
        let core = context.allocate_secondary()?;
        plan.core = core;
        let inheritance = vk::CommandBufferInheritanceInfo::default();
        unsafe {
            device.begin_command_buffer(
                core,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)
                    .inheritance_info(&inheritance),
            )
        }
        .check("Begin Vulkan secondary command buffer")?;
        unsafe {
            device.cmd_bind_descriptor_sets(
                core,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[set],
                &[],
            );
            if plan.queries != vk::QueryPool::null() {
                device.cmd_write_timestamp(
                    core,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    plan.queries,
                    0,
                );
            }
        }

        let rw = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        for step in &compiled.steps {
            let mut push = step.push;
            let (pipeline, groups) = match step.kind {
                StepKind::Conv { silu, fp32_out } => {
                    let (pipe, groups) = if !fp32_out
                        && push.kernel_size == 3
                        && match self.model.info.kernel {
                            "smosr" => push.channels[0] == 48,
                            _ => push.channels[0] == 32,
                        }
                        && push.channel_offset == 0
                        && match self.model.info.kernel {
                            "gaterv3" => push.output_channels == 32,
                            "figsr" => push.output_channels % 32 == 0,
                            _ => true,
                        }
                        && self.winograd_weights.contains_key(&push.weights[0])
                    {
                        push.weights[0] = self.winograd_weights[&push.weights[0]];
                        (
                            if push.scratch == 1 {
                                Pipe::WinogradSpan
                            } else if silu {
                                Pipe::WinogradSilu
                            } else {
                                Pipe::Winograd
                            },
                            ceil_div(push.batch * ceil_div(push.h, 2) * ceil_div(push.w, 2), 4)
                                * ceil_div(push.output_channels, 32),
                        )
                    } else {
                        self.select_conv(&push, silu, fp32_out)
                    };
                    (self.pipelines[pipe as usize], groups)
                }
                StepKind::Custom { pipe, work } => {
                    let pixels = step.push.batch * step.push.h * step.push.w;
                    let groups = match work {
                        WorkSize::Pixels => ceil_div(pixels, 64),
                        WorkSize::Elements => {
                            let elems = pixels * step.push.output_channels;
                            let items = if o.fp16_storage() && step.push.output_channels % 4 == 0 {
                                elems / 4
                            } else {
                                elems
                            };
                            ceil_div(items, 64)
                        }
                        WorkSize::PlanarRgbElements => ceil_div(pixels * 3, 64),
                        WorkSize::Groups(groups) => groups,
                    };
                    let handle = match pipe {
                        Some(idx) => self.extra_pipelines[idx],
                        None => self.pipelines[Pipe::Ops as usize],
                    };
                    (handle, groups)
                }
                StepKind::Alloc => unreachable!("dropped when the graph was compiled"),
            };
            unsafe {
                device.cmd_bind_pipeline(core, vk::PipelineBindPoint::COMPUTE, pipeline);
                device.cmd_push_constants(
                    core,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push.bytes(),
                );
            }
            context.dispatch(core, groups as u32)?;
            plan.dispatch_count += 1;
            context.barrier(
                core,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                rw,
                rw,
            );
            if plan.queries != vk::QueryPool::null() {
                plan.dispatch_stages.push(step.stage);
                unsafe {
                    device.cmd_write_timestamp(
                        core,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        plan.queries,
                        plan.dispatch_count as u32,
                    );
                }
            }
        }

        unsafe { device.end_command_buffer(core) }
            .check("Finish Vulkan secondary command buffer")?;
        unsafe { device.cmd_execute_commands(primary, &[plan.core]) };
        context.barrier(
            primary,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        );
        let output_copy = [vk::BufferCopy::default()
            .src_offset(compiled.output_offset)
            .dst_offset(0)
            .size(compiled.out_rgb_bytes as u64)];
        unsafe {
            device.cmd_copy_buffer(
                primary,
                plan.arena.handle,
                plan.staging.handle,
                &output_copy,
            );
        }
        context.barrier(
            primary,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::HOST_READ,
        );
        unsafe { device.end_command_buffer(primary) }.check("Finish Vulkan command buffer")?;
        if plan.queries != vk::QueryPool::null() {
            plan.timestamps = vec![0; plan.dispatch_count as usize + 1];
        }
        plan.recording_ms = recording.elapsed().as_secs_f64() * 1000.0;
        Ok(plan)
    }
}

enum Recorded {
    Vulkan(VulkanError),
    Infer(InferError),
}

impl From<VulkanError> for Recorded {
    fn from(e: VulkanError) -> Self {
        Self::Vulkan(e)
    }
}

impl From<InferError> for Recorded {
    fn from(e: InferError) -> Self {
        Self::Infer(e)
    }
}

fn rgb_io(shape: Shape, bytes: u64) -> IoDesc {
    let tensor = |name| TensorDesc {
        name,
        shape,
        dtype: Dtype::Float32,
        bytes,
    };
    IoDesc {
        input: tensor("input"),
        output: tensor("output"),
    }
}

impl KernelSession for NhwcSession {
    fn model_info(&self) -> ModelInfo {
        self.model.info.clone()
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        self.model.constraints
    }

    fn tensors(&self) -> IoDesc {
        rgb_io(Shape::nchw(0, 3, 0, 0), 0)
    }

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        (self.model.check_shape)(shape)?;
        let [n, _, h, w] = shape.dimensions;
        let s = self.model.info.scale;
        let in_bytes = 12 * u64::from(n) * u64::from(h) * u64::from(w);
        let out_bytes = in_bytes * u64::from(s) * u64::from(s);
        Ok(IoDesc {
            input: TensorDesc {
                name: "input",
                shape,
                dtype: Dtype::Float32,
                bytes: in_bytes,
            },
            output: TensorDesc {
                name: "output",
                shape: Shape::nchw(n, 3, h * s, w * s),
                dtype: Dtype::Float32,
                bytes: out_bytes,
            },
        })
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let compiled = self.compile_graph(shape)?;
        let vram = self.context.vram_info();
        Ok(MemoryInfo {
            buffer_bytes: [
                self.weights.bytes,
                compiled.activation_bytes as u64,
                0,
                (compiled.in_rgb_bytes + compiled.out_rgb_bytes) as u64,
            ],
            device_free: vram.free_bytes,
            device_total: vram.total_bytes,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        self.prepare(shape)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let io = self.describe(shape)?;
        if io.input.bytes != input.len() as u64 || io.output.bytes != output.len() as u64 {
            return Err(InferError::InvalidArgument(
                "Invalid Vulkan host buffer sizes".into(),
            ));
        }
        self.prepare(shape)?;
        let timestamp_bits = self.timestamp_bits;
        let period = f64::from(self.context.limits.timestamp_period);
        let plan = self.prepared.as_mut().expect("prepare() records a plan");
        plan.staging.mapped()[..input.len()].copy_from_slice(input);
        plan.staging.flush().map_err(vk_err)?;
        let submitted = Instant::now();
        self.context.submit(plan.command).map_err(vk_err)?;
        if plan.queries != vk::QueryPool::null() {
            unsafe {
                plan.device.get_query_pool_results(
                    plan.queries,
                    0,
                    &mut plan.timestamps,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .check("Read Vulkan inference timestamps")
            .map_err(vk_err)?;
            let mask = u64::MAX >> (64 - timestamp_bits);
            let limit_ns = submitted.elapsed().as_secs_f64() * 1e9;
            plan.durations.fill(0);
            plan.durations_valid = true;
            let mut total_ns = 0.0;
            for (i, &stage) in plan.dispatch_stages.iter().enumerate() {
                let ticks = plan.timestamps[i + 1].wrapping_sub(plan.timestamps[i]) & mask;
                let ns = ticks as f64 * period;
                total_ns += ns;
                if total_ns > limit_ns {
                    plan.durations_valid = false;
                    plan.durations.fill(0);
                    break;
                }
                plan.durations[stage] += ns as i64;
            }
        }
        plan.staging.invalidate().map_err(vk_err)?;
        output.copy_from_slice(&plan.staging.mapped()[..output.len()]);
        Ok(())
    }

    fn run_tiled_native(
        &mut self,
        page: PageBuffers<'_>,
        options: TilingOptions,
        variable: bool,
    ) -> Result<()> {
        let PageBuffers {
            height,
            width,
            input,
            output,
        } = page;
        let page = plan_page(
            &*self,
            height,
            width,
            input.len(),
            output.len(),
            options,
            variable,
        )?;
        let mut shapes = Vec::new();
        for group in &page.plan.groups {
            if !shapes.contains(&group.shape) {
                shapes.push(group.shape);
            }
        }
        let profile = self.options.profile();
        if !profile {
            self.prepare(shapes[0])?;
        }
        let base_shape = self.prepared.as_ref().filter(|_| !profile).map(|p| p.shape);
        self.tile_models
            .retain(|p| Some(p.shape) != base_shape && shapes.contains(&p.shape));
        for &shape in &shapes {
            if Some(shape) != base_shape && !self.tile_models.iter().any(|p| p.shape == shape) {
                let recorded = self.record_shape(shape, false)?;
                self.tile_models.push(recorded);
            }
        }
        let base = self.prepared.as_ref().filter(|_| !profile);
        let models: Vec<ModelBatch> = shapes
            .iter()
            .map(|&shape| {
                let p = base
                    .into_iter()
                    .chain(&self.tile_models)
                    .find(|p| p.shape == shape)
                    .expect("recorded above");
                ModelBatch {
                    shape,
                    command: p.core,
                    arena: p.arena.handle,
                    arena_bytes: p.arena_bytes,
                    input_offset: 0,
                    output_offset: p.output_offset,
                    tile_h: narrow(shape.dimensions[2], "tile height").unwrap_or(0),
                    tile_w: narrow(shape.dimensions[3], "tile width").unwrap_or(0),
                }
            })
            .collect();
        if self.tiler.is_none() {
            self.tiler = Some(VulkanTiler::new(&self.context)?);
            self.save_pipeline_cache();
        }
        let tiler = self.tiler.as_mut().expect("created above");
        tiler.run(&self.context, &page, &models, input, output)
    }

    #[cfg(feature = "cuda")]
    fn enqueue_device(&mut self, _: Shape, _: u64, _: u64, _: CUstream) -> Result<()> {
        Err(InferError::Unimplemented(
            "CUDA device pointers on a Vulkan session; use host input",
        ))
    }

    fn session_info(&self) -> SessionInfo {
        let mut info = SessionInfo {
            cache_status: self.cache_status,
            buffer_bytes: [self.weights.bytes, 0, 0, 0],
            ..Default::default()
        };
        if let Some(plan) = &self.prepared {
            info.prepared_input = Some(plan.shape);
            info.buffer_bytes[1] = plan.activation_bytes as u64;
            info.buffer_bytes[3] =
                (plan.in_rgb_bytes + plan.out_rgb_bytes) as u64 + plan.staging.bytes;
            info.shape_setup_ms[0] = plan.allocation_ms;
            info.shape_setup_ms[3] = plan.recording_ms;
        }
        info
    }

    fn cache_message(&self) -> &str {
        &self.cache_message
    }

    fn kernel_message(&self) -> String {
        let mode = if self.options.fp16_math() {
            if self.options.coopmat_fp16_accumulation() {
                "FP16 (coopmat fp16_accum)"
            } else if self.options.cooperative_matrix() {
                "FP16 (coopmat)"
            } else {
                "FP16 (gemm)"
            }
        } else if self.options.cooperative_matrix() {
            "mixed (coopmat, FP32 accumulation)"
        } else if self.options.fp16_storage() {
            "mixed (FP16 storage, FP32 math)"
        } else {
            "FP32"
        };
        format!("vulkan: {} ({mode})", self.device_description)
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        let plan = self.prepared.as_ref();
        let mut out = vec![("dispatches", plan.map_or(0, |p| p.dispatch_count))];
        if self.options.profile() {
            out.push((
                "gpu_timestamps_valid",
                i64::from(plan.is_some_and(|p| p.durations_valid)),
            ));
            for (i, &name) in self.model.stage_names.iter().enumerate() {
                out.push((name, plan.map_or(0, |p| p.durations[i])));
            }
        }
        for (i, &name) in OPTION_NAMES.iter().enumerate() {
            out.push((name, i64::from(self.options.values[i])));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn winograd_transforms_center_tap() {
        let mut source = vec![0; 32 * 32 * 9 * 2];
        source[4 * 32 * 2..4 * 32 * 2 + 2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        let mut output = vec![0; 32 * 32 * 16 * 2];
        assert!(super::transform_winograd_filters(
            &source,
            &mut output,
            32,
            32
        ));
        let expected = [0.0, 0.5, -0.5, 0.0];
        for y in 0..4 {
            for x in 0..4 {
                let index = ((y * 32 * 32) * 4 + x) * 2;
                let value = half::f16::from_le_bytes([output[index], output[index + 1]]).to_f32();
                assert_eq!(value, expected[y] * expected[x]);
            }
        }
    }

    #[test]
    fn winograd_transform_packs_output_blocks() {
        let mut source = vec![0; 64 * 32 * 9 * 2];
        let center = (32 * 9 * 32 + 4 * 32) * 2;
        source[center..center + 2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        let mut output = vec![0; 64 * 32 * 16 * 2];
        assert!(super::transform_winograd_filters(
            &source,
            &mut output,
            32,
            64
        ));
        let index = (4 * 32 * 32 + 32 * 32) * 4 * 2 + 2;
        assert_eq!(
            half::f16::from_le_bytes([output[index], output[index + 1]]).to_f32(),
            0.25
        );
        assert!(output[..4 * 32 * 32 * 4 * 2].iter().all(|&byte| byte == 0));
    }

    #[test]
    fn winograd_transform_pads_48_channel_output() {
        let mut source = vec![0; 48 * 48 * 9 * 2];
        let center = (47 * 9 * 48 + 4 * 48 + 47) * 2;
        source[center..center + 2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        let mut output = vec![0; 64 * 48 * 16 * 2];
        assert!(super::transform_winograd_filters(
            &source,
            &mut output,
            48,
            48
        ));
        let index = (((5 * 48 + 47) * 32 + 15) * 4 + 1) * 2;
        assert_eq!(
            half::f16::from_le_bytes([output[index], output[index + 1]]).to_f32(),
            0.25
        );
        let padded = (((5 * 48 + 47) * 32 + 16) * 4 + 1) * 2;
        assert_eq!(&output[padded..padded + 2], &[0, 0]);
    }

    #[test]
    fn winograd_rejects_overflowed_weights() {
        let value = half::f16::from_f32(65504.0).to_le_bytes();
        let source: Vec<u8> = value.into_iter().cycle().take(32 * 32 * 9 * 2).collect();
        let mut output = vec![0; 32 * 32 * 16 * 2];
        assert!(!super::transform_winograd_filters(
            &source,
            &mut output,
            32,
            32
        ));
    }
    use super::*;

    #[test]
    fn options_validate_public_and_opt_in() {
        let mut config = SessionOptions::default();
        let defaults = Options::read(&config).unwrap();
        assert!(!defaults.reference());
        assert!(!defaults.fp16_accumulation());
        assert!(defaults.cooperative_matrix());
        assert!(defaults.coopmat_halo());

        config.kernel_options.insert("fp16_accumulation".into(), 1);
        assert!(Options::read(&config).unwrap().fp16_accumulation());

        config.kernel_options.clear();
        config.kernel_options.insert("gemm_convolution".into(), 0);
        assert!(Options::read(&config).is_err());
    }

    #[test]
    fn gemm_dispatch_selects_widest_aligned_tile() {
        assert_eq!(gemm_dispatch(128, 96, false), (Pipe::Gemm32, 3));
        assert_eq!(gemm_dispatch(64, 48, true), (Pipe::Gemm16Silu, 3));
        assert_eq!(gemm_dispatch(256, 16, false), (Pipe::Gemm16, 1));
        assert_eq!(gemm_dispatch(512, 8, false), (Pipe::Gemm8, 1));
    }

    #[test]
    fn graph_fuses_conv_silu_and_reuses_dead_arena_ranges() {
        let mut g = Graph::new(1, Some(2), 1);
        let inp = Tensor {
            id: 0,
            c: 3,
            h: 4,
            w: 4,
            fp32: true,
        };
        let a = g.conv(inp, 16, 3, 0, Some(64), 0);
        let b = g.silu(a);
        let c = g.conv(b, 16, 3, 128, Some(192), 0);
        let out = g.custom(5, &[c], 3, 8, 8, WorkSize::PlanarRgbElements, 2, |_| {});
        let compiled = g.finish(inp, out, 2, true, true).unwrap();
        // Fused Conv+Silu removes one step: 3 steps remain instead of 4.
        assert_eq!(compiled.steps.len(), 3);
        assert!(matches!(
            compiled.steps[0].kind,
            StepKind::Conv {
                silu: true,
                fp32_out: false
            }
        ));
        assert_ne!(
            compiled.steps[0].push.output_offset,
            compiled.steps[1].push.output_offset
        );
        // Planar output is placed after the NHWC arena, 16-byte aligned.
        assert_eq!(compiled.output_offset % 16, 0);
        assert_eq!(
            compiled.steps[2].push.output_offset,
            (compiled.output_offset / 4) as i32
        );
    }
}
