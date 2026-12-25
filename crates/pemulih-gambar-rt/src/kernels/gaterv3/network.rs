//! GateRV3 model description: schedule ops, tensor geometry, arena layout and fusion-site discovery.

pub(super) use pemulih_gambar_common::GateRV3Op as OpKind;
use pemulih_gambar_common::binary::BinaryReader;
use std::borrow::Cow;

use half::f16;
use pemulih_gambar_common::{Digest, ModelPackage};

use crate::error::{InferError, Result, narrow};

#[derive(Clone, Copy, Default)]
pub(super) struct TensorSpec {
    level: i32,
    pub(super) channels: i32,
}

#[derive(Clone, Copy, Default)]
pub(super) struct TensorGeom {
    pub(super) h: i32,
    pub(super) w: i32,
    pub(super) c: i32,
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    pub(super) offset: i32,
}

impl TensorGeom {
    pub(super) const fn pixels(self) -> i32 {
        self.h * self.w
    }

    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(super) const fn elements(self) -> i32 {
        self.pixels() * self.c
    }
}

#[derive(Clone, Copy)]
pub(super) struct Op {
    pub(super) kind: OpKind,
    pub(super) out: i32,
    pub(super) input: [i32; 4],
    pub(super) weight: [i32; 3],
    pub(super) x: i32,
    pub(super) y: i32,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct GateShape {
    pub(super) n: i32,
    pub(super) h: i32,
    pub(super) w: i32,
}

impl GateShape {
    /// Guarantees `n > 0` and `0 < h, w <= i32::MAX - 15`, so padding to a multiple of 16
    /// cannot overflow and every later `as usize` / `as u64` on these is non-negative.
    pub(super) fn checked_dims(n: u32, h: u32, w: u32) -> Result<Self> {
        let invalid = || {
            InferError::InvalidArgument(
                "Batch, height and width must be positive and fit native indexing".into(),
            )
        };
        let (Ok(n), Ok(h), Ok(w)) = (i32::try_from(n), i32::try_from(h), i32::try_from(w)) else {
            return Err(invalid());
        };
        if n == 0 || h == 0 || w == 0 || h > i32::MAX - 15 || w > i32::MAX - 15 {
            return Err(invalid());
        }
        Ok(Self { n, h, w })
    }

    pub(super) const fn padded(self, alignment: i32) -> Self {
        let round_up = alignment - 1;
        Self {
            n: self.n,
            h: (self.h + round_up) / alignment * alignment,
            w: (self.w + round_up) / alignment * alignment,
        }
    }

    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(super) const fn rgb_bytes(self, fp16: bool) -> u64 {
        (self.n as u64) * (self.h as u64) * (self.w as u64) * 3 * if fp16 { 2 } else { 4 }
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
pub(super) struct ResolvedModel {
    pub(super) tensors: Vec<TensorGeom>,
    pub(super) arena_bytes: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) alias_target: Vec<i32>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) conv_ld_in: Vec<i32>,
    pub(super) fused_concat: Vec<bool>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) inplace_inception: Vec<bool>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) skip_alloc: Vec<bool>,
}

pub(super) struct ModelFile {
    specs: Vec<TensorSpec>,
    last_use: Vec<usize>,
    padding_alignment: i32,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) content_digest: Digest,
    pub(super) weight_bytes: usize,
    pub(super) ops: Vec<Op>,
}

impl ModelFile {
    pub(super) fn parse(package: &ModelPackage) -> Result<Self> {
        if !matches!(package.schema, 1 | 2) {
            return Err(InferError::InvalidArgument(
                "Unsupported GateRV3 model payload version".into(),
            ));
        }
        let architecture = package.section(1);
        let schedule = package.section(2);
        let weights = package.section(3);
        // Schema 2 stores FP32 weights at twice the schedule's FP16-layout offsets.
        let layout_bytes = if package.schema == 2 {
            weights.len() / 2
        } else {
            weights.len()
        };
        let checkpoint = package.section(4);
        if architecture.len() != 32 || (!checkpoint.is_empty() && checkpoint.len() != 32) {
            return Err(InferError::InvalidArgument(
                "Invalid GateRV3 model metadata size".into(),
            ));
        }
        let mut reader = BinaryReader::new(architecture);
        let input_channels = reader.read_u32()?;
        let scale = reader.read_u32()?;
        let height_alignment = reader.read_u32()?;
        let width_alignment = reader.read_u32()?;
        let base_channels = reader.read_u32()?;
        let output_channels = reader.read_u32()?;
        if input_channels != 3
            || output_channels != 3
            || scale != 1
            || base_channels != 32
            || (height_alignment != 8 && height_alignment != 16)
            || height_alignment != width_alignment
        {
            return Err(InferError::InvalidArgument(
                "Unsupported GateRV3 model architecture or padding alignment".into(),
            ));
        }
        let padding_alignment = narrow::<u32, i32>(height_alignment, "GateRV3 padding alignment")?;
        let tensors = reader.read_u32()? as usize;
        let operations = reader.read_u32()? as usize;
        if !(2..=2000).contains(&operations)
            || tensors != operations + 1
            || schedule.len() != tensors * 8 + operations * 44
            || layout_bytes == 0
            || layout_bytes > (256usize << 20)
            || (package.schema == 2 && !weights.len().is_multiple_of(4))
        {
            return Err(InferError::InvalidArgument(
                "Invalid GateRV3 execution data or weights".into(),
            ));
        }

        let mut sr = BinaryReader::new(schedule);
        let mut specs = Vec::with_capacity(tensors);
        for _ in 0..tensors {
            specs.push(TensorSpec {
                level: sr.read_i32()?,
                channels: sr.read_i32()?,
            });
        }
        let mut ops = Vec::with_capacity(operations);
        for i in 0..operations {
            let kind_raw = sr.read_i32()?;
            let kind = OpKind::from_i32(kind_raw).ok_or_else(|| {
                InferError::InvalidArgument(format!("Invalid native model operation {i}"))
            })?;
            let out = sr.read_i32()?;
            let input = [
                sr.read_i32()?,
                sr.read_i32()?,
                sr.read_i32()?,
                sr.read_i32()?,
            ];
            let weight = [sr.read_i32()?, sr.read_i32()?, sr.read_i32()?];
            let x = sr.read_i32()?;
            let y = sr.read_i32()?;
            ops.push(Op {
                kind,
                out,
                input,
                weight,
                x,
                y,
            });
        }

        let deepest_level = if padding_alignment == 8 { 3 } else { 4 };
        let mut max_level = 0i32;
        for spec in &specs {
            if spec.level < -1 || spec.level > deepest_level || !(1..=2560).contains(&spec.channels)
            {
                return Err(InferError::InvalidArgument(
                    "Invalid GateRV3 tensor description".into(),
                ));
            }
            max_level = max_level.max(spec.level);
        }
        if max_level != deepest_level {
            return Err(InferError::InvalidArgument(
                "GateRV3 padding alignment does not match the schedule depth".into(),
            ));
        }
        let [first, .., last] = specs.as_slice() else {
            return Err(InferError::InvalidArgument(
                "Invalid GateRV3 RGB shape".into(),
            ));
        };
        for spec in [*first, *last] {
            if spec.level != 0 || spec.channels != 3 {
                return Err(InferError::InvalidArgument(
                    "Invalid GateRV3 RGB shape".into(),
                ));
            }
        }

        let mut model = Self {
            specs,
            last_use: Vec::new(),
            padding_alignment,
            content_digest: package.digest,
            weight_bytes: layout_bytes,
            ops,
        };
        let test_tensors = model.tensor_shapes(GateShape {
            n: 1,
            h: 128,
            w: 128,
        })?;
        model.validate(&test_tensors)?;
        Ok(model)
    }

    /// Weights in the schedule's layout: FP16, except the attention temperatures and the
    /// output gamma copy that the schedule stores in FP32.
    pub(super) fn weights_fp16<'a>(&self, package: &'a ModelPackage) -> Cow<'a, [u8]> {
        let source = package.section(3);
        if package.schema == 1 {
            return Cow::Borrowed(source);
        }
        let mut out = vec![0u8; self.weight_bytes];
        for (pair, wide) in out
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(source.as_chunks::<4>().0)
        {
            *pair = f16::from_f32(f32::from_le_bytes(*wide)).to_le_bytes();
        }
        for (start, end) in self.fp32_entries() {
            out[start..end].copy_from_slice(&source[2 * start..2 * start + (end - start)]);
        }
        Cow::Owned(out)
    }

    /// Every weight in FP32 at twice its schedule offset (schema 1 FP16 values are widened).
    pub(super) fn weights_fp32<'a>(&self, package: &'a ModelPackage) -> Cow<'a, [u8]> {
        let source = package.section(3);
        if package.schema == 2 {
            return Cow::Borrowed(source);
        }
        let mut out = vec![0u8; 2 * source.len()];
        for (wide, pair) in out
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(source.as_chunks::<2>().0)
        {
            *wide = f16::from_le_bytes(*pair).to_f32().to_le_bytes();
        }
        for (start, end) in self.fp32_entries() {
            let (wide, narrow) = (
                &mut out[2 * start..2 * start + (end - start)],
                &source[start..end],
            );
            wide.copy_from_slice(narrow);
        }
        Cow::Owned(out)
    }

    /// Byte ranges of the FP32 schedule entries, each up to the next entry (or the end).
    fn fp32_entries(&self) -> Vec<(usize, usize)> {
        let mut starts: Vec<usize> = self
            .ops
            .iter()
            .flat_map(|op| op.weight)
            .filter_map(|w| usize::try_from(w).ok())
            .collect();
        starts.sort_unstable();
        starts.dedup();
        self.ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::Attention | OpKind::Rgb))
            .filter_map(|op| usize::try_from(op.weight[0]).ok())
            .map(|start| {
                let end = starts
                    .iter()
                    .copied()
                    .find(|&s| s > start)
                    .unwrap_or(self.weight_bytes);
                (start, end)
            })
            .collect()
    }

    pub(super) fn tensor_shapes(&self, shape: GateShape) -> Result<Vec<TensorGeom>> {
        let mut tensors = Vec::with_capacity(self.specs.len());
        for spec in &self.specs {
            let h = if spec.level < 0 {
                1
            } else {
                shape.h >> spec.level
            };
            let w = if spec.level < 0 {
                1
            } else {
                shape.w >> spec.level
            };
            // Guarantees h, w > 0 and n * h * w * channels <= i32::MAX - 256, so every
            // pixel/element count derived from these tensors is a non-negative i32.
            let limit = (i32::MAX - 256) / spec.channels / shape.n;
            if h <= 0 || w <= 0 || h > limit / w {
                return Err(InferError::InvalidArgument(
                    "Requested shape exceeds native tensor indexing limits".into(),
                ));
            }
            tensors.push(TensorGeom {
                h,
                w,
                c: spec.channels,
                offset: -1,
            });
        }
        Ok(tensors)
    }

    pub(super) const fn padded(&self, shape: GateShape) -> GateShape {
        shape.padded(self.padding_alignment)
    }

    pub(super) fn check_shape(&self, shape: GateShape) -> Result<()> {
        let _ = self.tensor_shapes(shape)?;
        Ok(())
    }

    fn validate(&mut self, tensors: &[TensorGeom]) -> Result<()> {
        self.last_use.resize(tensors.len(), 0);
        let ops_len = self.ops.len();
        for i in 0..ops_len {
            let index: i32 = narrow(i, "GateRV3 operation index")?;
            let op = self.ops[i];
            let err = || InferError::InvalidArgument(format!("Invalid native model operation {i}"));
            let require = |cond: bool| if cond { Ok(()) } else { Err(err()) };

            require(op.out == index + 1 && op.input[0] >= 0)?;
            let mut ended = false;
            let mut count = 0usize;
            for id in op.input {
                // After this, every non-negative input id is at most `i`, a valid tensor index.
                require(id >= -1 && id <= index && (!ended || id == -1))?;
                ended |= id < 0;
                if id < 0 {
                    continue;
                }
                self.last_use[id as usize] = i;
                count += 1;
            }
            self.last_use[op.out as usize] = i;
            for id in op.weight {
                require(
                    id == -1 || (id >= 0 && id % 256 == 0 && (id as usize) < self.weight_bytes),
                )?;
            }

            let a = tensors[op.input[0] as usize];
            let y = tensors[op.out as usize];
            let b = tensors[if count > 1 {
                op.input[1] as usize
            } else {
                op.input[0] as usize
            }];
            let spatial = |x: TensorGeom, y: TensorGeom| x.h == y.h && x.w == y.w;
            let same = |x: TensorGeom, y: TensorGeom| spatial(x, y) && x.c == y.c;
            let check_weight = |slot: usize, size: usize, optional: bool| -> Result<()> {
                let offset = op.weight[slot];
                if offset < 0 {
                    require(optional)
                } else {
                    require(size <= self.weight_bytes - (offset as usize))
                }
            };
            let local_channels = |c: i32| matches!(c, 32 | 64 | 128 | 256);

            require(if i == 0 {
                op.kind == OpKind::Pack
            } else {
                op.kind != OpKind::Pack
            })?;
            require(if i + 1 == ops_len {
                op.kind == OpKind::Rgb
            } else {
                op.kind != OpKind::Rgb
            })?;

            match op.kind {
                OpKind::Pack => require(count == 1 && a.c == 3 && y.c == 8 && spatial(a, y))?,
                OpKind::Conv => {
                    require(
                        count == 1
                            && spatial(a, y)
                            && (op.x == 1 || op.x == 3)
                            && op.y >= 0
                            && op.y < a.c
                            && (op.x == 1 || op.y == 0)
                            && (a.c - op.y) % 8 == 0
                            && op.y % 8 == 0
                            && y.c % 8 == 0,
                    )?;
                    let w_sz = ((a.c - op.y) as usize)
                        * (y.c as usize)
                        * (op.x as usize)
                        * (op.x as usize)
                        * 2;
                    check_weight(0, w_sz, false)?;
                    check_weight(1, (y.c as usize) * 2, true)?;
                }
                OpKind::Rms => {
                    require(same(a, y) && (local_channels(y.c) || y.c == 512))?;
                    if count > 1 {
                        require(
                            i > 0
                                && op.input[0] as usize == i
                                && matches!(
                                    self.ops[i - 1].kind,
                                    OpKind::LocalSkip | OpKind::GlobalSkip
                                ),
                        )?;
                        let previous = self.ops[i - 1].input;
                        for j in 1..4 {
                            require(op.input[j] == previous[j - 1])?;
                        }
                    } else {
                        require(
                            i == 0
                                || !matches!(
                                    self.ops[i - 1].kind,
                                    OpKind::LocalSkip | OpKind::GlobalSkip
                                ),
                        )?;
                    }
                    check_weight(0, (y.c as usize) * 2, false)?;
                    check_weight(1, (y.c as usize) * 2, false)?;
                }
                OpKind::Local => {
                    require(count == 1 && spatial(a, y) && local_channels(y.c) && a.c == 2 * y.c)?;
                    check_weight(0, (y.c as usize) * 72, false)?;
                    check_weight(1, (y.c as usize) * 4, false)?;
                }
                OpKind::MeanProject => {
                    require(
                        count == 1 && y.h == 1 && y.w == 1 && local_channels(y.c) && a.c == y.c,
                    )?;
                    check_weight(0, (y.c as usize) * (y.c as usize) * 2, false)?;
                    check_weight(1, (y.c as usize) * 2, false)?;
                }
                OpKind::LocalSkip => {
                    require(
                        count == 3
                            && local_channels(y.c)
                            && same(a, y)
                            && same(tensors[op.input[2] as usize], y)
                            && b.h == 1
                            && b.w == 1
                            && b.c == y.c,
                    )?;
                    check_weight(0, (y.c as usize) * 2, false)?;
                }
                OpKind::Inception => {
                    let c = 2 * y.c / 3;
                    require(
                        count == 1
                            && spatial(a, y)
                            && local_channels(c)
                            && y.c == 3 * c / 2
                            && a.c == 2 * y.c,
                    )?;
                    check_weight(0, 31 * ((c / 8) as usize) * 2, false)?;
                    check_weight(1, 3 * ((c / 8) as usize) * 2, false)?;
                }
                OpKind::GlobalSkip => {
                    require(
                        (count == 1 || count == 2)
                            && same(a, y)
                            && (local_channels(y.c) || y.c == 512),
                    )?;
                    if count == 2 {
                        require(same(b, y))?;
                        check_weight(0, (y.c as usize) * 2, false)?;
                    }
                }
                OpKind::Shuffle => {
                    require(
                        count == 1
                            && op.x == 0
                            && a.h == y.h * 2
                            && a.w == y.w * 2
                            && y.c == a.c * 4,
                    )?;
                }
                OpKind::Concat => {
                    let mut channels = 0i32;
                    for j in 0..count {
                        let input = tensors[op.input[j] as usize];
                        require(spatial(input, y) && input.c % 8 == 0)?;
                        channels += input.c;
                    }
                    require(channels == y.c && count >= 2)?;
                }
                OpKind::Silu => require(count == 1 && same(a, y) && y.c % 2 == 0)?,
                OpKind::Span | OpKind::Add => {
                    require(count == 2 && same(a, y) && same(b, y) && y.c % 2 == 0)?
                }
                OpKind::Depthwise => {
                    require(count == 1 && spatial(a, y) && a.c == 2560 && y.c == 1536)?;
                    check_weight(0, 9 * 1536 * 2, false)?;
                    check_weight(1, 1536 * 2, false)?;
                }
                OpKind::Attention => {
                    require(count == 1 && spatial(a, y) && a.c == 1536 && y.c == 512)?;
                    check_weight(0, 16 * 4, true)?;
                }
                OpKind::Gate => {
                    require(
                        count == 2
                            && spatial(a, y)
                            && spatial(b, y)
                            && a.c == 2560
                            && b.c == 512
                            && y.c == 768,
                    )?;
                }
                OpKind::Rgb => {
                    require(
                        count == 2
                            && op.input[1] == 0
                            && spatial(a, y)
                            && same(b, y)
                            && a.c == 8
                            && y.c == 3,
                    )?;
                    check_weight(0, 4, false)?;
                    check_weight(1, 2, false)?;
                }
                OpKind::ShuffleConcat => {
                    require(
                        count == 2
                            && a.h * 2 == y.h
                            && a.w * 2 == y.w
                            && spatial(b, y)
                            && local_channels(y.c / 2)
                            && y.c == 2 * b.c
                            && a.c == 2 * y.c,
                    )?;
                }
            }
        }
        for i in 0..ops_len.saturating_sub(1) {
            if self.ops[i].kind == OpKind::Conv
                && self.ops[i].x == 3
                && self.ops[i + 1].kind == OpKind::Silu
            {
                let source = self.ops[i].input[0] as usize;
                self.last_use[source] = self.last_use[source].max(i + 1);
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(super) fn resolve(&self, shape: GateShape) -> Result<ResolvedModel> {
        self.resolve_with(shape, 2, true, true)
    }

    #[cfg(any(feature = "hip", feature = "vulkan", feature = "metal"))]
    pub(super) fn channels(&self, tensor: i32) -> i32 {
        self.specs[tensor as usize].channels
    }

    #[cfg(any(feature = "cuda", feature = "hip"))]
    /// Lays out the activation arena with `element_bytes` per value. `fuse` enables the
    /// concat→1×1 fusion; `inplace` additionally aliases Inception outputs over their
    /// inputs (CUDA only; other backends pass `false` for it).
    pub(super) fn resolve_with(
        &self,
        shape: GateShape,
        element_bytes: usize,
        fuse: bool,
        inplace: bool,
    ) -> Result<ResolvedModel> {
        let mut tensors = self.tensor_shapes(shape)?;
        let num_tensors = tensors.len();
        let tensor_count: i32 = narrow(num_tensors, "GateRV3 tensor count")?;
        let mut uses = vec![0i32; num_tensors];
        for op in &self.ops {
            for &id in &op.input {
                if id >= 0 {
                    uses[id as usize] += 1;
                }
            }
        }
        let mut effective_last = self.last_use.clone();
        let mut alias_target = vec![-1i32; num_tensors];
        let mut skip_alloc = vec![false; num_tensors];
        let mut fused_concat = vec![false; self.ops.len()];
        let mut inplace_inception = vec![false; self.ops.len()];
        let mut conv_ld_in: Vec<i32> = self
            .ops
            .iter()
            .map(|op| tensors[op.input[0] as usize].c)
            .collect();

        let fusion_ops = if fuse { self.ops.len() } else { 0 };
        for i in 0..fusion_ops.saturating_sub(1) {
            let cat = self.ops[i];
            let next = self.ops[i + 1];
            if cat.kind != OpKind::Concat
                || next.kind != OpKind::Conv
                || next.x != 1
                || next.y != 0
                || next.input[0] != cat.out
                || uses[cat.out as usize] != 1
            {
                continue;
            }
            let mut internal_inputs = true;
            for &id in &cat.input {
                if id == 0 || id >= tensor_count - 1 {
                    internal_inputs = false;
                }
            }
            if !internal_inputs {
                continue;
            }
            fused_concat[i] = true;
            skip_alloc[cat.out as usize] = true;
            for &id in &cat.input {
                if id >= 0 {
                    let uid = id as usize;
                    effective_last[uid] = effective_last[uid].max(i + 1);
                }
            }
        }

        for i in 0..if inplace { fusion_ops } else { 0 } {
            let op = self.ops[i];
            if op.kind != OpKind::Inception
                || op.input[1] >= 0
                || self.specs[op.out as usize].level != 0
            {
                continue;
            }
            let in_id = op.input[0];
            let out_id = op.out;
            if in_id <= 0
                || in_id + 1 >= tensor_count
                || uses[in_id as usize] != 1
                || effective_last[in_id as usize] != i
            {
                continue;
            }
            let mut conv_consumers_only = true;
            for &consumer in &self.ops[(i + 1)..] {
                for (slot, &cid) in consumer.input.iter().enumerate() {
                    if cid != out_id {
                        continue;
                    }
                    if slot != 0
                        || consumer.kind != OpKind::Conv
                        || consumer.x != 1
                        || consumer.y != 0
                        || consumer.input[1] >= 0
                    {
                        conv_consumers_only = false;
                    }
                }
            }
            if !conv_consumers_only {
                continue;
            }
            inplace_inception[i] = true;
            skip_alloc[out_id as usize] = true;
            alias_target[out_id as usize] = in_id;
            effective_last[in_id as usize] =
                effective_last[in_id as usize].max(effective_last[out_id as usize]);
            for c in (i + 1)..self.ops.len() {
                if self.ops[c].input[0] == out_id {
                    conv_ld_in[c] = tensors[in_id as usize].c;
                }
            }
        }

        #[derive(Clone, Copy)]
        struct Lifetime {
            id: usize,
            first: usize,
            last: usize,
            bytes: usize,
        }
        let mut lifetimes = Vec::new();
        for i in 1..(num_tensors - 1) {
            if skip_alloc[i] {
                continue;
            }
            let mut first = i - 1;
            if self.ops[first].kind == OpKind::Rms && self.ops[first].input[1] >= 0 {
                first -= 1;
            }
            let bytes = ((tensors[i].elements() as usize) * element_bytes + 255) & !255;
            lifetimes.push(Lifetime {
                id: i,
                first,
                last: effective_last[i],
                bytes,
            });
        }

        let pack_classic = || -> (Vec<i32>, usize) {
            let mut ordered = lifetimes.clone();
            ordered.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.first.cmp(&b.first)));
            let mut offsets = vec![0i32; num_tensors];
            let mut extent = 0usize;
            for idx in 0..ordered.len() {
                let cursor = ordered[idx];
                let mut conflicts: Vec<(usize, usize)> = Vec::new();
                for &other in &ordered[..idx] {
                    if cursor.first <= other.last && other.first <= cursor.last {
                        conflicts.push((offsets[other.id] as usize, other.bytes));
                    }
                }
                conflicts.sort_unstable();
                let mut offset = 0usize;
                for (start, bytes) in conflicts {
                    if offset + cursor.bytes <= start {
                        break;
                    }
                    offset = offset.max(start + bytes);
                }
                // -1 marks an offset beyond i32 range; `resolve` turns it into an error.
                offsets[cursor.id] = i32::try_from(offset).unwrap_or(-1);
                extent = extent.max(offset + cursor.bytes);
            }
            (offsets, extent)
        };

        let pack_bounded = || -> (Vec<i32>, usize) {
            let mut peak_live = 0usize;
            for step in 0..self.ops.len() {
                let live: usize = lifetimes
                    .iter()
                    .filter(|t| t.first <= step && step <= t.last)
                    .map(|t| t.bytes)
                    .sum();
                peak_live = peak_live.max(live);
            }
            let mut ordered = lifetimes.clone();
            ordered.sort_by(|a, b| {
                b.bytes.cmp(&a.bytes).then_with(|| {
                    let span_a = a.last - a.first;
                    let span_b = b.last - b.first;
                    span_b.cmp(&span_a).then_with(|| a.first.cmp(&b.first))
                })
            });
            let mut offsets = vec![0i32; num_tensors];
            let mut extent = 0usize;
            for idx in 0..ordered.len() {
                let cursor = ordered[idx];
                let mut conflicts: Vec<(usize, usize)> = Vec::new();
                for &other in &ordered[..idx] {
                    if cursor.first <= other.last && other.first <= cursor.last {
                        conflicts.push((offsets[other.id] as usize, other.bytes));
                    }
                }
                conflicts.sort_unstable();
                let mut gaps: Vec<(usize, usize)> = Vec::new();
                let mut off = 0usize;
                for (start, bytes) in conflicts {
                    if off + cursor.bytes <= start {
                        gaps.push((off, start));
                    }
                    off = off.max(start + bytes);
                }
                gaps.push((off, peak_live));
                let mut chosen = off;
                let mut placed_top = false;
                if cursor.bytes >= peak_live / 2 {
                    for &(lo, hi_raw) in gaps.iter().rev() {
                        let hi = hi_raw.min(peak_live);
                        if hi >= lo + cursor.bytes {
                            chosen = hi - cursor.bytes;
                            placed_top = true;
                            break;
                        }
                    }
                }
                if !placed_top {
                    for &(lo, hi) in &gaps {
                        if hi >= lo + cursor.bytes {
                            chosen = lo;
                            break;
                        }
                    }
                }
                offsets[cursor.id] = i32::try_from(chosen).unwrap_or(-1);
                extent = extent.max(chosen + cursor.bytes);
            }
            (offsets, extent)
        };

        let (classic_offsets, classic_extent) = pack_classic();
        let (bounded_offsets, bounded_extent) = pack_bounded();
        let (chosen_offsets, extent) = if bounded_extent < classic_extent {
            (bounded_offsets, bounded_extent)
        } else {
            (classic_offsets, classic_extent)
        };

        for t in &lifetimes {
            if chosen_offsets[t.id] < 0 {
                return Err(InferError::InvalidArgument(
                    "Requested shape exceeds native arena offset limits".into(),
                ));
            }
            tensors[t.id].offset = chosen_offsets[t.id];
        }
        for i in 1..(num_tensors - 1) {
            if alias_target[i] >= 0 {
                tensors[i].offset = tensors[alias_target[i] as usize].offset;
            }
        }
        Ok(ResolvedModel {
            tensors,
            arena_bytes: extent * (shape.n as usize),
            alias_target,
            conv_ld_in,
            fused_concat,
            inplace_inception,
            skip_alloc,
        })
    }
}
