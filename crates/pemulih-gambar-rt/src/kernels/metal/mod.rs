//! Shared Metal runtime helpers (push constants, precision, buffer management, Winograd packing).

pub(in crate::kernels) mod winograd;

use pemulih_gambar_common::Precision;
use pemulih_gambar_metal::{Buffer, MetalContext};

use crate::error::Result;

/// Push constants matching `Push` in `pemulih-gambar-metal/shaders/common/math.h` (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(in crate::kernels) struct Push {
    pub(in crate::kernels) offsets: [i32; 4],
    pub(in crate::kernels) channels: [i32; 4],
    pub(in crate::kernels) weights: [i32; 4],
    pub(in crate::kernels) output_offset: i32,
    pub(in crate::kernels) output_channels: i32,
    pub(in crate::kernels) h: i32,
    pub(in crate::kernels) w: i32,
    pub(in crate::kernels) batch: i32,
    pub(in crate::kernels) kind: i32,
    pub(in crate::kernels) input_h: i32,
    pub(in crate::kernels) input_w: i32,
    pub(in crate::kernels) kernel_size: i32,
    pub(in crate::kernels) channel_offset: i32,
    pub(in crate::kernels) mixed: i32,
    pub(in crate::kernels) scratch: i32,
    pub(in crate::kernels) more: [i32; 8],
}

const _: () = assert!(size_of::<Push>() == 128);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernels) enum MetalPrecision {
    Fp32,
    Mixed,
    Fp16,
}

impl MetalPrecision {
    pub(in crate::kernels) fn from_precision(precision: Precision) -> Self {
        match precision {
            Precision::Fp32 => Self::Fp32,
            Precision::Mixed => Self::Mixed,
            Precision::Fp16 => Self::Fp16,
        }
    }

    pub(in crate::kernels) fn element_bytes(self) -> usize {
        match self {
            Self::Fp32 => 4,
            Self::Mixed | Self::Fp16 => 2,
        }
    }

    pub(in crate::kernels) fn mixed_flag(self) -> i32 {
        match self {
            Self::Fp32 => 0,
            Self::Mixed | Self::Fp16 => 1,
        }
    }
}

pub(in crate::kernels) fn ensure_private_buffer(
    context: &MetalContext,
    slot: &mut Option<Buffer>,
    bytes: usize,
) -> Result<()> {
    if slot.as_ref().is_some_and(|b| b.len() >= bytes) {
        return Ok(());
    }
    *slot = None;
    *slot = Some(context.new_private_buffer(bytes.max(16))?);
    Ok(())
}

pub(in crate::kernels) fn ensure_buffer(
    context: &MetalContext,
    slot: &mut Option<Buffer>,
    bytes: usize,
) -> Result<()> {
    if slot.as_ref().is_some_and(|b| b.len() >= bytes) {
        return Ok(());
    }
    *slot = None;
    *slot = Some(context.new_buffer(bytes.max(16))?);
    Ok(())
}
