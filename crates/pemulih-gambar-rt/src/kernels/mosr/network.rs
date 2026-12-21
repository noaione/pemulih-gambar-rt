//! MoSR architecture metadata, device weight layout, and request shape checking.

#[cfg(feature = "cuda")]
use super::{MosrSession, THREADS};
use super::{RGB_LANES, lanes};
use crate::error::{InferError, Result, narrow};
#[cfg(feature = "cuda")]
use pemulih_gambar_common::Shape;
use pemulih_gambar_common::binary::BinaryReader;

pub(super) use pemulih_gambar_common::MosrUpsampler as UpsamplerKind;

#[derive(Clone, Copy, Default)]
pub(super) struct Architecture {
    // `scale`, `dim`, `hidden`, `kernel_size` and `dysample_groups` are small and positive
    // after `parse_architecture`, so they are `i32` for kernel arguments and `as usize` is safe.
    pub(super) scale: i32,
    pub(super) blocks: u32,
    pub(super) dim: i32,
    pub(super) hidden: i32,
    pub(super) kernel_size: i32,
    pub(super) upsampler: u32,
    pub(super) dysample_groups: i32,
}

impl Architecture {
    pub(super) const fn d(self) -> usize {
        self.dim as usize
    }

    pub(super) const fn hd(self) -> usize {
        self.hidden as usize
    }

    pub(super) const fn k(self) -> usize {
        self.kernel_size as usize
    }

    pub(super) const fn scale_u32(self) -> u32 {
        self.scale as u32
    }

    pub(super) const fn s(self) -> usize {
        self.scale as usize
    }

    pub(super) const fn groups(self) -> usize {
        self.dysample_groups as usize
    }

    pub(super) const fn offset_ch(self) -> usize {
        2 * self.groups() * self.s() * self.s()
    }

    pub(super) const fn gps_ensemble(self) -> usize {
        if self.upsampler == UpsamplerKind::Gps as u32 {
            8
        } else {
            1
        }
    }
}

pub(super) fn parse_architecture(section: &[u8]) -> Result<Architecture> {
    if section.len() != 40 {
        return Err(InferError::InvalidArgument(
            "Invalid MoSR model metadata size".into(),
        ));
    }
    let mut reader = BinaryReader::new(section);
    let input_channels = reader.read_u32()?;
    let output_channels = reader.read_u32()?;
    let scale = reader.read_u32()?;
    let blocks = reader.read_u32()?;
    let dim = reader.read_u32()?;
    let hidden = reader.read_u32()?;
    let kernel_size = reader.read_u32()?;
    let upsampler = reader.read_u32()?;
    let dysample_groups = reader.read_u32()?;
    // No flag bits are defined; any non-zero value is an unsupported model.
    let flags = reader.read_u32()?;
    let mut valid = input_channels == 3
        && output_channels == 3
        && (1..=8).contains(&scale)
        && (1..=64).contains(&blocks)
        && (16..=256).contains(&dim)
        && dim.is_multiple_of(8)
        && hidden >= dim
        && hidden <= 4 * dim
        && (kernel_size % 2) == 1
        && (1..=31).contains(&kernel_size)
        && upsampler <= UpsamplerKind::Dys as u32
        && flags == 0;
    if upsampler == UpsamplerKind::Dys as u32 {
        valid = valid && scale >= 2 && dysample_groups > 0 && dim.is_multiple_of(dysample_groups);
    } else {
        valid = valid && dysample_groups == 0;
    }
    if !valid {
        return Err(InferError::InvalidArgument(
            "Unsupported MoSR model architecture".into(),
        ));
    }
    // Every value is bounded by the checks above (groups divides dim), so these cannot fail.
    Ok(Architecture {
        scale: narrow(scale, "MoSR scale")?,
        blocks,
        dim: narrow(dim, "MoSR dim")?,
        hidden: narrow(hidden, "MoSR hidden size")?,
        kernel_size: narrow(kernel_size, "MoSR kernel size")?,
        upsampler,
        dysample_groups: narrow(dysample_groups, "MoSR DySample groups")?,
    })
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct MosrShape {
    pub(super) n: i32,
    pub(super) h: i32,
    pub(super) w: i32,
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl MosrShape {
    // `checked_shape` guarantees n, h, w > 0 and n * h * w * max_ch <= i32::MAX, so the
    // `i32` product cannot overflow and the sign-losing cast below is exact.
    pub(super) const fn pixels_i32(self) -> i32 {
        self.n * self.h * self.w
    }

    pub(super) const fn pixels(self) -> usize {
        self.pixels_i32() as usize
    }

    pub(super) const fn rgb_bytes(self, fp16: bool) -> usize {
        self.pixels() * 3 * if fp16 { 2 } else { 4 }
    }

    #[cfg(feature = "cuda")]
    pub(super) const fn nchw(self) -> Shape {
        Shape::nchw(self.n as u32, 3, self.h as u32, self.w as u32)
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Filter {
    pub(super) cin: usize,
    pub(super) cout: usize,
    pub(super) k: usize,
    pub(super) weight: usize,
    pub(super) bias: usize,
}

#[derive(Clone, Copy, Default)]
pub(super) struct GatedBlock {
    pub(super) norm_weight: usize,
    pub(super) norm_bias: usize,
    pub(super) fc1: Filter,
    pub(super) dw: Filter,
    pub(super) fc2: Filter,
}

#[derive(Clone, Copy)]
pub(super) struct NetworkEntry {
    pub(super) offset: usize,
    pub(super) count: usize,
    pub(super) is_conv: bool,
    pub(super) cin: usize,
    pub(super) cout: usize,
    pub(super) k: usize,
}

#[derive(Clone, Default)]
pub(super) struct Network {
    pub(super) entries: Vec<NetworkEntry>,
    pub(super) stem: Filter,
    pub(super) tail0: Filter,
    pub(super) tail1: Filter,
    pub(super) tail2: Filter,
    pub(super) sc0: Filter,
    pub(super) sc1: Filter,
    pub(super) sc11: Filter,
    pub(super) upsample_conv: Filter,
    pub(super) dys_offset: Filter,
    pub(super) dys_scope: Filter,
    pub(super) dys_end: Filter,
    pub(super) blocks: Vec<GatedBlock>,
    pub(super) bytes: usize,
}

impl Network {
    fn take(&mut self, size: usize) -> usize {
        let offset = (self.bytes + 255) & !255;
        self.bytes = offset + size;
        offset
    }

    fn take_vec(&mut self, count: usize) -> usize {
        let off = self.take(count * 4);
        self.entries.push(NetworkEntry {
            offset: off,
            count,
            is_conv: false,
            cin: 0,
            cout: 0,
            k: 0,
        });
        off
    }

    pub(super) fn conv(
        &mut self,
        nhwc_half: bool,
        cin: usize,
        cout: usize,
        k: usize,
        has_bias: bool,
    ) -> Filter {
        let elem = if nhwc_half { 2 } else { 4 };
        let w_count = cout * cin * k * k;
        let w_off = self.take(w_count * elem);
        self.entries.push(NetworkEntry {
            offset: w_off,
            count: w_count,
            is_conv: true,
            cin,
            cout,
            k,
        });
        let b_off = if has_bias { self.take_vec(cout) } else { 0 };
        Filter {
            cin,
            cout,
            k,
            weight: w_off,
            bias: b_off,
        }
    }

    fn conv_dw(&mut self, dim: usize, k: usize) -> Filter {
        let w_off = self.take_vec(dim * k * k);
        let b_off = self.take_vec(dim);
        Filter {
            cin: dim,
            cout: dim,
            k,
            weight: w_off,
            bias: b_off,
        }
    }

    pub(super) fn build(
        arch: Architecture,
        nhwc_half: bool,
        fused_gate: bool,
        fold_gps: bool,
    ) -> Self {
        let mut net = Self::default();
        let d = arch.d();
        let hd = arch.hd();
        let k = arch.k();
        let s = arch.s();
        let rgb_in = if nhwc_half { RGB_LANES } else { 3 };
        let fc1_out = if nhwc_half { lanes(2 * hd) } else { 2 * hd };
        let fc2_in = if nhwc_half {
            if fused_gate {
                (hd + 15) & !15
            } else {
                lanes(hd)
            }
        } else {
            hd
        };
        net.stem = net.conv(nhwc_half, rgb_in, d, 3, true);
        let num_blocks = arch.blocks as usize;
        net.blocks.reserve(num_blocks);
        for _ in 0..num_blocks {
            let norm_weight = net.take_vec(d);
            let norm_bias = net.take_vec(d);
            let fc1 = net.conv(nhwc_half, d, fc1_out, 3, true);
            let dw = net.conv_dw(d, k);
            let fc2 = net.conv(nhwc_half, fc2_in, d, 3, true);
            net.blocks.push(GatedBlock {
                norm_weight,
                norm_bias,
                fc1,
                dw,
                fc2,
            });
        }
        net.tail0 = net.conv(nhwc_half, d, 2 * d, 3, true);
        net.tail1 = net.conv(nhwc_half, 2 * d, d, 3, true);
        net.tail2 = net.conv(nhwc_half, d, d, 1, true);
        net.sc0 = net.conv(nhwc_half, rgb_in, d, 3, true);
        net.sc1 = net.conv(nhwc_half, d, d, 3, true);
        net.sc11 = net.conv(nhwc_half, rgb_in, d, 1, true);
        if arch.upsampler == UpsamplerKind::Dys as u32 {
            let off_ch = arch.offset_ch();
            let off_lanes = if nhwc_half { lanes(off_ch) } else { off_ch };
            let end_out = if nhwc_half { RGB_LANES } else { 3 };
            net.dys_offset = net.conv(nhwc_half, d, off_lanes, 1, true);
            net.dys_scope = net.conv(nhwc_half, d, off_lanes, 1, false);
            net.dys_end = net.conv(nhwc_half, d, end_out, 1, true);
        } else {
            let real_out = 3 * s * s * if fold_gps { 1 } else { arch.gps_ensemble() };
            let up_lanes = if nhwc_half { lanes(real_out) } else { real_out };
            net.upsample_conv = net.conv(nhwc_half, d, up_lanes, 3, true);
        }
        net
    }
}

#[cfg(feature = "cuda")]
impl MosrSession {
    pub(super) fn checked_shape(&self, req: Shape) -> Result<MosrShape> {
        let d = req.dimensions;
        let n = d[0];
        let h = d[2];
        let w = d[3];
        if req.rank != 4
            || d[1] != 3
            || n == 0
            || h == 0
            || w == 0
            || n > 4096
            || h > 65536
            || w > 65536
        {
            return Err(InferError::InvalidArgument(
                "MoSR requires positive RGB NCHW dimensions within native indexing limits".into(),
            ));
        }
        let max_ch = (2 * self.arch.hd())
            .max(3 * self.arch.s() * self.arch.s() * self.arch.gps_ensemble())
            .max(self.arch.d() * self.arch.s() * self.arch.s());
        let total = u64::from(n) * u64::from(h) * u64::from(w) * (max_ch as u64);
        if total > (i32::MAX as u64) - (THREADS as u64) {
            return Err(InferError::InvalidArgument(
                "Requested MoSR shape exceeds native tensor indexing limits".into(),
            ));
        }
        Ok(MosrShape {
            n: narrow(n, "MoSR batch size")?,
            h: narrow(h, "MoSR height")?,
            w: narrow(w, "MoSR width")?,
        })
    }
}
