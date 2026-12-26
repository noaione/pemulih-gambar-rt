//! ESRGAN architecture metadata, device weight layout, and request shape checking.

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
use super::THREADS;
use super::lanes;
use crate::error::{InferError, Result, narrow};
use pemulih_gambar_common::Shape;
use pemulih_gambar_common::binary::BinaryReader;

#[derive(Clone, Copy, Default)]
pub(super) struct Architecture {
    pub(super) scale: i32,
    pub(super) shuffle_factor: i32,
    pub(super) num_blocks: usize,
    pub(super) num_filters: i32,
    pub(super) growth_channels: i32,
    pub(super) upsample_stages: usize,
}

impl Architecture {
    pub(super) const fn nf(self) -> usize {
        self.num_filters as usize
    }

    pub(super) const fn gc(self) -> usize {
        self.growth_channels as usize
    }

    pub(super) const fn sf(self) -> usize {
        self.shuffle_factor as usize
    }

    pub(super) const fn in_nc_internal(self) -> usize {
        3 * self.sf() * self.sf()
    }

    pub(super) const fn internal_scale(self) -> i32 {
        1 << self.upsample_stages
    }

    pub(super) const fn cat_channels(self) -> usize {
        self.nf() + 4 * self.gc()
    }

    pub(super) const fn scale_u32(self) -> u32 {
        self.scale as u32
    }
}

pub(super) fn parse_architecture(section: &[u8]) -> Result<Architecture> {
    if section.len() != 36 {
        return Err(InferError::InvalidArgument(
            "Invalid ESRGAN model metadata size".into(),
        ));
    }
    let mut reader = BinaryReader::new(section);
    let input_channels = reader.read_u32()?;
    let output_channels = reader.read_u32()?;
    let scale = reader.read_u32()?;
    let shuffle_factor = reader.read_u32()?;
    let num_blocks = reader.read_u32()?;
    let num_filters = reader.read_u32()?;
    let growth_channels = reader.read_u32()?;
    let upsample_stages = reader.read_u32()?;
    let flags = reader.read_u32()?;
    let valid = (input_channels, output_channels) == (3, 3)
        && matches!(shuffle_factor, 1 | 2 | 4)
        && (0..=3).contains(&upsample_stages)
        && scale.checked_mul(shuffle_factor) == Some(1u32 << upsample_stages)
        && (1..=64).contains(&num_blocks)
        && (16..=256).contains(&num_filters)
        && num_filters.is_multiple_of(8)
        && (8..=128).contains(&growth_channels)
        && growth_channels.is_multiple_of(8)
        && flags == 0;
    if !valid {
        return Err(InferError::InvalidArgument(
            "Unsupported ESRGAN model architecture".into(),
        ));
    }
    Ok(Architecture {
        scale: narrow(scale, "ESRGAN scale")?,
        shuffle_factor: narrow(shuffle_factor, "ESRGAN shuffle factor")?,
        num_blocks: num_blocks as usize,
        num_filters: narrow(num_filters, "ESRGAN num_filters")?,
        growth_channels: narrow(growth_channels, "ESRGAN growth_channels")?,
        upsample_stages: upsample_stages as usize,
    })
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct EsrganShape {
    pub(super) n: i32,
    pub(super) h: i32,
    pub(super) w: i32,
    pub(super) hb: i32,
    pub(super) wb: i32,
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl EsrganShape {
    pub(super) const fn body_pixels_i32(self) -> i32 {
        self.n * self.hb * self.wb
    }

    pub(super) const fn body_pixels(self) -> usize {
        self.body_pixels_i32() as usize
    }

    pub(super) const fn in_pixels(self) -> usize {
        (self.n as usize) * (self.h as usize) * (self.w as usize)
    }

    pub(super) const fn out_pixels(self, scale: i32) -> usize {
        (self.n as usize) * ((self.h * scale) as usize) * ((self.w * scale) as usize)
    }

    pub(super) const fn rgb_in_bytes(self, fp16: bool) -> usize {
        self.in_pixels() * 3 * if fp16 { 2 } else { 4 }
    }

    pub(super) const fn rgb_out_bytes(self, scale: i32, fp16: bool) -> usize {
        self.out_pixels(scale) * 3 * if fp16 { 2 } else { 4 }
    }

    pub(super) const fn nchw(self) -> Shape {
        Shape::nchw(self.n as u32, 3, self.h as u32, self.w as u32)
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
/// Body rows on each side of a tail strip that the tail convolutions can reach.
const STRIP_HALO: i32 = 2;

#[cfg(any(feature = "cuda", feature = "hip"))]
/// One pass of the tail over body rows `start..start + window`, emitting `from..to`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TailStrip {
    pub(super) start: i32,
    pub(super) from: i32,
    pub(super) to: i32,
}

#[cfg(any(feature = "cuda", feature = "hip"))]
/// Splits `rows` body rows into windows of equal height, so one convolution plan serves all.
pub(super) fn tail_strips(rows: i32, window: i32) -> Vec<TailStrip> {
    debug_assert!(window == rows || window > 2 * STRIP_HALO);
    let mut strips = Vec::new();
    let mut from = 0;
    while from < rows {
        let start = (from - STRIP_HALO).clamp(0, rows - window);
        let to = if start + window == rows {
            rows
        } else {
            start + window - STRIP_HALO
        };
        strips.push(TailStrip { start, from, to });
        from = to;
    }
    strips
}

#[derive(Clone, Copy, Default)]
pub(super) struct Filter {
    pub(super) cin: usize,
    pub(super) cout: usize,
    pub(super) weight: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) winograd_weight: usize,
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    pub(super) tail_weight: usize,
    pub(super) bias: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) bias_half: usize,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Rdb {
    pub(super) convs: [Filter; 5],
}

#[derive(Clone, Copy, Default)]
pub(super) struct Rrdb {
    pub(super) rdbs: [Rdb; 3],
}

#[derive(Clone, Copy)]
pub(super) struct NetworkEntry {
    pub(super) offset: usize,
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    pub(super) winograd_offset: usize,
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    pub(super) tail_offset: usize,
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    pub(super) half_offset: usize,
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(dead_code))]
    pub(super) tail_kind: u8,
    pub(super) count: usize,
    pub(super) is_conv: bool,
    pub(super) cin: usize,
    pub(super) cout: usize,
}

#[derive(Clone, Default)]
pub(super) struct Network {
    pub(super) entries: Vec<NetworkEntry>,
    pub(super) conv_first: Filter,
    pub(super) blocks: Vec<Rrdb>,
    pub(super) conv_body: Filter,
    pub(super) upconvs: Vec<Filter>,
    pub(super) hr_conv0: Filter,
    pub(super) hr_conv1: Filter,
    pub(super) bytes: usize,
}

impl Network {
    fn take(&mut self, size: usize) -> usize {
        let offset = (self.bytes + 255) & !255;
        self.bytes = offset + size;
        offset
    }

    fn take_vec(&mut self, count: usize, with_half: bool) -> (usize, usize) {
        let off = self.take(count * 4);
        let half_off = if with_half { self.take(count * 2) } else { 0 };
        self.entries.push(NetworkEntry {
            offset: off,
            winograd_offset: 0,
            tail_offset: 0,
            half_offset: half_off,
            tail_kind: 0,
            count,
            is_conv: false,
            cin: 0,
            cout: 0,
        });
        (off, half_off)
    }

    fn conv(
        &mut self,
        nhwc_half: bool,
        with_winograd: bool,
        tail_kind: u8,
        cin: usize,
        cout: usize,
    ) -> Filter {
        let elem = if nhwc_half { 2 } else { 4 };
        let w_count = cout * cin * 9;
        let wino_off = if nhwc_half
            && with_winograd
            && cin >= 16
            && cin.is_multiple_of(16)
            && matches!(cout, 32 | 64)
        {
            self.take(cin * cout * 16 * 2)
        } else {
            0
        };
        let (tail_off, actual_tail_kind) = if nhwc_half && tail_kind == 1 && cin == 64 && cout == 64
        {
            (self.take(4 * 8 * 64 * 32 * 2), 1)
        } else if nhwc_half && tail_kind == 2 && cin == 64 && cout == 8 {
            (self.take(9 * 4 * 8 * 16 * 2), 2)
        } else if nhwc_half && tail_kind == 3 && cin >= 32 && cin.is_multiple_of(32) && cout == 32 {
            (self.take(cin * cout * 9 * 2), 3)
        } else if nhwc_half && tail_kind == 4 && cin >= 32 && cin.is_multiple_of(32) && cout == 64 {
            (self.take(cin * cout * 9 * 2), 4)
        } else {
            (0, 0)
        };
        // The packed copy replaces the cuDNN one: its kernels are the only readers.
        let w_off = if actual_tail_kind == 0 {
            self.take(w_count * elem)
        } else {
            0
        };
        self.entries.push(NetworkEntry {
            offset: w_off,
            winograd_offset: wino_off,
            tail_offset: tail_off,
            half_offset: 0,
            tail_kind: actual_tail_kind,
            count: w_count,
            is_conv: true,
            cin,
            cout,
        });
        let (b_off, b_half_off) = self.take_vec(cout, nhwc_half);
        Filter {
            cin,
            cout,
            weight: w_off,
            winograd_weight: wino_off,
            tail_weight: tail_off,
            bias: b_off,
            bias_half: b_half_off,
        }
    }

    pub(super) fn build(
        arch: Architecture,
        nhwc_half: bool,
        with_winograd: bool,
        with_direct_rdb: bool,
        with_direct_c5: bool,
        with_fast_tail: bool,
    ) -> Self {
        let mut net = Self::default();
        let nf = arch.nf();
        let gc = arch.gc();
        let in_raw = arch.in_nc_internal();
        let in_padded = if nhwc_half { lanes(in_raw) } else { in_raw };
        let out_padded = if nhwc_half { lanes(3) } else { 3 };
        let rdb_tk = if with_direct_rdb { 3 } else { 0 };
        let c5_tk = if with_direct_c5 { 4 } else { 0 };
        let (up_tk, hr1_tk) = if with_fast_tail { (1, 2) } else { (0, 0) };

        net.conv_first = net.conv(nhwc_half, with_winograd, 0, in_padded, nf);
        net.blocks.reserve(arch.num_blocks);
        for _ in 0..arch.num_blocks {
            let mut rdbs = [Rdb::default(); 3];
            for rdb in &mut rdbs {
                for (i, slot) in rdb.convs.iter_mut().enumerate().take(4) {
                    *slot = net.conv(nhwc_half, with_winograd, rdb_tk, nf + i * gc, gc);
                }
                rdb.convs[4] = net.conv(nhwc_half, with_winograd, c5_tk, nf + 4 * gc, nf);
            }
            net.blocks.push(Rrdb { rdbs });
        }
        net.conv_body = net.conv(nhwc_half, with_winograd, c5_tk, nf, nf);
        for _ in 0..arch.upsample_stages {
            let up = net.conv(nhwc_half, with_winograd, up_tk, nf, nf);
            net.upconvs.push(up);
        }
        net.hr_conv0 = net.conv(nhwc_half, with_winograd, 0, nf, nf);
        net.hr_conv1 = net.conv(nhwc_half, with_winograd, hr1_tk, nf, out_padded);
        net
    }
}

impl Architecture {
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    pub(super) fn checked_shape(self, req: Shape) -> Result<EsrganShape> {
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
                "ESRGAN requires positive RGB NCHW dimensions within native indexing limits".into(),
            ));
        }
        let sf = self.sf() as u32;
        let hb = h.div_ceil(sf);
        let wb = w.div_ceil(sf);
        let iscale = self.internal_scale() as u64;
        let tail_pixels = u64::from(n) * u64::from(hb) * iscale * u64::from(wb) * iscale;
        let max_tail = tail_pixels * (self.nf() as u64);
        let max_body = u64::from(n) * u64::from(hb) * u64::from(wb) * (self.cat_channels() as u64);
        if max_tail.max(max_body) > (i32::MAX as u64) - (THREADS as u64) {
            return Err(InferError::InvalidArgument(
                "Requested ESRGAN shape exceeds native tensor indexing limits".into(),
            ));
        }
        Ok(EsrganShape {
            n: narrow(n, "ESRGAN batch size")?,
            h: narrow(h, "ESRGAN height")?,
            w: narrow(w, "ESRGAN width")?,
            hb: narrow(hb, "ESRGAN body height")?,
            wb: narrow(wb, "ESRGAN body width")?,
        })
    }
}
