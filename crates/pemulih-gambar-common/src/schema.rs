//! Shared `.ummodel` per-family schemas, opcodes, fixed architecture
//! configurations, and packed parameter-size layouts used across inspection,
//! export, and inference.

pub const GATERV2_MAX_LEVELS: usize = 4;

pub const MOESR_CONFIG: [u32; 10] = [3, 3, 4, 2, 64, 9, 4, 3, 170, 96];
pub const GFISRV2_CONFIG: [u32; 7] = [3, 3, 4, 48, 24, 128, 30];
pub const SMOSR_CONFIG: [u32; 8] = [3, 3, 2, 2, 48, 2, 3, 1];
pub const FIGSR_CONFIG: [u32; 11] = [3, 3, 2, 4, 2, 32, 12, 80, 8, 13, 17];

/// DAT2 architecture: input channels, output channels, scale, embed dim,
/// residual groups, depth per group, heads, split height, split width,
/// SGFN hidden channels, and reconstruction feature channels.
pub const DAT2_CONFIG: [u32; 11] = [3, 3, 4, 180, 6, 6, 6, 8, 32, 360, 64];
pub const DAT2_ARCHITECTURE_SIZE: usize = 44;

const DAT2_DIM: usize = 180;
const DAT2_PAD: usize = 192;
const DAT2_HEADS: usize = 6;
const DAT2_HEAD_DIM: usize = 30;
const DAT2_HEAD_SLOT: usize = 32;
const DAT2_QKV: usize = 3 * DAT2_PAD;
const DAT2_HIDDEN: usize = 2 * DAT2_PAD;
const DAT2_GROUPS: usize = 6;
const DAT2_DEPTH: usize = 6;
const DAT2_FEAT: usize = 64;
const DAT2_POS_OFFSETS: usize = 945;

/// Offset of a logical channel in DAT2's head-slot layout: each of the six
/// 30-channel heads occupies a 32-slot block with two trailing padding slots.
pub const fn dat2_slot(channel: usize) -> usize {
    debug_assert!(channel < DAT2_DIM);
    const { assert!(DAT2_HEADS * DAT2_HEAD_SLOT == DAT2_PAD) };
    (channel / DAT2_HEAD_DIM) * DAT2_HEAD_SLOT + channel % DAT2_HEAD_DIM
}

fn dat2_push(out: &mut Vec<u64>, floats: u64) {
    out.push(floats * 4);
}

/// Every stored tensor in DAT2's packed FP32 weight section, in order.
pub fn dat2_parameter_sizes() -> Vec<u64> {
    let pad = DAT2_PAD as u64;
    let qkv = DAT2_QKV as u64;
    let hidden = DAT2_HIDDEN as u64;
    let pos = (DAT2_POS_OFFSETS * 3) as u64;
    let mut sizes = Vec::new();

    dat2_push(&mut sizes, pad * 9 * 8);
    dat2_push(&mut sizes, pad);
    dat2_push(&mut sizes, pad);
    dat2_push(&mut sizes, pad);

    for group in 0..DAT2_GROUPS {
        for block in 0..DAT2_DEPTH {
            dat2_push(&mut sizes, qkv * pad);
            dat2_push(&mut sizes, qkv);
            if block % 2 == 0 {
                dat2_push(&mut sizes, pos);
                dat2_push(&mut sizes, pos);
            } else {
                dat2_push(&mut sizes, 6);
            }
            dat2_push(&mut sizes, 9 * pad);
            dat2_push(&mut sizes, pad);
            dat2_push(&mut sizes, 22 * pad);
            dat2_push(&mut sizes, 22);
            dat2_push(&mut sizes, pad * 22);
            dat2_push(&mut sizes, pad);
            dat2_push(&mut sizes, 11 * pad);
            dat2_push(&mut sizes, 11);
            dat2_push(&mut sizes, 11);
            dat2_push(&mut sizes, 1);
            dat2_push(&mut sizes, pad * pad);
            dat2_push(&mut sizes, pad);
            dat2_push(&mut sizes, hidden * pad);
            dat2_push(&mut sizes, hidden);
            dat2_push(&mut sizes, pad);
            dat2_push(&mut sizes, pad);
            dat2_push(&mut sizes, 9 * pad);
            dat2_push(&mut sizes, pad);
            dat2_push(&mut sizes, pad * pad);
            dat2_push(&mut sizes, pad);
        }
        let _ = group;
        dat2_push(&mut sizes, pad * 9 * pad);
        dat2_push(&mut sizes, pad);
    }

    let feat = DAT2_FEAT as u64;
    dat2_push(&mut sizes, pad);
    dat2_push(&mut sizes, pad);
    dat2_push(&mut sizes, pad * 9 * pad);
    dat2_push(&mut sizes, pad);
    dat2_push(&mut sizes, feat * 9 * pad);
    dat2_push(&mut sizes, feat);
    dat2_push(&mut sizes, (4 * feat) * 9 * feat);
    dat2_push(&mut sizes, 4 * feat);
    dat2_push(&mut sizes, (4 * feat) * 9 * feat);
    dat2_push(&mut sizes, 4 * feat);
    dat2_push(&mut sizes, 8 * 9 * feat);
    dat2_push(&mut sizes, 8);
    sizes
}

pub const SMOSR_FILTERS: [(u64, u64, u64); 22] = [
    (8, 16, 1),
    (8, 48, 1),
    (8, 48, 3),
    (48, 48, 3),
    (48, 96, 3),
    (48, 48, 3),
    (48, 48, 3),
    (48, 96, 3),
    (48, 48, 3),
    (48, 48, 3),
    (48, 96, 3),
    (48, 48, 3),
    (48, 48, 3),
    (48, 96, 3),
    (48, 48, 3),
    (48, 48, 3),
    (48, 96, 3),
    (48, 48, 3),
    (48, 48, 3),
    (48, 96, 3),
    (48, 48, 3),
    (64, 16, 3),
];

/// SPAN architecture: input channels, output channels, scale, feature channels, and blocks.
pub const SPAN_CONFIG: [u32; 5] = [3, 3, 2, 48, 6];

/// Input channels, output channels, and kernel size of SPAN's merged convolutions:
/// `conv_1`, three per block, `conv_2`, `conv_cat`, and the upsampler.
pub const SPAN_FILTERS: [(usize, usize, usize); 22] = {
    let mut filters = [(48, 48, 3); 22];
    filters[0] = (3, 48, 3);
    filters[20] = (192, 48, 1);
    filters[21] = (48, 12, 3);
    filters
};

/// FDAT window size and channels per attention head, the same in every supported model.
pub const FDAT_WINDOW: u32 = 8;
pub const FDAT_HEAD_DIM: u32 = 30;

/// Architecture fields that determine the FDAT parameter layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdatLayoutSpec {
    pub scale: u32,
    /// Pixel-unshuffle factor in front of the first convolution; `scale * unshuffle` is 4.
    pub unshuffle: u32,
    pub embed_dim: u32,
    pub heads: u32,
    pub groups: u32,
    /// Blocks per group, alternating spatial and channel attention.
    pub depth: u32,
    pub ffn_dim: u32,
    /// Bottleneck of the channel map in spatial blocks.
    pub aim_dim: u32,
}

impl FdatLayoutSpec {
    /// The architecture section: RGB in and out, the fields above, and the window size.
    pub const fn fields(&self) -> [u32; 11] {
        [
            3,
            3,
            self.scale,
            self.unshuffle,
            self.embed_dim,
            self.heads,
            self.groups,
            self.depth,
            self.ffn_dim,
            self.aim_dim,
            FDAT_WINDOW,
        ]
    }

    /// Parses and validates an architecture section.
    pub fn parse(section: &[u8]) -> Option<Self> {
        let (words, rest) = section.as_chunks::<4>();
        let fields: [u32; 11] = words
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect::<Vec<_>>()
            .try_into()
            .ok()?;
        let spec = Self {
            scale: fields[2],
            unshuffle: fields[3],
            embed_dim: fields[4],
            heads: fields[5],
            groups: fields[6],
            depth: fields[7],
            ffn_dim: fields[8],
            aim_dim: fields[9],
        };
        (rest.is_empty() && spec.fields() == fields && spec.is_valid()).then_some(spec)
    }

    pub fn is_valid(&self) -> bool {
        matches!((self.scale, self.unshuffle), (4, 1) | (2, 2) | (1, 4))
            && (1..=8).contains(&self.heads)
            && self.embed_dim == self.heads * FDAT_HEAD_DIM
            && (1..=64).contains(&self.groups)
            && (2..=64).contains(&self.depth)
            && self.depth.is_multiple_of(2)
            && (1..=1024).contains(&self.ffn_dim)
            && (1..=256).contains(&self.aim_dim)
    }

    /// FP32 elements of every parameter in package order:
    /// - `conv_first` (OHWI) and its bias;
    /// - per block: `n1` scale and shift, `qkv`, the bias table or temperature, `proj` and its bias,
    ///   the depthwise filter, the two `cg` matrices or the `sg` row, `n2` scale and shift, `fc1`,
    ///   `smix`, `fc2`; after each group, its convolution (OHWI);
    /// - `conv_after` (OHWI), both transposed convolutions as stored (input, output, 4, 4) with
    ///   their biases, and the last convolution (OHWI) with its bias.
    pub fn parameter_counts(&self) -> Vec<usize> {
        let [d, heads, ffn, aim] =
            [self.embed_dim, self.heads, self.ffn_dim, self.aim_dim].map(|v| v as usize);
        let cin = (3 * self.unshuffle * self.unshuffle) as usize;
        let tokens = (FDAT_WINDOW * FDAT_WINDOW) as usize;
        let mut counts = vec![d * 9 * cin, d];
        for _ in 0..self.groups {
            for block in 0..self.depth {
                let spatial = block.is_multiple_of(2);
                let table = if spatial { tokens * tokens } else { 1 };
                counts.extend([d, d, 3 * d * d, heads * table, d * d, d, d * 9]);
                if spatial {
                    counts.extend([aim * d, d * aim]);
                } else {
                    counts.push(d);
                }
                counts.extend([d, d, ffn * d, ffn * 9, d * ffn]);
            }
            counts.push(d * 9 * d);
        }
        counts.extend([d * 9 * d, d * d * 16, d, d * 3 * 16, 3, 3 * 9 * 3, 3]);
        counts
    }
}

/// Input lanes, output lanes, kernel height and width, and groups for FiGSR convolutions.
pub const FIGSR_HEAD: [u64; 5] = [8, 32, 3, 3, 1];
pub const FIGSR_BLOCK_FILTERS: [[u64; 5]; 7] = [
    [32, 160, 3, 3, 1],
    [16, 16, 3, 3, 16],
    [16, 16, 1, 1, 1],
    [8, 8, 13, 13, 1],
    [8, 8, 1, 17, 1],
    [8, 8, 17, 1, 1],
    [80, 32, 3, 3, 1],
];
pub const FIGSR_TAIL: [[u64; 5]; 3] = [[32, 32, 3, 3, 1], [96, 32, 1, 1, 1], [32, 16, 3, 3, 1]];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum GateRV3Op {
    Pack = 0,
    Conv = 1,
    Rms = 2,
    Local = 3,
    MeanProject = 4,
    LocalSkip = 5,
    Inception = 6,
    GlobalSkip = 7,
    Shuffle = 8,
    Concat = 9,
    Silu = 10,
    Span = 11,
    Depthwise = 12,
    Attention = 13,
    Gate = 14,
    Add = 15,
    Rgb = 16,
    ShuffleConcat = 17,
}

impl GateRV3Op {
    pub const fn from_i32(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Pack),
            1 => Some(Self::Conv),
            2 => Some(Self::Rms),
            3 => Some(Self::Local),
            4 => Some(Self::MeanProject),
            5 => Some(Self::LocalSkip),
            6 => Some(Self::Inception),
            7 => Some(Self::GlobalSkip),
            8 => Some(Self::Shuffle),
            9 => Some(Self::Concat),
            10 => Some(Self::Silu),
            11 => Some(Self::Span),
            12 => Some(Self::Depthwise),
            13 => Some(Self::Attention),
            14 => Some(Self::Gate),
            15 => Some(Self::Add),
            16 => Some(Self::Rgb),
            17 => Some(Self::ShuffleConcat),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Pack => "Pack",
            Self::Conv => "Conv",
            Self::Rms => "Rms",
            Self::Local => "Local",
            Self::MeanProject => "MeanProject",
            Self::LocalSkip => "LocalSkip",
            Self::Inception => "Inception",
            Self::GlobalSkip => "GlobalSkip",
            Self::Shuffle => "Shuffle",
            Self::Concat => "Concat",
            Self::Silu => "Silu",
            Self::Span => "Span",
            Self::Depthwise => "Depthwise",
            Self::Attention => "Attention",
            Self::Gate => "Gate",
            Self::Add => "Add",
            Self::Rgb => "Rgb",
            Self::ShuffleConcat => "ShuffleConcat",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MosrUpsampler {
    Ps = 0,
    Gps = 1,
    Dys = 2,
}

impl MosrUpsampler {
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Ps),
            1 => Some(Self::Gps),
            2 => Some(Self::Dys),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Ps => "ps",
            Self::Gps => "gps",
            Self::Dys => "dys",
        }
    }
}

pub const fn gaterv2_meta_counts(dim: u64) -> [u64; 22] {
    let hidden = 3 * dim / 2;
    let branch = dim / 8;
    [
        dim,
        dim,
        2 * dim * dim,
        2 * dim,
        2 * dim * 2 * 9,
        2 * dim,
        dim * dim,
        dim,
        dim,
        dim,
        dim,
        2 * hidden * dim,
        2 * hidden,
        branch * 9,
        branch,
        branch * 11,
        branch,
        branch * 11,
        branch,
        dim * hidden,
        dim,
        dim,
    ]
}

pub fn gaterv2_parameter_counts(
    base: u32,
    encoder: &[u32],
    decoder: &[u32],
    latent: u32,
) -> Vec<u64> {
    let base = u64::from(base);
    let channels = 3u64;
    let mut counts = vec![base * channels * 9, base];
    for (level, &depth) in encoder.iter().enumerate() {
        let dim = base << level;
        for _ in 0..depth {
            counts.extend_from_slice(&gaterv2_meta_counts(dim));
        }
        counts.push((dim / 2) * dim * 9);
    }
    let width = base << encoder.len();
    let keys = width / 16;
    for _ in 0..latent {
        counts.extend_from_slice(&[
            width,
            width,
            3 * width * width,
            3 * width,
            (2 * keys + width) * width,
            2 * keys + width,
            width * 3 * width / 2,
            width,
        ]);
    }
    for (index, &depth) in decoder.iter().enumerate() {
        let dim = width >> index;
        counts.extend_from_slice(&[2 * dim * dim * 9, (dim / 2) * dim, dim / 2]);
        for _ in 0..depth {
            counts.extend_from_slice(&gaterv2_meta_counts(dim / 2));
        }
    }
    counts.extend_from_slice(&[channels * base * 9, channels]);
    counts
}

pub fn moesr_parameter_sizes_for(schema: u32) -> Vec<u64> {
    let dim = u64::from(MOESR_CONFIG[4]);
    let groups = MOESR_CONFIG[5];
    let full = MOESR_CONFIG[6];
    let reduced = MOESR_CONFIG[7];
    let full_hidden = u64::from(MOESR_CONFIG[8]);
    let reduced_hidden = u64::from(MOESR_CONFIG[9]);
    let branch = dim / 8;
    let elem = if schema >= 2 { 4 } else { 2 };

    let conv = |cin: u64, cout: u64| [cin * cout * 9 * elem, cout * 4];
    let block = |hidden: u64| {
        let mut v = vec![dim * 4, dim * 4];
        v.extend_from_slice(&conv(dim, 2 * hidden));
        for taps in [9u64, 11, 11] {
            v.push(branch * taps * 4);
            v.push(branch * 4);
        }
        v.extend_from_slice(&conv(hidden, dim));
        v.push(dim * 4);
        v
    };

    let mut sizes = Vec::new();
    sizes.extend_from_slice(&conv(3, dim));
    for _ in 0..groups {
        let fb = block(full_hidden);
        for _ in 0..full {
            sizes.extend_from_slice(&fb);
        }
        sizes.extend_from_slice(&conv(dim, dim / 4));
        let rb = block(reduced_hidden);
        for _ in 0..reduced {
            sizes.extend_from_slice(&rb);
        }
        sizes.extend_from_slice(&conv(dim, 4 * dim));
    }
    sizes.extend_from_slice(&conv(dim, 48));
    sizes
}

pub fn moesr_parameter_sizes() -> Vec<u64> {
    moesr_parameter_sizes_for(crate::model::ModelFamily::MoESR.expected_schema())
}

pub fn figsr_parameter_sizes() -> Vec<u64> {
    let conv =
        |[cin, cout, kh, kw, groups]: [u64; 5]| [cout * (cin / groups) * kh * kw * 4, cout * 4];
    let mut block = vec![(2 * 32 + 2) * 4, (2 * 16 + 2) * 4, (2 * 8 + 2) * 4];
    for shape in FIGSR_BLOCK_FILTERS {
        block.extend_from_slice(&conv(shape));
    }
    let mut sizes = vec![6 * 4];
    sizes.extend_from_slice(&conv(FIGSR_HEAD));
    for _ in 0..24 {
        sizes.extend_from_slice(&block);
    }
    for shape in FIGSR_TAIL {
        sizes.extend_from_slice(&conv(shape));
    }
    sizes
}

pub fn gfisrv2_parameter_sizes() -> Vec<u64> {
    let cin = u64::from(GFISRV2_CONFIG[0]);
    let cout = u64::from(GFISRV2_CONFIG[1]);
    let scale = u64::from(GFISRV2_CONFIG[2]);
    let dim = u64::from(GFISRV2_CONFIG[3]);
    let blocks = GFISRV2_CONFIG[4];
    let hidden = u64::from(GFISRV2_CONFIG[5]);
    let fourier = u64::from(GFISRV2_CONFIG[6]);
    let band = (dim - fourier) / 3;
    let packed = 2 * fourier;

    let conv = |inputs: u64, outputs: u64, taps: u64, groups: u64| {
        [outputs * (inputs / groups) * taps * 4, outputs * 4]
    };

    let mut block = Vec::new();
    block.extend_from_slice(&[dim * 4, dim * 4]);
    block.extend_from_slice(&conv(dim, 2 * hidden, 9, 1));
    block.extend_from_slice(&[packed * 4, packed * 4]);
    block.extend_from_slice(&conv(packed, packed, 9, packed));
    block.extend_from_slice(&conv(packed, packed, 1, 1));
    block.extend_from_slice(&[fourier * 4, fourier * 4]);
    block.extend_from_slice(&conv(band, band, 9, band));
    block.extend_from_slice(&conv(band, band, 11, band));
    block.extend_from_slice(&conv(band, band, 11, band));
    block.extend_from_slice(&conv(hidden, dim, 9, 1));
    block.push(dim * 4);

    let mut sizes = Vec::new();
    sizes.extend_from_slice(&conv(cin, dim, 9, 1));
    for _ in 0..blocks {
        sizes.extend_from_slice(&block);
    }
    sizes.extend_from_slice(&conv(dim, 2 * dim, 9, 1));
    sizes.extend_from_slice(&conv(2 * dim, dim, 9, 1));
    sizes.extend_from_slice(&conv(dim, cout * scale * scale, 9, 1));
    sizes
}

/// Architecture fields that determine the MoSR parameter layout.
#[derive(Debug, Clone, Copy)]
pub struct MosrLayoutSpec {
    pub input_channels: u32,
    pub output_channels: u32,
    pub scale: u32,
    pub blocks: u32,
    pub dim: u32,
    pub hidden: u32,
    pub kernel_size: u32,
    pub upsampler: u32,
    pub dysample_groups: u32,
}

pub fn mosr_parameter_sizes(spec: &MosrLayoutSpec) -> Option<Vec<u64>> {
    let MosrLayoutSpec {
        input_channels,
        output_channels,
        scale,
        blocks,
        dim,
        hidden,
        kernel_size,
        upsampler,
        dysample_groups,
    } = *spec;
    let input_channels = u64::from(input_channels);
    let output_channels = u64::from(output_channels);
    let scale = u64::from(scale);
    let dim = u64::from(dim);
    let hidden = u64::from(hidden);
    let kernel_size = u64::from(kernel_size);
    let dysample_groups = u64::from(dysample_groups);

    let push_conv = |dst: &mut Vec<u64>,
                     inputs: u64,
                     outputs: u64,
                     kh: u64,
                     kw: u64,
                     groups: u64,
                     bias: bool| {
        dst.push(outputs * (inputs / groups) * kh * kw * 4);
        if bias {
            dst.push(outputs * 4);
        }
    };

    let mut block = vec![dim * 4, dim * 4];
    push_conv(&mut block, dim, 2 * hidden, 3, 3, 1, true);
    push_conv(&mut block, dim, dim, kernel_size, kernel_size, dim, true);
    push_conv(&mut block, hidden, dim, 3, 3, 1, true);

    let mut sizes = Vec::new();
    push_conv(&mut sizes, input_channels, dim, 3, 3, 1, true);
    for _ in 0..blocks {
        sizes.extend_from_slice(&block);
    }
    push_conv(&mut sizes, dim, 2 * dim, 3, 3, 1, true);
    push_conv(&mut sizes, 2 * dim, dim, 3, 3, 1, true);
    push_conv(&mut sizes, dim, dim, 1, 1, 1, true);
    push_conv(&mut sizes, input_channels, dim, 3, 3, 1, true);
    push_conv(&mut sizes, dim, dim, 3, 3, 1, true);
    push_conv(&mut sizes, input_channels, dim, 1, 1, 1, true);

    match MosrUpsampler::from_u32(upsampler)? {
        MosrUpsampler::Ps => push_conv(
            &mut sizes,
            dim,
            output_channels * scale * scale,
            3,
            3,
            1,
            true,
        ),
        MosrUpsampler::Gps => push_conv(
            &mut sizes,
            dim,
            output_channels * scale * scale * 8,
            3,
            3,
            1,
            true,
        ),
        MosrUpsampler::Dys => {
            let offset_ch = 2 * dysample_groups * scale * scale;
            push_conv(&mut sizes, dim, offset_ch, 1, 1, 1, true);
            push_conv(&mut sizes, dim, offset_ch, 1, 1, 1, false);
            push_conv(&mut sizes, dim, output_channels, 1, 1, 1, true);
        }
    }
    Some(sizes)
}

/// Architecture fields that determine the ESRGAN parameter layout.
#[derive(Debug, Clone, Copy)]
pub struct EsrganLayoutSpec {
    pub input_channels: u32,
    pub output_channels: u32,
    pub scale: u32,
    pub shuffle_factor: u32,
    pub num_blocks: u32,
    pub num_filters: u32,
    pub growth_channels: u32,
    pub upsample_stages: u32,
}

pub fn esrgan_parameter_sizes(spec: &EsrganLayoutSpec) -> Option<Vec<u64>> {
    let EsrganLayoutSpec {
        input_channels,
        output_channels,
        scale,
        shuffle_factor,
        num_blocks,
        num_filters,
        growth_channels,
        upsample_stages,
    } = *spec;
    let internal_scale = 1u32.checked_shl(upsample_stages)?;
    if scale.checked_mul(shuffle_factor)? != internal_scale {
        return None;
    }
    let in_nc = u64::from(input_channels) * u64::from(shuffle_factor) * u64::from(shuffle_factor);
    let out_nc = u64::from(output_channels);
    let nf = u64::from(num_filters);
    let gc = u64::from(growth_channels);

    let push_conv = |dst: &mut Vec<u64>, inputs: u64, outputs: u64| {
        dst.push(outputs * inputs * 9 * 4);
        dst.push(outputs * 4);
    };

    let mut rdb = Vec::with_capacity(10);
    for i in 0..4u64 {
        push_conv(&mut rdb, nf + i * gc, gc);
    }
    push_conv(&mut rdb, nf + 4 * gc, nf);

    let mut sizes = Vec::new();
    push_conv(&mut sizes, in_nc, nf);
    for _ in 0..num_blocks {
        for _ in 0..3 {
            sizes.extend_from_slice(&rdb);
        }
    }
    push_conv(&mut sizes, nf, nf);
    for _ in 0..upsample_stages {
        push_conv(&mut sizes, nf, nf);
    }
    push_conv(&mut sizes, nf, nf);
    push_conv(&mut sizes, nf, out_nc);
    Some(sizes)
}
