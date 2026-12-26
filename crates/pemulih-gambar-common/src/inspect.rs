use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use sha2::{Digest as Sha2Digest, Sha256};

use crate::binary::BinaryReader;
use crate::model::ModelFamily;
use crate::schema::{
    DAT2_ARCHITECTURE_SIZE, DAT2_CONFIG, EsrganLayoutSpec, FIGSR_CONFIG, FdatLayoutSpec,
    GATERV2_MAX_LEVELS, GFISRV2_CONFIG, GateRV3Op, MOESR_CONFIG, MosrLayoutSpec, MosrUpsampler,
    SMOSR_CONFIG, SMOSR_FILTERS, SPAN_CONFIG, SPAN_FILTERS, dat2_parameter_sizes,
    esrgan_parameter_sizes, figsr_parameter_sizes, gaterv2_parameter_counts,
    gfisrv2_parameter_sizes, moesr_parameter_sizes_for, mosr_parameter_sizes,
};

const MAGIC: &[u8; 8] = b"UMZINPKG";
const VERSION: u32 = 1;
const MAX_SIZE: u64 = 1u64 << 30;
const MAX_WEIGHT_BYTES: u64 = 256u64 << 20;
const GATERV2_MAX_WEIGHT_BYTES: u64 = 512u64 << 20;
const MAX_SECTIONS: u32 = 32;
const DIGEST_SIZE: usize = 32;
const PREFIX_SIZE: usize = 32;
const HEADER_SIZE: u64 = (PREFIX_SIZE + DIGEST_SIZE) as u64;
const SECTION_SIZE: usize = 24;

const GATERV3_ARCHITECTURE_SIZE: usize = 32;
const TENSOR_SPEC_SIZE: usize = 8;
const OPERATION_SIZE: usize = 44;
const GATERV2_ARCHITECTURE_SIZE: usize = 64;
const GATERV2_PARAMETER_SIZE: usize = 16;
const GFISRV2_ARCHITECTURE_SIZE: usize = 28;
const SMOSR_ARCHITECTURE_SIZE: usize = 32;
const FIGSR_ARCHITECTURE_SIZE: usize = 44;
const MOSR_ARCHITECTURE_SIZE: usize = 40;
const ESRGAN_ARCHITECTURE_SIZE: usize = 36;

#[derive(Debug)]
pub enum InspectError {
    Io(std::io::Error),
    InvalidFormat(String),
}

impl From<std::io::Error> for InspectError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl std::fmt::Display for InspectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(err) => err.fmt(f),
            Self::InvalidFormat(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for InspectError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSectionInfo {
    pub id: u32,
    pub name: String,
    pub offset: u64,
    pub length: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateRV3Metadata {
    pub input_channels: u32,
    pub output_channels: u32,
    pub base_channels: u32,
    pub scale: u32,
    pub alignment: u32,
    pub tensors: u32,
    pub operations: u32,
    pub weight_bytes: u64,
    pub checkpoint: Option<String>,
    pub op_kinds: Vec<(String, u32)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GateRV2Metadata {
    pub input_channels: u32,
    pub output_channels: u32,
    pub base_channels: u32,
    pub scale: u32,
    pub alignment: u32,
    pub encoder_depths: Vec<u32>,
    pub decoder_depths: Vec<u32>,
    pub latent_blocks: u32,
    pub attention_eps: f32,
    pub parameters: usize,
    pub weight_bytes: u64,
    pub checkpoint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoESRMetadata {
    pub input_channels: u32,
    pub output_channels: u32,
    pub scale: u32,
    pub alignment: u32,
    pub base_channels: u32,
    pub groups: u32,
    pub full_blocks: u32,
    pub reduced_blocks: u32,
    pub full_hidden: u32,
    pub reduced_hidden: u32,
    pub weight_bytes: u64,
    pub checkpoint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GFISRv2Metadata {
    pub input_channels: u32,
    pub output_channels: u32,
    pub scale: u32,
    pub base_channels: u32,
    pub blocks: u32,
    pub hidden_channels: u32,
    pub fourier_channels: u32,
    pub weight_bytes: u64,
    pub checkpoint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SMoSRMetadata {
    pub input_channels: u32,
    pub output_channels: u32,
    pub scale: u32,
    pub reflection_padding: u32,
    pub base_channels: u32,
    pub first_blocks: u32,
    pub middle_blocks: u32,
    pub end_blocks: u32,
    pub weight_bytes: u64,
    pub checkpoint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FiGSRMetadata {
    pub input_channels: u32,
    pub output_channels: u32,
    pub scale: u32,
    pub reflection_padding: u32,
    pub alignment: u32,
    pub base_channels: u32,
    pub blocks_per_group: u32,
    pub hidden_channels: u32,
    pub fourier_channels: u32,
    pub square_kernel: u32,
    pub band_kernel: u32,
    pub weight_bytes: u64,
    pub checkpoint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoSRMetadata {
    pub input_channels: u32,
    pub output_channels: u32,
    pub scale: u32,
    pub blocks: u32,
    pub dim: u32,
    pub hidden: u32,
    pub kernel_size: u32,
    pub upsampler: String,
    pub dysample_groups: u32,
    pub flags: u32,
    pub weight_bytes: u64,
    pub checkpoint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EsrganMetadata {
    pub input_channels: u32,
    pub output_channels: u32,
    pub scale: u32,
    pub shuffle_factor: u32,
    pub num_blocks: u32,
    pub num_filters: u32,
    pub growth_channels: u32,
    pub upsample_stages: u32,
    pub flags: u32,
    pub weight_bytes: u64,
    pub checkpoint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dat2Metadata {
    pub input_channels: u32,
    pub output_channels: u32,
    pub scale: u32,
    pub embed_dim: u32,
    pub residual_groups: u32,
    pub depth: u32,
    pub heads: u32,
    pub split_h: u32,
    pub split_w: u32,
    pub hidden_channels: u32,
    pub feature_channels: u32,
    pub weight_bytes: u64,
    pub checkpoint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanMetadata {
    pub input_channels: u32,
    pub output_channels: u32,
    pub scale: u32,
    pub base_channels: u32,
    pub blocks: u32,
    pub weight_bytes: u64,
    pub checkpoint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdatMetadata {
    pub layout: FdatLayoutSpec,
    pub weight_bytes: u64,
    pub checkpoint: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ModelPayload {
    GateRV3(GateRV3Metadata),
    GateRV2(GateRV2Metadata),
    MoESR(MoESRMetadata),
    GFISRv2(GFISRv2Metadata),
    SMoSR(SMoSRMetadata),
    FiGSR(FiGSRMetadata),
    MoSR(MoSRMetadata),
    ESRGAN(EsrganMetadata),
    Dat2(Dat2Metadata),
    Span(SpanMetadata),
    Fdat(FdatMetadata),
}

#[derive(Debug, Clone, PartialEq)]
pub struct PackageModelInfo {
    pub path: PathBuf,
    pub size: u64,
    pub version: u32,
    pub family: u32,
    pub family_name: Option<&'static str>,
    pub schema: u32,
    pub digest: String,
    pub sections: Vec<ModelSectionInfo>,
    pub payload: Option<ModelPayload>,
    pub problems: Vec<String>,
}

impl PackageModelInfo {
    pub fn supported(&self) -> bool {
        self.problems.is_empty()
    }
}

fn clean_resolved_path(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(s) = path.to_str() {
            if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
                return PathBuf::from(format!(r"\\{rest}"));
            }
            if let Some(rest) = s.strip_prefix(r"\\?\") {
                return PathBuf::from(rest);
            }
        }
    }
    path
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn section_name(kind: u32) -> String {
    match kind {
        1 => "architecture".to_string(),
        2 => "schedule".to_string(),
        3 => "weights".to_string(),
        4 => "checkpoint".to_string(),
        other => format!("section {other}"),
    }
}

fn family_from_raw(id: u32) -> Option<ModelFamily> {
    ModelFamily::from_id(id).ok()
}

fn align_up_256(acc: u64, size: u64) -> Option<u64> {
    let padded = acc.checked_add(255)? / 256 * 256;
    padded.checked_add(size)
}

fn sum_aligned_256(sizes: &[u64]) -> Option<u64> {
    let mut total = 0u64;
    for &sz in sizes {
        total = align_up_256(total, sz)?;
    }
    Some(total)
}

fn read_exact_or_invalid(file: &mut File, buf: &mut [u8], msg: &str) -> Result<(), InspectError> {
    let mut read = 0usize;
    while read < buf.len() {
        let n = file.read(&mut buf[read..])?;
        if n == 0 {
            return Err(InspectError::InvalidFormat(msg.to_string()));
        }
        read += n;
    }
    Ok(())
}

fn read_section_bytes(file: &mut File, offset: u64, length: u64) -> Result<Vec<u8>, InspectError> {
    let len = usize::try_from(length).map_err(|_| {
        InspectError::InvalidFormat("Invalid pemulih-gambar model section table".to_string())
    })?;
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

pub fn inspect_model(path: impl AsRef<Path>) -> Result<PackageModelInfo, InspectError> {
    let resolved = match std::fs::canonicalize(path.as_ref()) {
        Ok(p) => clean_resolved_path(p),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(InspectError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "pemulih-gambar model package not found: {}",
                    path.as_ref().display()
                ),
            )));
        }
        Err(err) => return Err(InspectError::Io(err)),
    };
    if !resolved.is_file() {
        return Err(InspectError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "pemulih-gambar model package not found: {}",
                resolved.display()
            ),
        )));
    }

    let mut file = File::open(&resolved)?;
    let size = file.seek(SeekFrom::End(0))?;
    if !(HEADER_SIZE..=MAX_SIZE).contains(&size) {
        return Err(InspectError::InvalidFormat(
            "Invalid pemulih-gambar model package size".to_string(),
        ));
    }
    file.seek(SeekFrom::Start(0))?;

    let mut prefix = [0u8; PREFIX_SIZE];
    read_exact_or_invalid(
        &mut file,
        &mut prefix,
        "Invalid pemulih-gambar model package header",
    )?;
    let mut r = BinaryReader::new(&prefix);
    let magic = r
        .take(8)
        .map_err(|e| InspectError::InvalidFormat(e.to_string()))?;
    let version = r
        .read_u32()
        .map_err(|e| InspectError::InvalidFormat(e.to_string()))?;
    let family = r
        .read_u32()
        .map_err(|e| InspectError::InvalidFormat(e.to_string()))?;
    let schema = r
        .read_u32()
        .map_err(|e| InspectError::InvalidFormat(e.to_string()))?;
    let count = r
        .read_u32()
        .map_err(|e| InspectError::InvalidFormat(e.to_string()))?;
    let total = r
        .read_u64()
        .map_err(|e| InspectError::InvalidFormat(e.to_string()))?;

    if magic != MAGIC {
        return Err(InspectError::InvalidFormat(
            "Invalid pemulih-gambar model package magic".to_string(),
        ));
    }
    if version != VERSION {
        return Err(InspectError::InvalidFormat(
            "Unsupported pemulih-gambar model package version".to_string(),
        ));
    }
    if family == 0 || schema == 0 || count == 0 || count > MAX_SECTIONS || total != size {
        return Err(InspectError::InvalidFormat(
            "Invalid pemulih-gambar model package header".to_string(),
        ));
    }

    let mut checksum = [0u8; DIGEST_SIZE];
    read_exact_or_invalid(
        &mut file,
        &mut checksum,
        "Invalid pemulih-gambar model package header",
    )?;
    let mut table = vec![0u8; (count as usize) * SECTION_SIZE];
    read_exact_or_invalid(
        &mut file,
        &mut table,
        "Invalid pemulih-gambar model package header",
    )?;

    let mut hasher = Sha256::new();
    hasher.update(prefix);
    hasher.update(&table);
    let mut chunk = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        hasher.update(&chunk[..n]);
    }
    let digest_bytes: [u8; DIGEST_SIZE] = hasher.finalize().into();
    if digest_bytes != checksum {
        return Err(InspectError::InvalidFormat(
            "pemulih-gambar model package checksum mismatch".to_string(),
        ));
    }

    let mut entries: Vec<(u32, u64, u64)> = Vec::with_capacity(count as usize);
    let mut position = HEADER_SIZE + (count as u64) * (SECTION_SIZE as u64);
    let mut previous = 0u32;
    let mut tr = BinaryReader::new(&table);
    for _ in 0..count {
        let kind = tr
            .read_u32()
            .map_err(|e| InspectError::InvalidFormat(e.to_string()))?;
        let reserved = tr
            .read_u32()
            .map_err(|e| InspectError::InvalidFormat(e.to_string()))?;
        let offset = tr
            .read_u64()
            .map_err(|e| InspectError::InvalidFormat(e.to_string()))?;
        let length = tr
            .read_u64()
            .map_err(|e| InspectError::InvalidFormat(e.to_string()))?;
        if kind <= previous
            || reserved != 0
            || offset != position
            || length == 0
            || length > size - position
        {
            return Err(InspectError::InvalidFormat(
                "Invalid pemulih-gambar model section table".to_string(),
            ));
        }
        entries.push((kind, offset, length));
        previous = kind;
        position += length;
    }
    if position != size {
        return Err(InspectError::InvalidFormat(
            "Unexpected trailing pemulih-gambar model data".to_string(),
        ));
    }

    let mut architecture: Option<Vec<u8>> = None;
    let mut schedule: Option<Vec<u8>> = None;
    let mut checkpoint: Option<Vec<u8>> = None;
    let mut weight_bytes = 0u64;
    for &(kind, offset, length) in &entries {
        match kind {
            1 => architecture = Some(read_section_bytes(&mut file, offset, length)?),
            2 => schedule = Some(read_section_bytes(&mut file, offset, length)?),
            3 => weight_bytes = length,
            4 => checkpoint = Some(read_section_bytes(&mut file, offset, length)?),
            _ => {}
        }
    }

    let sections = entries
        .iter()
        .map(|&(id, offset, length)| ModelSectionInfo {
            id,
            name: section_name(id),
            offset,
            length,
        })
        .collect();

    let fam = family_from_raw(family);
    let family_name = fam.map(ModelFamily::name);
    let mut problems = Vec::new();
    let payload = match fam {
        None => {
            problems.push(format!(
                "Kernel family {family} is not supported by this build"
            ));
            None
        }
        Some(ModelFamily::GateRV3) => read_gaterv3(
            schema,
            architecture.as_deref(),
            schedule.as_deref(),
            weight_bytes,
            checkpoint.as_deref(),
            &mut problems,
        )
        .map(ModelPayload::GateRV3),
        Some(ModelFamily::GateRV2) => read_gaterv2(
            schema,
            architecture.as_deref(),
            schedule.as_deref(),
            weight_bytes,
            checkpoint.as_deref(),
            &mut problems,
        )
        .map(ModelPayload::GateRV2),
        Some(ModelFamily::MoESR) => read_moesr(
            schema,
            architecture.as_deref(),
            schedule.as_deref(),
            weight_bytes,
            checkpoint.as_deref(),
            &mut problems,
        )
        .map(ModelPayload::MoESR),
        Some(ModelFamily::GFISRv2) => read_gfisrv2(
            schema,
            architecture.as_deref(),
            schedule.as_deref(),
            weight_bytes,
            checkpoint.as_deref(),
            &mut problems,
        )
        .map(ModelPayload::GFISRv2),
        Some(ModelFamily::SMoSR) => read_smosr(
            schema,
            architecture.as_deref(),
            schedule.as_deref(),
            weight_bytes,
            checkpoint.as_deref(),
            &mut problems,
        )
        .map(ModelPayload::SMoSR),
        Some(ModelFamily::FiGSR) => read_figsr(
            schema,
            architecture.as_deref(),
            schedule.as_deref(),
            weight_bytes,
            checkpoint.as_deref(),
            &mut problems,
        )
        .map(ModelPayload::FiGSR),
        Some(ModelFamily::MoSR) => read_mosr(
            schema,
            architecture.as_deref(),
            schedule.as_deref(),
            weight_bytes,
            checkpoint.as_deref(),
            &mut problems,
        )
        .map(ModelPayload::MoSR),
        Some(ModelFamily::ESRGAN) => read_esrgan(
            schema,
            architecture.as_deref(),
            schedule.as_deref(),
            weight_bytes,
            checkpoint.as_deref(),
            &mut problems,
        )
        .map(ModelPayload::ESRGAN),
        Some(ModelFamily::DAT2) => read_dat2(
            schema,
            architecture.as_deref(),
            schedule.as_deref(),
            weight_bytes,
            checkpoint.as_deref(),
            &mut problems,
        )
        .map(ModelPayload::Dat2),
        Some(ModelFamily::SPAN) => read_span(
            schema,
            architecture.as_deref(),
            schedule.as_deref(),
            weight_bytes,
            checkpoint.as_deref(),
            &mut problems,
        )
        .map(ModelPayload::Span),
        Some(ModelFamily::FDAT) => read_fdat(
            schema,
            architecture.as_deref(),
            schedule.as_deref(),
            weight_bytes,
            checkpoint.as_deref(),
            &mut problems,
        )
        .map(ModelPayload::Fdat),
    };

    Ok(PackageModelInfo {
        path: resolved,
        size,
        version,
        family,
        family_name,
        schema,
        digest: hex_lower(&digest_bytes),
        sections,
        payload,
        problems,
    })
}

fn read_u32s(bytes: &[u8]) -> Option<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

fn read_gaterv3(
    schema: u32,
    architecture: Option<&[u8]>,
    schedule: Option<&[u8]>,
    weight_bytes: u64,
    checkpoint: Option<&[u8]>,
    problems: &mut Vec<String>,
) -> Option<GateRV3Metadata> {
    if schema != 1 && schema != ModelFamily::GateRV3.expected_schema() {
        problems.push("Unsupported GateRV3 model payload version".to_string());
        return None;
    }
    let Some(arch_bytes) = architecture else {
        problems.push("Invalid GateRV3 model metadata size".to_string());
        return None;
    };
    if arch_bytes.len() != GATERV3_ARCHITECTURE_SIZE
        || checkpoint.is_some_and(|c| c.len() != DIGEST_SIZE)
    {
        problems.push("Invalid GateRV3 model metadata size".to_string());
        return None;
    }
    let vals = read_u32s(arch_bytes)?;
    let (input_channels, scale, height, width, base_channels, output_channels, tensors, operations) = (
        vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7],
    );
    if (input_channels, output_channels, scale, base_channels) != (3, 3, 1, 32)
        || (height != 8 && height != 16)
        || height != width
    {
        problems.push("Unsupported GateRV3 model architecture or padding alignment".to_string());
    }

    let mut op_kinds: Vec<(String, u32)> = Vec::new();
    let schedule_size = (tensors as u64)
        .checked_mul(TENSOR_SPEC_SIZE as u64)
        .and_then(|s| s.checked_add((operations as u64) * (OPERATION_SIZE as u64)));

    if let Some(sched) = schedule
        && (2..=2000).contains(&operations)
        && tensors == operations + 1
        && Some(sched.len() as u64) == schedule_size
        && (1..=MAX_WEIGHT_BYTES).contains(&weight_bytes)
    {
        let split = (tensors as usize) * TENSOR_SPEC_SIZE;
        let specs: Vec<(i32, i32)> = sched[..split]
            .as_chunks::<TENSOR_SPEC_SIZE>()
            .0
            .iter()
            .map(|c| {
                (
                    i32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    i32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                )
            })
            .collect();
        let ops: Vec<[i32; 11]> = sched[split..]
            .as_chunks::<OPERATION_SIZE>()
            .0
            .iter()
            .map(|c| {
                let mut arr = [0i32; 11];
                for (i, slot) in arr.iter_mut().enumerate() {
                    let off = i * 4;
                    *slot = i32::from_le_bytes([c[off], c[off + 1], c[off + 2], c[off + 3]]);
                }
                arr
            })
            .collect();
        let deepest = if height == 8 { 3 } else { 4 };
        if specs.iter().any(|&(level, channels)| {
            !(-1..=deepest).contains(&level) || !(1..=2560).contains(&channels)
        }) {
            problems.push("Invalid GateRV3 tensor description".to_string());
        } else if specs.iter().map(|&(level, _)| level).max() != Some(deepest) {
            problems
                .push("GateRV3 padding alignment does not match the schedule depth".to_string());
        }
        if specs.first().copied() != Some((0, 3)) || specs.last().copied() != Some((0, 3)) {
            problems.push("Invalid GateRV3 RGB shape".to_string());
        }
        for (index, op) in ops.iter().enumerate() {
            let kind_raw = op[0];
            let kind = GateRV3Op::from_i32(kind_raw);
            let out = op[1];
            let inputs = &op[2..6];
            let weights = &op[6..9];
            let mut ended = false;
            let mut invalid =
                usize::try_from(out) != Ok(index + 1) || kind.is_none() || inputs[0] < 0;
            invalid |= (kind == Some(GateRV3Op::Pack)) != (index == 0)
                || (kind == Some(GateRV3Op::Rgb)) != (index + 1 == ops.len());
            for &item in inputs {
                invalid |= item < -1
                    || usize::try_from(item).is_ok_and(|item| item > index)
                    || (ended && item != -1);
                ended |= item < 0;
            }
            for &weight in weights {
                invalid |= weight < -1
                    || u64::try_from(weight)
                        .is_ok_and(|weight| weight % 256 != 0 || weight >= weight_bytes);
            }
            if invalid {
                problems.push(format!("Invalid native model operation {index}"));
                break;
            }
        }
        for op in &ops {
            let name = GateRV3Op::from_i32(op[0])
                .map(GateRV3Op::name)
                .map(str::to_string)
                .unwrap_or_else(|| format!("kind {}", op[0]));
            if let Some((_, count)) = op_kinds.iter_mut().find(|(k, _)| *k == name) {
                *count += 1;
            } else {
                op_kinds.push((name, 1));
            }
        }
    } else {
        problems.push("Invalid GateRV3 execution data or weights".to_string());
    }

    Some(GateRV3Metadata {
        input_channels,
        output_channels,
        base_channels,
        scale,
        alignment: height,
        tensors,
        operations,
        weight_bytes,
        checkpoint: checkpoint.map(hex_lower),
        op_kinds,
    })
}

fn read_gaterv2(
    schema: u32,
    architecture: Option<&[u8]>,
    table: Option<&[u8]>,
    weight_bytes: u64,
    checkpoint: Option<&[u8]>,
    problems: &mut Vec<String>,
) -> Option<GateRV2Metadata> {
    if schema != ModelFamily::GateRV2.expected_schema() {
        problems.push("Unsupported GateRV2 model payload version".to_string());
        return None;
    }
    let Some(arch) = architecture else {
        problems.push("Invalid GateRV2 model metadata size".to_string());
        return None;
    };
    if arch.len() != GATERV2_ARCHITECTURE_SIZE || checkpoint.is_some_and(|c| c.len() != DIGEST_SIZE)
    {
        problems.push("Invalid GateRV2 model metadata size".to_string());
        return None;
    }
    let mut r = BinaryReader::new(arch);
    let input_channels = r.read_u32().ok()?;
    let output_channels = r.read_u32().ok()?;
    let scale = r.read_u32().ok()?;
    let alignment = r.read_u32().ok()?;
    let base = r.read_u32().ok()?;
    let levels = r.read_u32().ok()? as usize;
    let latent = r.read_u32().ok()?;
    let eps = r.read_f32().ok()?;
    let mut depths = [0u32; 8];
    for slot in &mut depths {
        *slot = r.read_u32().ok()?;
    }
    let encoder_all = &depths[..GATERV2_MAX_LEVELS];
    let decoder_all = &depths[GATERV2_MAX_LEVELS..];
    let valid = (input_channels, output_channels, scale) == (3, 3, 1)
        && (1..=GATERV2_MAX_LEVELS).contains(&levels)
        && alignment == (1u32 << levels)
        && (16..=64).contains(&base)
        && base % 16 == 0
        && (1..=64).contains(&latent)
        && eps > 0.0
        && eps < 1.0
        && depths.iter().all(|&d| d <= 32)
        && encoder_all[levels..].iter().all(|&d| d == 0)
        && decoder_all[levels..].iter().all(|&d| d == 0);
    if !valid {
        problems.push("Unsupported GateRV2 model architecture".to_string());
        return None;
    }
    let encoder = encoder_all[..levels].to_vec();
    let decoder = decoder_all[..levels].to_vec();
    let counts = gaterv2_parameter_counts(base, &encoder, &decoder, latent);
    if let Some(table) = table
        && table.len() == counts.len() * GATERV2_PARAMETER_SIZE
        && (1..=GATERV2_MAX_WEIGHT_BYTES).contains(&weight_bytes)
    {
        let mut tr = BinaryReader::new(table);
        let mut end = 0u64;
        let mut bad = false;
        for (index, &count) in counts.iter().enumerate() {
            let Ok(offset) = tr.read_u64() else {
                bad = true;
                break;
            };
            let Ok(stored) = tr.read_u64() else {
                bad = true;
                break;
            };
            if stored != count
                || offset % 256 != 0
                || offset < end
                || offset > weight_bytes
                || count > (weight_bytes - offset) / 4
            {
                problems.push(format!("Invalid GateRV2 parameter {index}"));
                bad = true;
                break;
            }
            end = offset + count * 4;
        }
        if !bad && end != weight_bytes {
            problems.push("Unexpected trailing GateRV2 weight data".to_string());
        }
    } else {
        problems.push("Invalid GateRV2 parameter table or weights".to_string());
    }

    Some(GateRV2Metadata {
        input_channels,
        output_channels,
        base_channels: base,
        scale,
        alignment,
        encoder_depths: encoder,
        decoder_depths: decoder,
        latent_blocks: latent,
        attention_eps: eps,
        parameters: counts.len(),
        weight_bytes,
        checkpoint: checkpoint.map(hex_lower),
    })
}

fn read_moesr(
    schema: u32,
    architecture: Option<&[u8]>,
    table: Option<&[u8]>,
    weight_bytes: u64,
    checkpoint: Option<&[u8]>,
    problems: &mut Vec<String>,
) -> Option<MoESRMetadata> {
    if schema != 1 && schema != ModelFamily::MoESR.expected_schema() {
        problems.push("Unsupported MoESR model payload version".to_string());
        return None;
    }
    let expected_arch: Vec<u8> = MOESR_CONFIG.iter().flat_map(|v| v.to_le_bytes()).collect();
    if architecture != Some(expected_arch.as_slice())
        || checkpoint.is_none_or(|c| c.len() != DIGEST_SIZE)
    {
        problems.push("Unsupported MoESR model architecture or checkpoint metadata".to_string());
        return None;
    }
    // Validated just above.
    let checkpoint = checkpoint?;
    let expected = sum_aligned_256(&moesr_parameter_sizes_for(schema));
    if table.is_none() && expected == Some(weight_bytes) {
        return Some(MoESRMetadata {
            input_channels: MOESR_CONFIG[0],
            output_channels: MOESR_CONFIG[1],
            scale: MOESR_CONFIG[2],
            alignment: MOESR_CONFIG[3],
            base_channels: MOESR_CONFIG[4],
            groups: MOESR_CONFIG[5],
            full_blocks: MOESR_CONFIG[6],
            reduced_blocks: MOESR_CONFIG[7],
            full_hidden: MOESR_CONFIG[8],
            reduced_hidden: MOESR_CONFIG[9],
            weight_bytes,
            checkpoint: hex_lower(checkpoint),
        });
    }
    problems.push("Invalid MoESR weight layout".to_string());
    None
}

fn read_smosr(
    schema: u32,
    architecture: Option<&[u8]>,
    table: Option<&[u8]>,
    weight_bytes: u64,
    checkpoint: Option<&[u8]>,
    problems: &mut Vec<String>,
) -> Option<SMoSRMetadata> {
    if schema != 1 && schema != ModelFamily::SMoSR.expected_schema() {
        problems.push("Unsupported SMoSR model payload version".to_string());
        return None;
    }
    let expected_arch: Vec<u8> = SMOSR_CONFIG.iter().flat_map(|v| v.to_le_bytes()).collect();
    if architecture
        .is_none_or(|a| a.len() != SMOSR_ARCHITECTURE_SIZE || a != expected_arch.as_slice())
        || checkpoint.is_none_or(|c| c.len() != DIGEST_SIZE)
    {
        problems.push("Unsupported SMoSR model architecture or checkpoint metadata".to_string());
        return None;
    }
    // Validated just above.
    let checkpoint = checkpoint?;
    let mut expected = 0u64;
    let elem = if schema == 1 { 2u64 } else { 4u64 };
    for &(cin, cout, k) in &SMOSR_FILTERS {
        for size in [cin * cout * k * k * elem, cout * 4] {
            expected = align_up_256(expected, size)?;
        }
    }
    if table.is_none() && expected == weight_bytes {
        return Some(SMoSRMetadata {
            input_channels: SMOSR_CONFIG[0],
            output_channels: SMOSR_CONFIG[1],
            scale: SMOSR_CONFIG[2],
            reflection_padding: SMOSR_CONFIG[3],
            base_channels: SMOSR_CONFIG[4],
            first_blocks: SMOSR_CONFIG[5],
            middle_blocks: SMOSR_CONFIG[6],
            end_blocks: SMOSR_CONFIG[7],
            weight_bytes,
            checkpoint: hex_lower(checkpoint),
        });
    }
    problems.push("Invalid SMoSR weight layout".to_string());
    None
}

fn read_figsr(
    schema: u32,
    architecture: Option<&[u8]>,
    schedule: Option<&[u8]>,
    weight_bytes: u64,
    checkpoint: Option<&[u8]>,
    problems: &mut Vec<String>,
) -> Option<FiGSRMetadata> {
    if schema != ModelFamily::FiGSR.expected_schema() {
        problems.push(format!("FiGSR payload schema {schema} is not supported"));
    }
    let expected_arch: Vec<u8> = FIGSR_CONFIG.iter().flat_map(|v| v.to_le_bytes()).collect();
    if architecture
        .is_none_or(|a| a.len() != FIGSR_ARCHITECTURE_SIZE || a != expected_arch.as_slice())
    {
        problems.push("Unsupported FiGSR architecture".to_string());
    }
    let expected = sum_aligned_256(&figsr_parameter_sizes());
    if schedule.is_some() || expected != Some(weight_bytes) {
        problems.push("Invalid FiGSR weights or schedule".to_string());
    }
    let Some(ckpt) = checkpoint.filter(|c| c.len() == DIGEST_SIZE) else {
        problems.push("Invalid FiGSR checkpoint digest".to_string());
        return None;
    };
    if !problems.is_empty() {
        return None;
    }
    Some(FiGSRMetadata {
        input_channels: FIGSR_CONFIG[0],
        output_channels: FIGSR_CONFIG[1],
        scale: FIGSR_CONFIG[2],
        reflection_padding: FIGSR_CONFIG[3],
        alignment: FIGSR_CONFIG[4],
        base_channels: FIGSR_CONFIG[5],
        blocks_per_group: FIGSR_CONFIG[6],
        hidden_channels: FIGSR_CONFIG[7],
        fourier_channels: FIGSR_CONFIG[8],
        square_kernel: FIGSR_CONFIG[9],
        band_kernel: FIGSR_CONFIG[10],
        weight_bytes,
        checkpoint: hex_lower(ckpt),
    })
}

fn read_gfisrv2(
    schema: u32,
    architecture: Option<&[u8]>,
    table: Option<&[u8]>,
    weight_bytes: u64,
    checkpoint: Option<&[u8]>,
    problems: &mut Vec<String>,
) -> Option<GFISRv2Metadata> {
    if schema != ModelFamily::GFISRv2.expected_schema() {
        problems.push("Unsupported GFISRv2 model payload version".to_string());
        return None;
    }
    let expected_arch: Vec<u8> = GFISRV2_CONFIG
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    if architecture
        .is_none_or(|a| a.len() != GFISRV2_ARCHITECTURE_SIZE || a != expected_arch.as_slice())
        || checkpoint.is_none_or(|c| c.len() != DIGEST_SIZE)
    {
        problems.push("Unsupported GFISRv2 model architecture or checkpoint metadata".to_string());
        return None;
    }
    // Validated just above.
    let checkpoint = checkpoint?;
    let expected = sum_aligned_256(&gfisrv2_parameter_sizes());
    if table.is_none() && expected == Some(weight_bytes) {
        return Some(GFISRv2Metadata {
            input_channels: GFISRV2_CONFIG[0],
            output_channels: GFISRV2_CONFIG[1],
            scale: GFISRV2_CONFIG[2],
            base_channels: GFISRV2_CONFIG[3],
            blocks: GFISRV2_CONFIG[4],
            hidden_channels: GFISRV2_CONFIG[5],
            fourier_channels: GFISRV2_CONFIG[6],
            weight_bytes,
            checkpoint: hex_lower(checkpoint),
        });
    }
    problems.push("Invalid GFISRv2 weight layout".to_string());
    None
}

fn read_mosr(
    schema: u32,
    architecture: Option<&[u8]>,
    table: Option<&[u8]>,
    weight_bytes: u64,
    checkpoint: Option<&[u8]>,
    problems: &mut Vec<String>,
) -> Option<MoSRMetadata> {
    if schema != ModelFamily::MoSR.expected_schema() {
        problems.push("Unsupported MoSR model payload version".to_string());
        return None;
    }
    let Some(arch) = architecture else {
        problems.push("Invalid MoSR model metadata size".to_string());
        return None;
    };
    let Some(ckpt) = checkpoint else {
        problems.push("Invalid MoSR model metadata size".to_string());
        return None;
    };
    if arch.len() != MOSR_ARCHITECTURE_SIZE || ckpt.len() != DIGEST_SIZE {
        problems.push("Invalid MoSR model metadata size".to_string());
        return None;
    }
    let vals = read_u32s(arch)?;
    let (
        input_channels,
        output_channels,
        scale,
        blocks,
        dim,
        hidden,
        kernel_size,
        upsampler,
        dysample_groups,
        flags,
    ) = (
        vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7], vals[8], vals[9],
    );
    let upsampler_kind = MosrUpsampler::from_u32(upsampler);
    let mut valid = (input_channels, output_channels) == (3, 3)
        && (1..=8).contains(&scale)
        && (1..=64).contains(&blocks)
        && (16..=256).contains(&dim)
        && dim % 8 == 0
        && (dim..=4 * dim).contains(&hidden)
        && kernel_size % 2 == 1
        && (1..=31).contains(&kernel_size)
        && upsampler_kind.is_some()
        && flags == 0;
    if upsampler_kind == Some(MosrUpsampler::Dys) {
        valid = valid && scale >= 2 && dysample_groups > 0 && dim % dysample_groups == 0;
    } else {
        valid = valid && dysample_groups == 0;
    }
    let Some(upsampler_str) = upsampler_kind.filter(|_| valid).map(MosrUpsampler::name) else {
        problems.push("Unsupported MoSR model architecture".to_string());
        return None;
    };
    let expected = mosr_parameter_sizes(&MosrLayoutSpec {
        input_channels,
        output_channels,
        scale,
        blocks,
        dim,
        hidden,
        kernel_size,
        upsampler,
        dysample_groups,
    })
    .and_then(|s| sum_aligned_256(&s));
    if table.is_some() || expected != Some(weight_bytes) {
        problems.push("Invalid MoSR weight layout".to_string());
        return None;
    }
    Some(MoSRMetadata {
        input_channels,
        output_channels,
        scale,
        blocks,
        dim,
        hidden,
        kernel_size,
        upsampler: upsampler_str.to_string(),
        dysample_groups,
        flags,
        weight_bytes,
        checkpoint: hex_lower(ckpt),
    })
}

fn read_esrgan(
    schema: u32,
    architecture: Option<&[u8]>,
    table: Option<&[u8]>,
    weight_bytes: u64,
    checkpoint: Option<&[u8]>,
    problems: &mut Vec<String>,
) -> Option<EsrganMetadata> {
    if schema != ModelFamily::ESRGAN.expected_schema() {
        problems.push("Unsupported ESRGAN model payload version".to_string());
        return None;
    }
    let Some(arch) = architecture else {
        problems.push("Invalid ESRGAN model metadata size".to_string());
        return None;
    };
    let Some(ckpt) = checkpoint else {
        problems.push("Invalid ESRGAN model metadata size".to_string());
        return None;
    };
    if arch.len() != ESRGAN_ARCHITECTURE_SIZE || ckpt.len() != DIGEST_SIZE {
        problems.push("Invalid ESRGAN model metadata size".to_string());
        return None;
    }
    let vals = read_u32s(arch)?;
    let (
        input_channels,
        output_channels,
        scale,
        shuffle_factor,
        num_blocks,
        num_filters,
        growth_channels,
        upsample_stages,
        flags,
    ) = (
        vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7], vals[8],
    );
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
        problems.push("Unsupported ESRGAN model architecture".to_string());
        return None;
    }
    let expected = esrgan_parameter_sizes(&EsrganLayoutSpec {
        input_channels,
        output_channels,
        scale,
        shuffle_factor,
        num_blocks,
        num_filters,
        growth_channels,
        upsample_stages,
    })
    .and_then(|s| sum_aligned_256(&s));
    if table.is_some() || expected != Some(weight_bytes) {
        problems.push("Invalid ESRGAN weight layout".to_string());
        return None;
    }
    Some(EsrganMetadata {
        input_channels,
        output_channels,
        scale,
        shuffle_factor,
        num_blocks,
        num_filters,
        growth_channels,
        upsample_stages,
        flags,
        weight_bytes,
        checkpoint: hex_lower(ckpt),
    })
}

fn read_dat2(
    schema: u32,
    architecture: Option<&[u8]>,
    table: Option<&[u8]>,
    weight_bytes: u64,
    checkpoint: Option<&[u8]>,
    problems: &mut Vec<String>,
) -> Option<Dat2Metadata> {
    if schema != ModelFamily::DAT2.expected_schema() {
        problems.push("Unsupported DAT2 model payload version".to_string());
        return None;
    }
    let expected_arch: Vec<u8> = DAT2_CONFIG.iter().flat_map(|v| v.to_le_bytes()).collect();
    if architecture
        .is_none_or(|a| a.len() != DAT2_ARCHITECTURE_SIZE || a != expected_arch.as_slice())
        || checkpoint.is_none_or(|c| c.len() != DIGEST_SIZE)
    {
        problems.push("Unsupported DAT2 model architecture or checkpoint metadata".to_string());
        return None;
    }
    let checkpoint = checkpoint?;
    let expected = sum_aligned_256(&dat2_parameter_sizes());
    if table.is_none() && expected == Some(weight_bytes) {
        return Some(Dat2Metadata {
            input_channels: DAT2_CONFIG[0],
            output_channels: DAT2_CONFIG[1],
            scale: DAT2_CONFIG[2],
            embed_dim: DAT2_CONFIG[3],
            residual_groups: DAT2_CONFIG[4],
            depth: DAT2_CONFIG[5],
            heads: DAT2_CONFIG[6],
            split_h: DAT2_CONFIG[7],
            split_w: DAT2_CONFIG[8],
            hidden_channels: DAT2_CONFIG[9],
            feature_channels: DAT2_CONFIG[10],
            weight_bytes,
            checkpoint: hex_lower(checkpoint),
        });
    }
    problems.push("Invalid DAT2 weight layout".to_string());
    None
}

fn read_span(
    schema: u32,
    architecture: Option<&[u8]>,
    table: Option<&[u8]>,
    weight_bytes: u64,
    checkpoint: Option<&[u8]>,
    problems: &mut Vec<String>,
) -> Option<SpanMetadata> {
    if schema != ModelFamily::SPAN.expected_schema() {
        problems.push("Unsupported SPAN model payload version".to_string());
        return None;
    }
    let expected_arch: Vec<u8> = SPAN_CONFIG.iter().flat_map(|v| v.to_le_bytes()).collect();
    if architecture != Some(expected_arch.as_slice())
        || checkpoint.is_none_or(|c| c.len() != DIGEST_SIZE)
    {
        problems.push("Unsupported SPAN model architecture or checkpoint metadata".to_string());
        return None;
    }
    let checkpoint = checkpoint?;
    let sizes: Vec<u64> = SPAN_FILTERS
        .iter()
        .flat_map(|&(cin, cout, k)| [(cin * cout * k * k * 4) as u64, (cout * 4) as u64])
        .collect();
    if table.is_none() && sum_aligned_256(&sizes) == Some(weight_bytes) {
        return Some(SpanMetadata {
            input_channels: SPAN_CONFIG[0],
            output_channels: SPAN_CONFIG[1],
            scale: SPAN_CONFIG[2],
            base_channels: SPAN_CONFIG[3],
            blocks: SPAN_CONFIG[4],
            weight_bytes,
            checkpoint: hex_lower(checkpoint),
        });
    }
    problems.push("Invalid SPAN weight layout".to_string());
    None
}

fn read_fdat(
    schema: u32,
    architecture: Option<&[u8]>,
    table: Option<&[u8]>,
    weight_bytes: u64,
    checkpoint: Option<&[u8]>,
    problems: &mut Vec<String>,
) -> Option<FdatMetadata> {
    if schema != ModelFamily::FDAT.expected_schema() {
        problems.push("Unsupported FDAT model payload version".to_string());
        return None;
    }
    let layout = architecture.and_then(FdatLayoutSpec::parse);
    let checkpoint = checkpoint.filter(|c| c.len() == DIGEST_SIZE);
    let (Some(layout), Some(checkpoint)) = (layout, checkpoint) else {
        problems.push("Unsupported FDAT model architecture or checkpoint metadata".to_string());
        return None;
    };
    let sizes: Vec<u64> = layout
        .parameter_counts()
        .iter()
        .map(|&count| count as u64 * 4)
        .collect();
    if table.is_some() || sum_aligned_256(&sizes) != Some(weight_bytes) {
        problems.push("Invalid FDAT weight layout".to_string());
        return None;
    }
    Some(FdatMetadata {
        layout,
        weight_bytes,
        checkpoint: hex_lower(checkpoint),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_package_bytes(family: u32, schema: u32, sections: &[(u32, &[u8])]) -> Vec<u8> {
        let mut offset = HEADER_SIZE + (sections.len() as u64) * (SECTION_SIZE as u64);
        let mut table = Vec::with_capacity(sections.len() * SECTION_SIZE);
        let mut body_len = 0u64;
        for &(kind, data) in sections {
            table.extend_from_slice(&kind.to_le_bytes());
            table.extend_from_slice(&0u32.to_le_bytes());
            table.extend_from_slice(&offset.to_le_bytes());
            table.extend_from_slice(&(data.len() as u64).to_le_bytes());
            offset += data.len() as u64;
            body_len += data.len() as u64;
        }
        let total = HEADER_SIZE + (table.len() as u64) + body_len;

        let mut prefix = Vec::with_capacity(PREFIX_SIZE);
        prefix.extend_from_slice(MAGIC);
        prefix.extend_from_slice(&VERSION.to_le_bytes());
        prefix.extend_from_slice(&family.to_le_bytes());
        prefix.extend_from_slice(&schema.to_le_bytes());
        prefix.extend_from_slice(&(sections.len() as u32).to_le_bytes());
        prefix.extend_from_slice(&total.to_le_bytes());

        let mut hasher = Sha256::new();
        hasher.update(&prefix);
        hasher.update(&table);
        for &(_, data) in sections {
            hasher.update(data);
        }
        let digest: [u8; DIGEST_SIZE] = hasher.finalize().into();

        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(&prefix);
        out.extend_from_slice(&digest);
        out.extend_from_slice(&table);
        for &(_, data) in sections {
            out.extend_from_slice(data);
        }
        out
    }

    #[test]
    fn inspect_matches_written_moesr_package() {
        let dir = tempfile::tempdir().unwrap();
        let arch: Vec<u8> = MOESR_CONFIG.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ckpt = vec![0xabu8; DIGEST_SIZE];
        for schema in [1, ModelFamily::MoESR.expected_schema()] {
            let path = dir.path().join(format!("moesr-s{schema}.ummodel"));
            let weight_len = sum_aligned_256(&moesr_parameter_sizes_for(schema)).unwrap() as usize;
            let weights = vec![0u8; weight_len];
            let bytes = build_package_bytes(
                ModelFamily::MoESR.id(),
                schema,
                &[(1, &arch), (3, &weights), (4, &ckpt)],
            );
            std::fs::write(&path, bytes).unwrap();

            let info = inspect_model(&path).unwrap();
            assert!(
                info.supported(),
                "schema {schema} problems: {:?}",
                info.problems
            );
            assert_eq!(info.family_name, Some("moesr"));
            assert_eq!(info.schema, schema);
            assert!(matches!(info.payload, Some(ModelPayload::MoESR(_))));
        }
    }

    #[test]
    fn inspect_reports_unknown_family_as_problem() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("unknown.ummodel");
        let payload = [1u8, 2, 3, 4];
        let bytes = build_package_bytes(999, 1, &[(1, &payload)]);
        std::fs::write(&path, bytes).unwrap();

        let info = inspect_model(&path).unwrap();
        assert!(!info.supported());
        assert_eq!(info.family_name, None);
        assert!(info.payload.is_none());
        assert_eq!(
            info.problems,
            vec!["Kernel family 999 is not supported by this build".to_string()]
        );
    }
}
