use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use sha2::{Digest as Sha2Digest, Sha256};

use crate::binary::BinaryReader;
use crate::{CommonError, ModelFamily, Result};

pub const MAGIC: &[u8; 8] = b"UMZINPKG";
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 64;
pub const SECTION_ENTRY_SIZE: usize = 24;
pub const MAX_SECTIONS: u32 = 32;
pub const MAX_PACKAGE_SIZE: u64 = 1 << 30;

pub type Digest = [u8; 32];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionBounds {
    pub id: u32,
    pub offset: usize,
    pub length: usize,
}

/// Parsed and SHA-256 verified `.ummodel` container.
#[derive(Debug, Clone)]
pub struct ModelPackage {
    bytes: Vec<u8>,
    pub path: Option<PathBuf>,
    pub family: ModelFamily,
    pub raw_family: u32,
    pub schema: u32,
    pub digest: Digest,
    sections: BTreeMap<u32, SectionBounds>,
}

impl ModelPackage {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let meta = fs::metadata(path)?;
        let size = meta.len();
        if size < HEADER_SIZE as u64 || size > MAX_PACKAGE_SIZE {
            return Err(CommonError::InvalidFormat(
                "Invalid pemulih-gambar model package size".into(),
            ));
        }
        let bytes = fs::read(path)?;
        if bytes.len() as u64 != size {
            return Err(CommonError::InvalidFormat(
                "Could not read the complete pemulih-gambar model package".into(),
            ));
        }
        let mut pkg = Self::from_bytes(bytes)?;
        pkg.path = Some(std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()));
        Ok(pkg)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let size = bytes.len() as u64;
        if bytes.len() < HEADER_SIZE || size > MAX_PACKAGE_SIZE {
            return Err(CommonError::InvalidFormat(
                "Invalid pemulih-gambar model package size".into(),
            ));
        }

        let mut reader = BinaryReader::new(&bytes);
        if reader.take(8)? != MAGIC {
            return Err(CommonError::InvalidFormat(
                "Invalid pemulih-gambar model package magic".into(),
            ));
        }
        if reader.read_u32()? != VERSION {
            return Err(CommonError::InvalidFormat(
                "Unsupported pemulih-gambar model package version".into(),
            ));
        }
        let raw_family = reader.read_u32()?;
        let schema = reader.read_u32()?;
        let count = reader.read_u32()?;
        let declared_size = reader.read_u64()?;
        if raw_family == 0
            || schema == 0
            || count == 0
            || count > MAX_SECTIONS
            || declared_size != size
        {
            return Err(CommonError::InvalidFormat(
                "Invalid pemulih-gambar model package header".into(),
            ));
        }
        let expected_checksum = reader.take(32)?;

        let mut hasher = Sha256::new();
        hasher.update(&bytes[..32]);
        hasher.update(&bytes[HEADER_SIZE..]);
        let digest: Digest = hasher.finalize().into();
        if expected_checksum != digest {
            return Err(CommonError::InvalidFormat(
                "pemulih-gambar model package checksum mismatch".into(),
            ));
        }

        let mut position = HEADER_SIZE + (count as usize) * SECTION_ENTRY_SIZE;
        if position > bytes.len() {
            return Err(CommonError::InvalidFormat(
                "Truncated pemulih-gambar model section table".into(),
            ));
        }

        let mut sections = BTreeMap::new();
        let mut previous = 0u32;
        for _ in 0..count {
            let id = reader.read_u32()?;
            let reserved = reader.read_u32()?;
            let offset = reader.read_u64()?;
            let length = reader.read_u64()?;
            let invalid =
                || CommonError::InvalidFormat("Invalid pemulih-gambar model section table".into());
            let len_usize = usize::try_from(length).map_err(|_| invalid())?;
            if id <= previous
                || reserved != 0
                || offset != position as u64
                || len_usize == 0
                || len_usize > bytes.len() - position
            {
                return Err(invalid());
            }
            sections.insert(
                id,
                SectionBounds {
                    id,
                    offset: position,
                    length: len_usize,
                },
            );
            position += len_usize;
            previous = id;
        }
        if position != bytes.len() {
            return Err(CommonError::InvalidFormat(
                "Unexpected trailing pemulih-gambar model data".into(),
            ));
        }

        let family = ModelFamily::from_id(raw_family)?;
        Ok(Self {
            bytes,
            path: None,
            family,
            raw_family,
            schema,
            digest,
            sections,
        })
    }

    pub fn section(&self, id: u32) -> &[u8] {
        self.sections
            .get(&id)
            .map(|s| &self.bytes[s.offset..s.offset + s.length])
            .unwrap_or(&[])
    }

    pub fn sections(&self) -> impl Iterator<Item = SectionBounds> + '_ {
        self.sections.values().copied()
    }
}

/// Serializes an `.ummodel` package with sections sorted by ascending ID.
pub fn write_package(family: u32, schema: u32, sections: &[(u32, &[u8])]) -> Result<Vec<u8>> {
    let mut sections = sections.to_vec();
    sections.sort_by_key(|(id, _)| *id);
    if family < 1
        || schema < 1
        || sections.is_empty()
        || sections.len() > MAX_SECTIONS as usize
        || sections.iter().any(|(id, _)| *id < 1)
        || sections.windows(2).any(|pair| pair[0].0 == pair[1].0)
    {
        return Err(CommonError::InvalidFormat(
            "Invalid pemulih-gambar model family, schema, or section IDs".into(),
        ));
    }
    let mut offset = (HEADER_SIZE + sections.len() * SECTION_ENTRY_SIZE) as u64;
    let mut table = Vec::with_capacity(sections.len() * SECTION_ENTRY_SIZE);
    for (id, content) in &sections {
        if content.is_empty() {
            return Err(CommonError::InvalidFormat(format!(
                "Empty model section {id}"
            )));
        }
        table.extend(id.to_le_bytes());
        table.extend(0u32.to_le_bytes());
        table.extend(offset.to_le_bytes());
        table.extend((content.len() as u64).to_le_bytes());
        offset += content.len() as u64;
    }
    if offset > MAX_PACKAGE_SIZE {
        return Err(CommonError::InvalidFormat(
            "Invalid pemulih-gambar model package size".into(),
        ));
    }
    let mut prefix = Vec::with_capacity(32);
    prefix.extend(MAGIC);
    for value in [VERSION, family, schema, sections.len() as u32] {
        prefix.extend(value.to_le_bytes());
    }
    prefix.extend(offset.to_le_bytes());

    let mut digest = Sha256::new();
    digest.update(&prefix);
    digest.update(&table);
    let mut file = Vec::with_capacity(offset as usize);
    file.extend(&prefix);
    file.extend([0; 32]);
    file.extend(&table);
    for (_, content) in &sections {
        digest.update(content);
        file.extend(*content);
    }
    file[prefix.len()..prefix.len() + 32].copy_from_slice(&digest.finalize());
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_valid_package(family: u32, schema: u32, payload: &[u8]) -> Vec<u8> {
        let total = (HEADER_SIZE + SECTION_ENTRY_SIZE + payload.len()) as u64;
        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&family.to_le_bytes());
        out.extend_from_slice(&schema.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&total.to_le_bytes());
        out.extend_from_slice(&[0u8; 32]); // checksum placeholder

        // Section 1
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&((HEADER_SIZE + SECTION_ENTRY_SIZE) as u64).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(payload);

        let mut hasher = Sha256::new();
        hasher.update(&out[..32]);
        hasher.update(&out[HEADER_SIZE..]);
        let digest: Digest = hasher.finalize().into();
        out[32..64].copy_from_slice(&digest);
        out
    }

    #[test]
    fn roundtrip_valid_package() {
        let bytes = build_valid_package(ModelFamily::SMoSR.id(), 2, b"arch-meta");
        let pkg = ModelPackage::from_bytes(bytes).expect("valid package");
        assert_eq!(pkg.family, ModelFamily::SMoSR);
        assert_eq!(pkg.schema, 2);
        assert_eq!(pkg.section(1), b"arch-meta");
        assert!(pkg.section(2).is_empty());
    }

    #[test]
    fn rejects_checksum_mismatch() {
        let mut bytes = build_valid_package(1, 1, b"hello");
        bytes[HEADER_SIZE + SECTION_ENTRY_SIZE] ^= 0xff;
        assert!(ModelPackage::from_bytes(bytes).is_err());
    }
}
