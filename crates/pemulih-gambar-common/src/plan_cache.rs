use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use sha2::{Digest as Sha2Digest, Sha256};

use crate::binary::BinaryReader;
use crate::package::Digest;
use crate::{CommonError, Result};

pub const PLAN_FORMAT_VERSION: u32 = 1;
const MAGIC: &[u8; 8] = b"UMZIPLAN";
const CHECKSUM_OFFSET: usize = 64;
const HEADER_SIZE: usize = 96;

pub fn plan_path(directory: impl AsRef<Path>, kernel: &str, key: &Digest) -> PathBuf {
    let mut name = String::with_capacity(kernel.len() + 1 + key.len() * 2 + 7);
    name.push_str(kernel);
    name.push('_');
    for byte in key {
        use std::fmt::Write;
        let _ = write!(name, "{byte:02x}");
    }
    name.push_str(".umplan");
    directory.as_ref().join(name)
}

fn plan_checksum(prefix: &[u8], payload: &[u8]) -> Digest {
    let mut hasher = Sha256::new();
    hasher.update(prefix);
    hasher.update(payload);
    hasher.finalize().into()
}

pub struct PlanCacheFile;

impl PlanCacheFile {
    pub fn read(
        path: impl AsRef<Path>,
        family: u32,
        schema: u32,
        key: &Digest,
        limit: usize,
    ) -> Result<Vec<u8>> {
        let path = path.as_ref();
        let size = fs::metadata(path)?.len();
        if size < HEADER_SIZE as u64 || size > limit as u64 {
            return Err(CommonError::InvalidFormat(
                "Invalid .umplan file size".into(),
            ));
        }
        let bytes = fs::read(path)?;
        if bytes.len() as u64 != size {
            return Err(CommonError::InvalidFormat("Incomplete .umplan file".into()));
        }

        let mut reader = BinaryReader::new(&bytes);
        if reader.take(8)? != MAGIC
            || reader.read_u32()? != PLAN_FORMAT_VERSION
            || reader.read_u32()? != family
            || reader.read_u32()? != schema
            || reader.read_u32()? != 0
            || reader.read_u64()? != size
            || reader.take(32)? != key
        {
            return Err(CommonError::InvalidFormat(
                "Incompatible .umplan header or key".into(),
            ));
        }
        let expected = reader.take(32)?;
        let payload = &bytes[HEADER_SIZE..];
        let actual = plan_checksum(&bytes[..CHECKSUM_OFFSET], payload);
        if expected != actual {
            return Err(CommonError::InvalidFormat(
                ".umplan checksum mismatch".into(),
            ));
        }
        Ok(payload.to_vec())
    }

    pub fn write(
        path: impl AsRef<Path>,
        family: u32,
        schema: u32,
        key: &Digest,
        payload: &[u8],
        limit: usize,
    ) -> Result<()> {
        let path = path.as_ref();
        let total = HEADER_SIZE
            .checked_add(payload.len())
            .ok_or_else(|| CommonError::InvalidFormat(".umplan file size overflow".into()))?;
        if total > limit {
            return Err(CommonError::InvalidFormat(
                ".umplan file size limit exceeded".into(),
            ));
        }

        let mut header = Vec::with_capacity(HEADER_SIZE);
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&PLAN_FORMAT_VERSION.to_le_bytes());
        header.extend_from_slice(&family.to_le_bytes());
        header.extend_from_slice(&schema.to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes());
        header.extend_from_slice(&(total as u64).to_le_bytes());
        header.extend_from_slice(key);
        let checksum = plan_checksum(&header, payload);
        header.extend_from_slice(&checksum);
        debug_assert_eq!(header.len(), HEADER_SIZE);

        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let mut temp = tempfile::NamedTempFile::new_in(parent)?;
        temp.write_all(&header)?;
        temp.write_all(payload)?;
        temp.as_file().sync_all()?;
        let _file: File = temp.persist(path).map_err(|e| e.error)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_and_read_plan_cache() {
        let dir = tempfile::tempdir().unwrap();
        let key = [0xabu8; 32];
        let path = plan_path(dir.path(), "smosr", &key);
        let payload = b"plan-json-payload";
        PlanCacheFile::write(&path, 5, 1, &key, payload, 4096).unwrap();
        let loaded = PlanCacheFile::read(&path, 5, 1, &key, 4096).unwrap();
        assert_eq!(loaded, payload);
    }
}
