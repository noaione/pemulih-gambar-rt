//! Write the shared `.ummodel` container, delegating to `pemulih_gambar_common`.

use crate::{ExportError, Result};

/// Sections are written in ascending ID order.
pub fn write_package(family: u32, schema: u32, sections: &[(u32, &[u8])]) -> Result<Vec<u8>> {
    pemulih_gambar_common::write_package(family, schema, sections)
        .map_err(|e| ExportError::Unsupported(e.to_string()))
}

#[cfg(test)]
mod tests {
    use pemulih_gambar_common::ModelPackage;

    use super::*;

    #[test]
    fn package_reads_back() {
        let bytes = write_package(1, 1, &[(3, b"weights"), (1, b"arch")]).unwrap();
        let package = ModelPackage::from_bytes(bytes).unwrap();
        assert_eq!(package.section(1), b"arch");
        assert_eq!(package.section(3), b"weights");
        assert!(write_package(1, 1, &[(1, b"")]).is_err());
        assert!(write_package(1, 1, &[(1, b"a"), (1, b"b")]).is_err());
    }
}
