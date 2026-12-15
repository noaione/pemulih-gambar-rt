use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use pemulih_gambar_common::Digest;
use pemulih_gambar_common::binary::BinaryReader;
use pemulih_gambar_common::plan_cache::{PlanCacheFile, plan_path};

use crate::sys::cublaslt::CublasLtMatmulAlgo;

pub type PlanShape = [i32; 5];

#[derive(Debug, Clone, Copy, Default)]
pub struct GemmChoice {
    pub algorithm: CublasLtMatmulAlgo,
    pub workspace: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ConvChoice {
    pub algorithm: u32,
    pub math: u32,
    pub workspace: u64,
}

#[derive(Debug, Clone, Default)]
pub struct JsonPlanChoice {
    pub math: u32,
    pub workspace: u64,
    pub json: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum PlanCacheStatus {
    #[default]
    Disabled = 0,
    Miss = 1,
    Hit = 2,
    Rebuilt = 3,
    Unavailable = 4,
}

pub struct CudaPlanCache {
    family: u32,
    schema: u32,
    store_json: bool,
    path: Option<PathBuf>,
    dirty: bool,
    pub status: PlanCacheStatus,
    pub diagnostic: String,
    pub gemms: BTreeMap<PlanShape, GemmChoice>,
    pub convolutions: BTreeMap<PlanShape, ConvChoice>,
    pub json_plans: BTreeMap<PlanShape, JsonPlanChoice>,
}

impl CudaPlanCache {
    const RECORD_LIMIT: usize = 2000;
    const MAX_JSON_BYTES: usize = 256 * 1024;

    pub const fn new(family: u32, schema: u32, store_json: bool) -> Self {
        Self {
            family,
            schema,
            store_json,
            path: None,
            dirty: false,
            status: PlanCacheStatus::Disabled,
            diagnostic: String::new(),
            gemms: BTreeMap::new(),
            convolutions: BTreeMap::new(),
            json_plans: BTreeMap::new(),
        }
    }

    const fn file_limit(&self) -> usize {
        if self.store_json {
            1024 * 1024
        } else {
            256 * 1024
        }
    }

    pub fn unavailable(&mut self, msg: impl Into<String>) {
        self.status = PlanCacheStatus::Unavailable;
        self.diagnostic = msg.into();
    }

    fn read_shape_key(
        reader: &mut BinaryReader<'_>,
        index: usize,
        previous: PlanShape,
    ) -> Result<PlanShape, String> {
        let mut key = [0i32; 5];
        for dim in &mut key {
            let v = reader.read_u32().map_err(|e| e.to_string())?;
            *dim = i32::try_from(v).map_err(|_| "Invalid .umplan dimension")?;
        }
        if index > 0 && key <= previous {
            return Err("Unordered or repeated .umplan key".into());
        }
        Ok(key)
    }

    /// Appends `key`; false when a dimension is negative and cannot be stored.
    fn write_shape_key(out: &mut Vec<u8>, key: PlanShape) -> bool {
        for dim in key {
            let Ok(dim) = u32::try_from(dim) else {
                return false;
            };
            out.extend_from_slice(&dim.to_le_bytes());
        }
        true
    }

    pub fn open(&mut self, directory: &Path, kernel: &str, key: &Digest) {
        if directory.as_os_str().is_empty() {
            return;
        }
        let base = match std::path::absolute(directory) {
            Ok(b) => b,
            Err(e) => {
                self.unavailable(e.to_string());
                return;
            }
        };
        if let Err(e) = std::fs::create_dir_all(&base) {
            self.unavailable(e.to_string());
            return;
        }
        let path = plan_path(&base, kernel, key);
        self.path = Some(path.clone());
        if !path.exists() {
            self.status = PlanCacheStatus::Miss;
            return;
        }

        let bytes =
            match PlanCacheFile::read(&path, self.family, self.schema, key, self.file_limit()) {
                Ok(b) => b,
                Err(pemulih_gambar_common::CommonError::Io(e)) => {
                    self.unavailable(e.to_string());
                    return;
                }
                Err(e) => {
                    self.status = PlanCacheStatus::Rebuilt;
                    self.diagnostic = e.to_string();
                    return;
                }
            };

        let parse = (|| -> Result<(), String> {
            let mut reader = BinaryReader::new(&bytes);
            let gemm_count = reader.read_u32().map_err(|e| e.to_string())? as usize;
            let conv_count = reader.read_u32().map_err(|e| e.to_string())? as usize;
            let algo_size = reader.read_u32().map_err(|e| e.to_string())? as usize;
            if gemm_count > Self::RECORD_LIMIT
                || conv_count > Self::RECORD_LIMIT
                || algo_size != std::mem::size_of::<CublasLtMatmulAlgo>()
            {
                return Err("Invalid CUDA .umplan payload header".into());
            }
            let json_count = if self.store_json {
                reader.read_u32().map_err(|e| e.to_string())? as usize
            } else {
                0
            };
            if json_count > Self::RECORD_LIMIT {
                return Err("Invalid CUDA .umplan JSON record count".into());
            }

            let mut prev = [0i32; 5];
            for i in 0..gemm_count {
                let k = Self::read_shape_key(&mut reader, i, prev)?;
                let workspace = reader.read_u64().map_err(|e| e.to_string())?;
                let algo_bytes = reader.take(algo_size).map_err(|e| e.to_string())?;
                let mut algorithm = CublasLtMatmulAlgo::default();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        algo_bytes.as_ptr(),
                        (&mut algorithm as *mut CublasLtMatmulAlgo).cast(),
                        algo_size,
                    );
                }
                self.gemms.insert(
                    k,
                    GemmChoice {
                        algorithm,
                        workspace,
                    },
                );
                prev = k;
            }

            prev = [0i32; 5];
            for i in 0..conv_count {
                let k = Self::read_shape_key(&mut reader, i, prev)?;
                let algorithm = reader.read_u32().map_err(|e| e.to_string())?;
                let math = reader.read_u32().map_err(|e| e.to_string())?;
                let workspace = reader.read_u64().map_err(|e| e.to_string())?;
                self.convolutions.insert(
                    k,
                    ConvChoice {
                        algorithm,
                        math,
                        workspace,
                    },
                );
                prev = k;
            }

            if self.store_json {
                prev = [0i32; 5];
                for i in 0..json_count {
                    let k = Self::read_shape_key(&mut reader, i, prev)?;
                    let math = reader.read_u32().map_err(|e| e.to_string())?;
                    let workspace = reader.read_u64().map_err(|e| e.to_string())?;
                    let len = reader.read_u32().map_err(|e| e.to_string())? as usize;
                    if len == 0 || len > Self::MAX_JSON_BYTES {
                        return Err("Invalid .umplan JSON size".into());
                    }
                    let text_bytes = reader.take(len).map_err(|e| e.to_string())?;
                    let json = String::from_utf8(text_bytes.to_vec())
                        .map_err(|_| "Invalid UTF-8 in .umplan JSON".to_string())?;
                    self.json_plans.insert(
                        k,
                        JsonPlanChoice {
                            math,
                            workspace,
                            json,
                        },
                    );
                    prev = k;
                }
            }

            if !reader.is_empty() {
                return Err("Unexpected .umplan payload data".into());
            }
            Ok(())
        })();

        match parse {
            Ok(()) => self.status = PlanCacheStatus::Hit,
            Err(err) => {
                self.gemms.clear();
                self.convolutions.clear();
                self.json_plans.clear();
                self.status = PlanCacheStatus::Rebuilt;
                self.diagnostic = err;
            }
        }
    }

    pub fn record_tuning(&mut self) {
        self.dirty = true;
        if self.status == PlanCacheStatus::Hit {
            self.status = PlanCacheStatus::Rebuilt;
            self.diagnostic = "A cached plan was missing or did not pass backend validation".into();
        }
    }

    pub fn save(&mut self, key: &Digest) {
        if !self.dirty || self.status == PlanCacheStatus::Unavailable {
            return;
        }
        let Some(path) = &self.path else {
            return;
        };
        if self.gemms.len() > Self::RECORD_LIMIT
            || self.convolutions.len() > Self::RECORD_LIMIT
            || self.json_plans.len() > Self::RECORD_LIMIT
        {
            self.unavailable("CUDA .umplan record limit exceeded");
            return;
        }

        let (Ok(gemm_count), Ok(conv_count), Ok(json_count), Ok(algo_size)) = (
            u32::try_from(self.gemms.len()),
            u32::try_from(self.convolutions.len()),
            u32::try_from(self.json_plans.len()),
            u32::try_from(std::mem::size_of::<CublasLtMatmulAlgo>()),
        ) else {
            self.unavailable("CUDA .umplan record limit exceeded");
            return;
        };

        let mut payload = Vec::new();
        payload.extend_from_slice(&gemm_count.to_le_bytes());
        payload.extend_from_slice(&conv_count.to_le_bytes());
        payload.extend_from_slice(&algo_size.to_le_bytes());
        if self.store_json {
            payload.extend_from_slice(&json_count.to_le_bytes());
        }

        for (&k, choice) in &self.gemms {
            if !Self::write_shape_key(&mut payload, k) {
                self.unavailable("Invalid .umplan dimension");
                return;
            }
            payload.extend_from_slice(&choice.workspace.to_le_bytes());
            let algo_bytes = unsafe {
                std::slice::from_raw_parts(
                    (&choice.algorithm as *const CublasLtMatmulAlgo).cast::<u8>(),
                    std::mem::size_of::<CublasLtMatmulAlgo>(),
                )
            };
            payload.extend_from_slice(algo_bytes);
        }

        for (&k, choice) in &self.convolutions {
            if !Self::write_shape_key(&mut payload, k) {
                self.unavailable("Invalid .umplan dimension");
                return;
            }
            payload.extend_from_slice(&choice.algorithm.to_le_bytes());
            payload.extend_from_slice(&choice.math.to_le_bytes());
            payload.extend_from_slice(&choice.workspace.to_le_bytes());
        }

        if self.store_json {
            for (&k, choice) in &self.json_plans {
                let json_len = u32::try_from(choice.json.len()).ok().filter(|_| {
                    !choice.json.is_empty() && choice.json.len() <= Self::MAX_JSON_BYTES
                });
                let Some(json_len) = json_len else {
                    self.unavailable("Invalid .umplan JSON size");
                    return;
                };
                if !Self::write_shape_key(&mut payload, k) {
                    self.unavailable("Invalid .umplan dimension");
                    return;
                }
                payload.extend_from_slice(&choice.math.to_le_bytes());
                payload.extend_from_slice(&choice.workspace.to_le_bytes());
                payload.extend_from_slice(&json_len.to_le_bytes());
                payload.extend_from_slice(choice.json.as_bytes());
            }
        }

        if let Err(e) = PlanCacheFile::write(
            path,
            self.family,
            self.schema,
            key,
            &payload,
            self.file_limit(),
        ) {
            self.unavailable(e.to_string());
        }
    }
}
