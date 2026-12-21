use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
#[cfg(feature = "cuda")]
use std::sync::Arc;
use std::time::Instant;

#[cfg(feature = "cuda")]
use pemulih_gambar_common::Digest;
use pemulih_gambar_common::model::IoDesc;
use pemulih_gambar_common::{
    ModelInfo, ModelPackage, Precision, Shape, TileLayout, TilingConstraints, TilingOptions,
};
#[cfg(feature = "cuda")]
use pemulih_gambar_cuda::PrimaryContext;

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::{open_auto, open_kernel};
use crate::tiler::PageBuffers;
#[cfg(feature = "cuda")]
use crate::tiler::{PageTiler, run_tiled as tiler_run};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum CacheStatus {
    #[default]
    Disabled = 0,
    Miss = 1,
    Hit = 2,
    Rebuilt = 3,
    Unavailable = 4,
}

#[derive(Debug, Clone, Default)]
pub struct SessionInfo {
    pub cache_status: CacheStatus,
    pub prepared_input: Option<Shape>,
    pub buffer_bytes: [u64; 4],
    pub startup_device_used_bytes: [u64; 4],
    pub model_load_ms: f64,
    pub shape_setup_ms: [f64; 4],
}

#[derive(Debug, Clone, Default)]
pub struct MemoryInfo {
    pub buffer_bytes: [u64; 4],
    pub device_free: u64,
    pub device_total: u64,
}

/// Which GPU API runs the kernels. Vulkan supports host input and GPU page tiling, and
/// only in builds with the `vulkan` feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Backend {
    #[cfg_attr(all(feature = "cuda", not(target_os = "macos")), default)]
    Cuda,
    Vulkan,
    Hip,
    /// Tries CUDA, AMD HIP, and Vulkan in that order when the session opens.
    /// Skips backends disabled at build time. macOS opens Vulkan directly.
    /// Each backend interprets `device_id` as an index into its own devices.
    /// [`InferenceSession::backend`] tells which one opened.
    #[cfg_attr(not(all(feature = "cuda", not(target_os = "macos"))), default)]
    Auto,
}

#[derive(Debug, Clone)]
pub struct SessionOptions {
    pub backend: Backend,
    pub device_id: i32,
    pub precision: Precision,
    pub enable_cuda_graph: bool,
    pub cache_dir: Option<PathBuf>,
    pub dll_dirs: Vec<PathBuf>,
    /// Backend-specific kernel switches. HIP ignores this map.
    pub kernel_options: BTreeMap<String, i64>,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            backend: Backend::default(),
            device_id: 0,
            precision: Precision::Mixed,
            enable_cuda_graph: true,
            cache_dir: None,
            dll_dirs: Vec::new(),
            kernel_options: BTreeMap::new(),
        }
    }
}

pub struct InferenceSession {
    kernel: Box<dyn KernelSession>,
    #[cfg(feature = "cuda")]
    tiler: Option<PageTiler>,
    model_load_ms: f64,
    model_path: PathBuf,
    #[cfg(feature = "cuda")]
    digest: Digest,
    options: SessionOptions,
    requested_backend: Backend,
    fallback: Option<String>,
    #[cfg(feature = "cuda")]
    edge_package: Option<Arc<ModelPackage>>,
    /// Keeps the CUDA context alive until the fields above have freed their modules, streams and
    /// buffers, so it must stay the last field.
    #[cfg(feature = "cuda")]
    _context: Option<PrimaryContext>,
}

impl InferenceSession {
    pub fn open(model_path: impl AsRef<Path>, options: SessionOptions) -> Result<Self> {
        if options.device_id < 0 {
            return Err(InferError::InvalidArgument(
                "device_id must be a non-negative device index".into(),
            ));
        }
        let model_path = std::path::absolute(model_path)?;
        let start = Instant::now();
        let package = ModelPackage::open(&model_path)?;
        #[cfg(feature = "cuda")]
        let digest = package.digest;
        let mut options = options;
        let requested_backend = options.backend;
        let mut open = |backend| {
            options.backend = backend;
            let kernel = open_kernel(&package, &options)?;
            #[cfg(feature = "cuda")]
            let context = (backend == Backend::Cuda)
                .then(|| PrimaryContext::retain(options.device_id))
                .transpose()?;
            #[cfg(feature = "cuda")]
            let kernel = (kernel, context);
            Ok(kernel)
        };
        let (kernel, fallback) = match requested_backend {
            Backend::Auto => open_auto(open)?,
            backend => (open(backend)?, None),
        };
        #[cfg(feature = "cuda")]
        let (kernel, context) = kernel;
        let model_load_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            kernel,
            #[cfg(feature = "cuda")]
            tiler: None,
            model_load_ms,
            model_path,
            #[cfg(feature = "cuda")]
            digest,
            options,
            requested_backend,
            fallback,
            #[cfg(feature = "cuda")]
            edge_package: None,
            #[cfg(feature = "cuda")]
            _context: context,
        })
    }

    /// The backend that runs the session; never [`Backend::Auto`].
    pub fn backend(&self) -> Backend {
        self.options.backend
    }

    /// The backend the session was opened with, possibly [`Backend::Auto`].
    pub const fn requested_backend(&self) -> Backend {
        self.requested_backend
    }

    /// Errors from the backends that failed before [`Backend::Auto`] opened the session.
    pub fn backend_fallback(&self) -> Option<&str> {
        self.fallback.as_deref()
    }

    pub const fn precision(&self) -> Precision {
        self.options.precision
    }

    pub const fn device_id(&self) -> i32 {
        self.options.device_id
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn model_info(&self) -> ModelInfo {
        self.kernel.model_info()
    }

    pub fn tiling_constraints(&self) -> TilingConstraints {
        self.kernel.tiling_constraints()
    }

    pub fn tensors(&self) -> IoDesc {
        self.kernel.tensors()
    }

    pub fn describe(&self, shape: Shape) -> Result<IoDesc> {
        self.kernel.describe(shape)
    }

    pub fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        self.kernel.estimate_memory(shape)
    }

    pub fn prepare(&mut self, shape: Shape) -> Result<()> {
        self.kernel.prepare_shape(shape)
    }

    pub fn run(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let io = self.kernel.describe(shape)?;
        if (input.len() as u64) < io.input.bytes || (output.len() as u64) < io.output.bytes {
            return Err(InferError::InvalidArgument(format!(
                "Contiguous input and output require {} and {} bytes, respectively",
                io.input.bytes, io.output.bytes
            )));
        }
        self.kernel.run_host(shape, input, output)
    }

    pub fn run_tiled(
        &mut self,
        height: u32,
        width: u32,
        options: TilingOptions,
        input: &[u8],
        output: &mut [u8],
        variable: bool,
    ) -> Result<()> {
        let needs_edge = variable || options.layout != TileLayout::Default;
        let page = PageBuffers {
            height,
            width,
            input,
            output,
        };
        #[cfg(feature = "cuda")]
        if self.options.backend == Backend::Cuda {
            return self.run_tiled_cuda(page, options, needs_edge);
        }
        self.kernel.run_tiled_native(page, options, needs_edge)
    }

    #[cfg(feature = "cuda")]
    fn run_tiled_cuda(
        &mut self,
        page: PageBuffers<'_>,
        options: TilingOptions,
        needs_edge: bool,
    ) -> Result<()> {
        if needs_edge {
            let kernel = &mut *self.kernel;
            let tiler = &mut self.tiler;
            let device_id = self.options.device_id;
            let edge_package = &mut self.edge_package;
            let model_path = &self.model_path;
            let digest = self.digest;
            let sess_options = &self.options;
            let edge_open = |base: &dyn KernelSession| -> Result<Box<dyn KernelSession>> {
                if let Some(cloned) = base.clone_shared() {
                    return Ok(cloned);
                }
                let package = match edge_package {
                    Some(package) => package,
                    None => {
                        let loaded = ModelPackage::open(model_path)?;
                        if loaded.digest != digest {
                            return Err(InferError::InvalidArgument(
                                "The pemulih-gambar model package changed while the variable tiler session was open".into(),
                            ));
                        }
                        edge_package.insert(Arc::new(loaded))
                    }
                };
                open_kernel(package, sess_options)
            };
            tiler_run(kernel, tiler, device_id, page, options, Some(edge_open))
        } else {
            tiler_run::<fn(&dyn KernelSession) -> Result<Box<dyn KernelSession>>>(
                &mut *self.kernel,
                &mut self.tiler,
                self.options.device_id,
                page,
                options,
                None,
            )
        }
    }

    pub fn session_info(&self) -> SessionInfo {
        let mut info = self.kernel.session_info();
        info.model_load_ms = self.model_load_ms;
        info
    }

    pub fn cache_message(&self) -> &str {
        self.kernel.cache_message()
    }

    pub fn kernel_message(&self) -> String {
        self.kernel.kernel_message()
    }

    pub fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        #[allow(unused_mut)]
        let mut stats = self.kernel.diagnostics();
        #[cfg(feature = "cuda")]
        if let Some(tiler) = &self.tiler {
            let used = i64::try_from(tiler.page_device_used()).unwrap_or(i64::MAX);
            stats.push(("tiler_page_device_used_bytes", used));
        }
        stats
    }
}
