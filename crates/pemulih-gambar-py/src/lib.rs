mod model_info;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use model_info::{
    Dat2Model, EsrganModel, FdatModel, FiGSRModel, GFISRv2Model, GateRV2Model, GateRV3Model,
    MoESRModel, MoSRModel, ModelInfo, ModelSection, SMoSRModel, SpanModel, export_model,
    peek_model, to_py_path,
};
use numpy::npyffi::PY_ARRAY_API;
use numpy::{
    Element, IntoPyArray, PyArray3, PyArray4, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods,
    PyUntypedArray, PyUntypedArrayMethods, dtype, ndarray,
};
use pemulih_gambar_common::model::Dtype;
use pemulih_gambar_common::tiling::{
    OverlapMethod, PageFormat, PlanTilesInput, SHAPE_BUCKET, TileLayout, TilingOptions, plan_tiles,
};
use pemulih_gambar_rt::{
    Backend, CacheStatus, InferError, InferenceSession as RustSession, Precision,
    SessionOptions as RustOptions, Shape,
};
use pyo3::exceptions::{PyKeyError, PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// Reads `output_dtype`: `True` for float32 output, `False` for uint8 or when omitted.
fn raw_output(output_dtype: Option<Bound<'_, PyAny>>) -> PyResult<bool> {
    let Some(dt) = output_dtype else {
        return Ok(false);
    };
    let py = dt.py();
    let requested = PyArrayDescr::new(py, &dt)?;
    if requested.is_equiv_to(&dtype::<f32>(py)) {
        Ok(true)
    } else if requested.is_equiv_to(&dtype::<u8>(py)) {
        Ok(false)
    } else {
        Err(PyValueError::new_err(
            "output_dtype must be uint8 or float32",
        ))
    }
}

/// Turns any array-like (NumPy array, torch tensor, nested list) into an ndarray
/// with its own dtype, as `np.asarray` does; the caller checks the dtype.
fn as_ndarray<'py>(ob: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyUntypedArray>> {
    if let Ok(array) = ob.cast::<PyUntypedArray>() {
        return Ok(array.clone());
    }
    let py = ob.py();
    // SAFETY: `ob` is a live object; a null dtype and zero flags ask NumPy for a
    // plain conversion, and the returned new reference is owned by the `Bound`.
    let converted = unsafe {
        let ptr = PY_ARRAY_API.PyArray_FromAny(
            py,
            ob.as_ptr(),
            std::ptr::null_mut(),
            0,
            0,
            0,
            std::ptr::null_mut(),
        );
        Bound::from_owned_ptr_or_err(py, ptr)?
    };
    Ok(converted.cast_into::<PyUntypedArray>()?)
}

/// The error for tiling arguments that are negative or too large for the tiler.
fn invalid_tiling() -> PyErr {
    PyValueError::new_err("Invalid GPU tiling dimensions or overlap")
}

/// Shape of a NumPy input as the `u32` dimensions the runtime takes.
fn array_dims(shape: &[usize]) -> PyResult<Vec<u32>> {
    shape
        .iter()
        .map(|&d| {
            u32::try_from(d).map_err(|_| PyValueError::new_err("input dimension is out of range"))
        })
        .collect()
}

/// Runs one forward pass straight into a new NumPy array of the output shape.
/// `zeros` uses NumPy's calloc, so the buffer is not filled twice.
fn run_into<T: Element>(
    py: Python<'_>,
    sess: &mut RustSession,
    shape: Shape,
    input: &[u8],
    dims: [u32; 4],
) -> PyResult<Py<PyAny>> {
    let out = PyArray4::<T>::zeros(py, dims.map(|d| d as usize), false);
    {
        let mut view = out.readwrite();
        let slice = view
            .as_slice_mut()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        // SAFETY: plain-old-data elements viewed as bytes, same length and lifetime.
        let bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast(), std::mem::size_of_val(slice))
        };
        sess.run(shape, input, bytes).map_err(to_py_err)?;
    }
    Ok(out.into_any().unbind())
}

/// Reads one byte count from a dict built by `estimate_tiled_memory`.
fn estimate_u64(estimate: &Bound<'_, PyDict>, key: &str) -> PyResult<u64> {
    estimate
        .get_item(key)?
        .ok_or_else(|| PyKeyError::new_err(key.to_owned()))?
        .extract()
}

fn to_py_err(err: InferError) -> PyErr {
    match err {
        InferError::OutOfMemory(msg) => PyMemoryError::new_err(msg),
        InferError::InvalidArgument(msg) => PyValueError::new_err(msg),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

#[pyclass(module = "pemulih_gambar._native", frozen)]
pub struct TensorInfo {
    #[pyo3(get)]
    pub name: String,
    shape: Py<PyTuple>,
    #[pyo3(get, name = "type")]
    pub tensor_type: String,
}

#[pymethods]
impl TensorInfo {
    #[getter]
    fn shape(&self, py: Python<'_>) -> Py<PyTuple> {
        self.shape.clone_ref(py)
    }
}

#[pyclass(module = "pemulih_gambar._native", from_py_object)]
#[derive(Clone)]
pub struct SessionOptions {
    #[pyo3(get, set)]
    pub precision: String,
    #[pyo3(get, set)]
    pub device_id: i32,
    #[pyo3(get, set)]
    pub cache_dir: Option<PathBuf>,
    #[pyo3(get, set)]
    pub enable_cuda_graph: bool,
    #[pyo3(get, set)]
    pub dll_dirs: Vec<PathBuf>,
    #[pyo3(get, set)]
    pub kernel_options: BTreeMap<String, i64>,
    #[pyo3(get, set)]
    pub backend: String,
}

#[pymethods]
impl SessionOptions {
    #[new]
    #[pyo3(signature = (
        precision = "mixed".to_string(),
        device_id = 0,
        cache_dir = None,
        enable_cuda_graph = true,
        dll_dirs = Vec::new(),
        kernel_options = BTreeMap::new(),
        backend = backend_str(Backend::default()).to_string()
    ))]
    fn new(
        precision: String,
        device_id: i32,
        cache_dir: Option<PathBuf>,
        enable_cuda_graph: bool,
        dll_dirs: Vec<PathBuf>,
        kernel_options: BTreeMap<String, i64>,
        backend: String,
    ) -> Self {
        Self {
            precision,
            device_id,
            cache_dir,
            enable_cuda_graph,
            dll_dirs,
            kernel_options,
            backend,
        }
    }
}

#[pyclass(module = "pemulih_gambar._native")]
pub struct InferenceSession {
    inner: Mutex<Option<RustSession>>,
}

impl InferenceSession {
    fn lock_session(&self) -> PyResult<MutexGuard<'_, Option<RustSession>>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("The pemulih-gambar session lock is poisoned"))
    }
}

const fn precision_str(precision: Precision) -> &'static str {
    match precision {
        Precision::Fp32 => "fp32",
        Precision::Mixed => "mixed",
        Precision::Fp16 => "fp16",
    }
}

const fn backend_str(backend: Backend) -> &'static str {
    match backend {
        Backend::Cuda => "cuda",
        Backend::Vulkan => "vulkan",
        Backend::Hip => "hip",
        Backend::Metal => "metal",
        Backend::Auto => "auto",
    }
}

fn open_ref(guard: &Option<RustSession>) -> PyResult<&RustSession> {
    guard
        .as_ref()
        .ok_or_else(|| PyRuntimeError::new_err("The pemulih-gambar session is closed"))
}

fn open_mut(guard: &mut Option<RustSession>) -> PyResult<&mut RustSession> {
    guard
        .as_mut()
        .ok_or_else(|| PyRuntimeError::new_err("The pemulih-gambar session is closed"))
}

fn cache_status_str(status: CacheStatus) -> &'static str {
    match status {
        CacheStatus::Disabled => "disabled",
        CacheStatus::Miss => "miss",
        CacheStatus::Hit => "hit",
        CacheStatus::Rebuilt => "rebuilt",
        CacheStatus::Unavailable => "unavailable",
    }
}

fn tensor_info_py(py: Python<'_>, name: &str, dims: &[u32], dtype: Dtype) -> PyResult<TensorInfo> {
    let dynamic_names = ["batch", "channels", "height", "width"];
    let mut shape = Vec::with_capacity(dims.len());
    for (i, &dim) in dims.iter().enumerate() {
        if dim == 0 {
            let label = if dims.len() == 4 {
                dynamic_names[i].to_string()
            } else {
                format!("dim{i}")
            };
            shape.push(label.into_pyobject(py)?.into_any().unbind());
        } else {
            shape.push(dim.into_pyobject(py)?.into_any().unbind());
        }
    }
    let shape = PyTuple::new(py, shape)?.unbind();
    let tensor_type = match dtype {
        Dtype::Float32 => "tensor(float)",
        Dtype::Float16 => "tensor(float16)",
    };
    Ok(TensorInfo {
        name: name.to_string(),
        shape,
        tensor_type: tensor_type.to_string(),
    })
}

#[pymethods]
impl InferenceSession {
    #[new]
    #[pyo3(signature = (model_path, sess_options = None))]
    fn new(model_path: PathBuf, sess_options: Option<SessionOptions>) -> PyResult<Self> {
        let opts = sess_options.unwrap_or_else(|| {
            SessionOptions::new(
                "mixed".to_string(),
                0,
                None,
                true,
                Vec::new(),
                BTreeMap::new(),
                backend_str(Backend::default()).to_string(),
            )
        });
        let backend = match opts.backend.as_str() {
            "cuda" => Backend::Cuda,
            "vulkan" => Backend::Vulkan,
            "hip" => Backend::Hip,
            "metal" => Backend::Metal,
            "auto" => Backend::Auto,
            _ => {
                return Err(PyValueError::new_err(
                    "backend must be 'cuda', 'vulkan', 'hip', 'metal', or 'auto'",
                ));
            }
        };
        let precision = match opts.precision.as_str() {
            "mixed" => Precision::Mixed,
            "fp16" => Precision::Fp16,
            "fp32" => Precision::Fp32,
            _ => {
                return Err(PyValueError::new_err(
                    "precision must be 'mixed', 'fp16', or 'fp32'",
                ));
            }
        };
        let rust_opts = RustOptions {
            backend,
            device_id: opts.device_id,
            precision,
            enable_cuda_graph: opts.enable_cuda_graph,
            cache_dir: opts.cache_dir,
            dll_dirs: opts.dll_dirs,
            kernel_options: opts.kernel_options,
        };
        let session = RustSession::open(model_path, rust_opts).map_err(to_py_err)?;
        Ok(Self {
            inner: Mutex::new(Some(session)),
        })
    }

    fn close(&self) -> PyResult<()> {
        *self.lock_session()? = None;
        Ok(())
    }

    fn __enter__(slf: Py<Self>) -> PyResult<Py<Self>> {
        Ok(slf)
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, _args: Vec<Py<PyAny>>) -> PyResult<()> {
        self.close()
    }

    #[getter]
    fn closed(&self) -> PyResult<bool> {
        Ok(self.lock_session()?.is_none())
    }

    #[getter]
    fn kernel(&self) -> PyResult<&'static str> {
        let guard = self.lock_session()?;
        Ok(open_ref(&guard)?.model_info().kernel)
    }

    #[getter]
    fn scale_factor(&self) -> PyResult<u32> {
        let guard = self.lock_session()?;
        Ok(open_ref(&guard)?.model_info().scale)
    }

    #[getter]
    fn context(&self) -> PyResult<u32> {
        let guard = self.lock_session()?;
        Ok(open_ref(&guard)?.model_info().context)
    }

    fn get_inputs(&self, py: Python<'_>) -> PyResult<Vec<TensorInfo>> {
        let io = {
            let guard = self.lock_session()?;
            open_ref(&guard)?.tensors()
        };
        Ok(vec![tensor_info_py(
            py,
            io.input.name,
            io.input.shape.as_slice(),
            io.input.dtype,
        )?])
    }

    fn get_outputs(&self, py: Python<'_>) -> PyResult<Vec<TensorInfo>> {
        let io = {
            let guard = self.lock_session()?;
            open_ref(&guard)?.tensors()
        };
        Ok(vec![tensor_info_py(
            py,
            io.output.name,
            io.output.shape.as_slice(),
            io.output.dtype,
        )?])
    }

    fn prepare(&self, shape: Vec<u32>) -> PyResult<()> {
        let shape = Shape::from_dims(&shape).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut guard = self.lock_session()?;
        open_mut(&mut guard)?.prepare(shape).map_err(to_py_err)
    }

    fn estimate_memory<'py>(
        &self,
        py: Python<'py>,
        shape: Vec<u32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let shape = Shape::from_dims(&shape).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mem = {
            let guard = self.lock_session()?;
            open_ref(&guard)?
                .estimate_memory(shape)
                .map_err(to_py_err)?
        };
        let buffers = PyDict::new(py);
        buffers.set_item("weights", mem.buffer_bytes[0])?;
        buffers.set_item("activations", mem.buffer_bytes[1])?;
        buffers.set_item("workspace", mem.buffer_bytes[2])?;
        buffers.set_item("rgb_io", mem.buffer_bytes[3])?;
        let shape_bytes = mem.buffer_bytes[1] + mem.buffer_bytes[2] + mem.buffer_bytes[3];

        let dict = PyDict::new(py);
        dict.set_item("shape", PyTuple::new(py, shape.as_slice())?)?;
        dict.set_item("buffer_bytes", buffers)?;
        dict.set_item("shape_bytes", shape_bytes)?;
        dict.set_item("total_bytes", mem.buffer_bytes[0] + shape_bytes)?;
        dict.set_item("device_free_bytes", mem.device_free)?;
        dict.set_item("device_total_bytes", mem.device_total)?;
        Ok(dict)
    }

    /// The backend that runs the session: "cuda", "vulkan", "hip", or "metal".
    fn get_backend(&self) -> PyResult<&'static str> {
        let guard = self.lock_session()?;
        Ok(backend_str(open_ref(&guard)?.backend()))
    }

    fn __repr__(&self) -> PyResult<String> {
        let guard = self.lock_session()?;
        let Some(sess) = guard.as_ref() else {
            return Ok("InferenceSession(closed)".into());
        };
        let mut backend = format!("backend='{}'", backend_str(sess.backend()));
        if sess.requested_backend() == Backend::Auto {
            backend.push_str(", requested_backend='auto'");
        }
        Ok(format!(
            "InferenceSession(model='{}', kernel='{}', {backend}, precision='{}', device_id={})",
            sess.model_path().display(),
            sess.model_info().kernel,
            precision_str(sess.precision()),
            sess.device_id(),
        ))
    }

    fn get_session_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let guard = self.lock_session()?;
        let sess = open_ref(&guard)?;
        let info = sess.session_info();
        let stages = PyDict::new(py);
        stages.set_item("model", info.model_load_ms)?;
        stages.set_item("shape_allocation", info.shape_setup_ms[0])?;
        stages.set_item("plans", info.shape_setup_ms[1])?;
        stages.set_item("allocation_warmup", info.shape_setup_ms[2])?;
        stages.set_item("capture", info.shape_setup_ms[3])?;

        let diagnostics = PyDict::new(py);
        for (name, val) in sess.diagnostics() {
            diagnostics.set_item(name, val)?;
        }

        let buffers = PyDict::new(py);
        buffers.set_item("weights", info.buffer_bytes[0])?;
        buffers.set_item("activations", info.buffer_bytes[1])?;
        buffers.set_item("workspace", info.buffer_bytes[2])?;
        buffers.set_item("rgb_io", info.buffer_bytes[3])?;

        let dict = PyDict::new(py);
        dict.set_item("backend", backend_str(sess.backend()))?;
        dict.set_item("requested_backend", backend_str(sess.requested_backend()))?;
        dict.set_item("backend_fallback", sess.backend_fallback())?;
        dict.set_item("stages_ms", stages)?;
        dict.set_item("cache_status", cache_status_str(info.cache_status))?;
        dict.set_item("cache_message", sess.cache_message())?;
        dict.set_item("kernel_message", sess.kernel_message())?;
        dict.set_item("diagnostics", diagnostics)?;
        dict.set_item("kernel", sess.model_info().kernel)?;
        dict.set_item(
            "padded_shape",
            match info.prepared_input {
                Some(s) => PyTuple::new(py, s.as_slice())?.into_any(),
                None => py.None().into_bound(py),
            },
        )?;
        dict.set_item("buffer_bytes", buffers)?;
        if info.prepared_input.is_some() {
            let used = PyDict::new(py);
            used.set_item("context", info.startup_device_used_bytes[0])?;
            used.set_item("tuning_workspace", info.startup_device_used_bytes[1])?;
            used.set_item("tuned", info.startup_device_used_bytes[2])?;
            used.set_item("captured", info.startup_device_used_bytes[3])?;
            dict.set_item("startup_device_used_bytes", used)?;
        } else {
            dict.set_item("startup_device_used_bytes", py.None())?;
        }
        Ok(dict)
    }

    #[pyo3(signature = (output_names, input_feed))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        output_names: Option<Vec<String>>,
        input_feed: BTreeMap<String, Bound<'py, PyAny>>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let mut guard = self.lock_session()?;
        let sess = open_mut(&mut guard)?;
        let io_meta = sess.tensors();
        if let Some(names) = &output_names
            && !names.is_empty()
            && names.as_slice() != [io_meta.output.name]
        {
            return Err(PyValueError::new_err(format!(
                "output_names must be None, [], or ['{}']",
                io_meta.output.name
            )));
        }
        if input_feed.len() != 1 || !input_feed.contains_key(io_meta.input.name) {
            return Err(PyValueError::new_err(format!(
                "input_feed must contain one entry named '{}'",
                io_meta.input.name
            )));
        }
        let sample = as_ndarray(&input_feed[io_meta.input.name])?;

        match io_meta.input.dtype {
            Dtype::Float32 => {
                let arr = sample.cast::<PyArray4<f32>>().map_err(|_| {
                    PyTypeError::new_err("input must be a 4D float32 NumPy ndarray")
                })?;
                let ro = arr.readonly();
                let view = ro.as_array();
                let dims = array_dims(view.shape())?;
                let shape =
                    Shape::from_dims(&dims).map_err(|e| PyValueError::new_err(e.to_string()))?;
                let io = sess.describe(shape).map_err(to_py_err)?;
                let contiguous = view.as_standard_layout();
                let in_slice = contiguous
                    .as_slice()
                    .ok_or_else(|| PyValueError::new_err("input must be contiguous"))?;
                let in_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        in_slice.as_ptr().cast(),
                        std::mem::size_of_val(in_slice),
                    )
                };
                let od = io.output.shape.dimensions;
                Ok(vec![run_into::<f32>(py, sess, shape, in_bytes, od)?])
            }
            Dtype::Float16 => {
                let arr = sample.cast::<PyArray4<half::f16>>().map_err(|_| {
                    PyTypeError::new_err("input must be a 4D float16 NumPy ndarray")
                })?;
                let ro = arr.readonly();
                let view = ro.as_array();
                let dims = array_dims(view.shape())?;
                let shape =
                    Shape::from_dims(&dims).map_err(|e| PyValueError::new_err(e.to_string()))?;
                let io = sess.describe(shape).map_err(to_py_err)?;
                let contiguous = view.as_standard_layout();
                let in_slice = contiguous
                    .as_slice()
                    .ok_or_else(|| PyValueError::new_err("input must be contiguous"))?;
                let in_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        in_slice.as_ptr().cast(),
                        std::mem::size_of_val(in_slice),
                    )
                };
                let od = io.output.shape.dimensions;
                Ok(vec![run_into::<half::f16>(py, sess, shape, in_bytes, od)?])
            }
        }
    }

    #[pyo3(signature = (
        image,
        *,
        tile_size,
        batch_size,
        overlap = 0,
        tiling = "fixed".to_string(),
        overlap_method = "centered".to_string(),
        background = "white".to_string(),
        output_dtype = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run_tiled<'py>(
        &self,
        py: Python<'py>,
        image: Bound<'py, PyAny>,
        tile_size: i64,
        batch_size: i64,
        overlap: i64,
        tiling: String,
        overlap_method: String,
        background: String,
        output_dtype: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let layout = match tiling.as_str() {
            "fixed" | "variable" => TileLayout::Default,
            "even" => TileLayout::Even,
            "fewest-even" => TileLayout::FewestEven,
            _ => {
                return Err(PyValueError::new_err(
                    "tiling must be 'fixed', 'variable', 'even', or 'fewest-even'",
                ));
            }
        };
        let variable = tiling == "variable";
        let ov_method = match overlap_method.as_str() {
            "centered" => OverlapMethod::Centered,
            "linear" => OverlapMethod::Linear,
            _ => {
                return Err(PyValueError::new_err(
                    "overlap_method must be 'centered' or 'linear'",
                ));
            }
        };
        let bg = match background.as_str() {
            "white" => 255u32,
            "black" => 0u32,
            _ => {
                return Err(PyValueError::new_err(
                    "background must be 'white' or 'black'",
                ));
            }
        };
        let raw_out = raw_output(output_dtype)?;

        let arr = image
            .cast::<PyArray3<u8>>()
            .map_err(|_| PyTypeError::new_err("The GPU tiler expects a uint8 NumPy image"))?;
        let ro = arr.readonly();
        let shape = ro.shape();
        let mut guard = self.lock_session()?;
        let sess = open_mut(&mut guard)?;
        let io_meta = sess.tensors();
        let in_ch = io_meta.input.shape.dimensions[1] as usize;
        let out_ch = io_meta.output.shape.dimensions[1] as usize;
        if shape.len() != 3 || shape[2] != in_ch {
            return Err(PyValueError::new_err(
                "The GPU tiler expects a contiguous HWC image with the model's input channels",
            ));
        }
        let in_slice = ro
            .as_slice()
            .map_err(|_| PyValueError::new_err("The GPU tiler expects a contiguous HWC image"))?;
        let height = u32::try_from(shape[0]).map_err(|_| invalid_tiling())?;
        let width = u32::try_from(shape[1]).map_err(|_| invalid_tiling())?;
        let info = sess.model_info();
        if tile_size < 1
            || batch_size < 1
            || overlap < 0
            || height == 0
            || width == 0
            || (ov_method == OverlapMethod::Linear
                && overlap >= tile_size - 2 * (info.context as i64))
        {
            return Err(invalid_tiling());
        }

        let opts = TilingOptions {
            tile_size: u32::try_from(tile_size).map_err(|_| invalid_tiling())?,
            batch_size: u32::try_from(batch_size).map_err(|_| invalid_tiling())?,
            overlap: u32::try_from(overlap).map_err(|_| invalid_tiling())?,
            background: bg,
            output_format: if raw_out {
                PageFormat::Float32
            } else {
                PageFormat::U8
            },
            overlap_method: ov_method,
            layout,
        };
        let out_h = (height * info.scale) as usize;
        let out_w = (width * info.scale) as usize;
        if raw_out {
            let mut out_vec = vec![0f32; out_h * out_w * out_ch];
            let out_bytes: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(out_vec.as_mut_ptr().cast(), out_vec.len() * 4)
            };
            sess.run_tiled(height, width, opts, in_slice, out_bytes, variable)
                .map_err(to_py_err)?;
            let out_arr = ndarray::Array3::from_shape_vec((out_h, out_w, out_ch), out_vec)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py)
                .into_any()
                .unbind();
            Ok(out_arr)
        } else {
            let mut out_vec = vec![0u8; out_h * out_w * out_ch];
            sess.run_tiled(height, width, opts, in_slice, &mut out_vec, variable)
                .map_err(to_py_err)?;
            let out_arr = ndarray::Array3::from_shape_vec((out_h, out_w, out_ch), out_vec)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py)
                .into_any()
                .unbind();
            Ok(out_arr)
        }
    }

    #[pyo3(signature = (
        height,
        width,
        *,
        tile_size,
        batch_size,
        overlap = 0,
        tiling = "fixed".to_string(),
        overlap_method = "centered".to_string(),
        output_dtype = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn estimate_tiled_memory<'py>(
        &self,
        py: Python<'py>,
        height: i64,
        width: i64,
        tile_size: i64,
        batch_size: i64,
        overlap: i64,
        tiling: String,
        overlap_method: String,
        output_dtype: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let layout = match tiling.as_str() {
            "fixed" | "variable" => TileLayout::Default,
            "even" => TileLayout::Even,
            "fewest-even" => TileLayout::FewestEven,
            _ => {
                return Err(PyValueError::new_err(
                    "tiling must be 'fixed', 'variable', 'even', or 'fewest-even'",
                ));
            }
        };
        let variable = tiling == "variable";
        let ov_method = match overlap_method.as_str() {
            "centered" => OverlapMethod::Centered,
            "linear" => OverlapMethod::Linear,
            _ => {
                return Err(PyValueError::new_err(
                    "overlap_method must be 'centered' or 'linear'",
                ));
            }
        };
        let raw = raw_output(output_dtype)?;

        let guard = self.lock_session()?;
        let sess = open_ref(&guard)?;
        let info = sess.model_info();
        let scale = i64::from(info.scale);
        let context = i64::from(info.context);
        if height.min(width).min(tile_size).min(batch_size).min(scale) < 1
            || height.max(width).max(tile_size) * scale > i32::MAX as i64
            || batch_size > i32::MAX as i64
            || overlap < 0
            || context > (tile_size - 1) / 2
            || (context != 0 && scale != 1)
            || (ov_method == OverlapMethod::Linear && overlap >= tile_size - 2 * context)
        {
            return Err(invalid_tiling());
        }
        // The check above bounds every dimension below within positive `i32`.
        let to_i32 = |v: i64| i32::try_from(v).map_err(|_| invalid_tiling());
        let height_i = to_i32(height)?;
        let width_i = to_i32(width)?;
        let tile_i = to_i32(tile_size)?;
        let batch_i = to_i32(batch_size)?;
        let overlap_i = to_i32(overlap)?;
        let context_i = to_i32(context)?;
        let scale_i = to_i32(scale)?;

        let io = sess.tensors();
        let channels = io.input.shape.dimensions[1];
        let out_channels_n = u64::from(io.output.shape.dimensions[1]);
        let core = tile_i - 2 * context_i;
        let eff_overlap = if ov_method == OverlapMethod::Centered {
            overlap_i.min(core / 2)
        } else {
            overlap_i
        };
        let even = layout != TileLayout::Default;
        let plan = plan_tiles(
            &PlanTilesInput {
                channels,
                constraints: sess.tiling_constraints(),
                height: height_i,
                width: width_i,
                tile: tile_i,
                batch: batch_i,
                overlap: eff_overlap,
                context: context_i,
                scale: scale_i,
                variable: variable || even,
                even,
                align_even: layout == TileLayout::Even,
            },
            |s| {
                sess.describe(s)
                    .map_err(|e| pemulih_gambar_common::CommonError::InvalidInput(e.to_string()))
            },
        )
        .map_err(|e| to_py_err(InferError::Common(e)))?;

        let tile_shape = plan.groups[0].shape;
        let mem = sess.estimate_memory(tile_shape).map_err(to_py_err)?;
        let model_shape_bytes = mem.buffer_bytes[1] + mem.buffer_bytes[2] + mem.buffer_bytes[3];

        let max_input = plan
            .groups
            .iter()
            .map(|g| g.io.input.bytes)
            .max()
            .unwrap_or(0);
        let max_output = plan
            .groups
            .iter()
            .map(|g| g.io.output.bytes)
            .max()
            .unwrap_or(0);
        let out_width = u64::from(width_i as u32) * u64::from(info.scale);
        let out_height = height_i * scale_i;
        let num_pixels = out_width * u64::from(out_height as u32);
        let source_size =
            u64::from(width_i as u32) * u64::from(height_i as u32) * u64::from(channels);
        let result_size = num_pixels * out_channels_n * if raw { 4 } else { 1 };

        // CUDA flushes 8-bit pages strip by strip with or without overlap; the others only
        // with overlap.
        let cuda = sess.backend() == Backend::Cuda;
        let strip_h = if !raw && (eff_overlap > 0 || cuda) {
            let tile_h = i32::try_from(tile_shape.dimensions[2]).map_err(|_| invalid_tiling())?;
            let core_h = (if even { tile_h } else { tile_i }) - 2 * context_i;
            let output_step = 1.max(core_h - eff_overlap) * scale_i;
            plan.strip_height(out_height, core_h, output_step, context_i, scale_i)
                .map_err(|_| invalid_tiling())?
        } else {
            0
        };
        let (sum_size, weight_size) = if eff_overlap > 0 {
            let accum_pixels = if !raw && strip_h > 0 {
                out_width * u64::from(strip_h as u32)
            } else {
                num_pixels
            };
            (accum_pixels * out_channels_n * 4, accum_pixels * 4)
        } else {
            (0, 0)
        };
        // CUDA keeps 8-bit output in a ring of two strips.
        let destination_size = if raw && eff_overlap > 0 {
            0
        } else if cuda && strip_h > 0 {
            out_width * u64::from(out_height.min(strip_h.saturating_mul(2)) as u32) * out_channels_n
        } else {
            result_size
        };

        let mut arena_bytes = 0u64;
        for sz in [
            source_size,
            max_input,
            max_output,
            sum_size,
            weight_size,
            destination_size,
        ] {
            if sz > 0 {
                arena_bytes += sz.next_multiple_of(256);
            }
        }
        let needed_bytes = model_shape_bytes + arena_bytes;

        let buffers = PyDict::new(py);
        buffers.set_item("weights", mem.buffer_bytes[0])?;
        buffers.set_item("activations", mem.buffer_bytes[1])?;
        buffers.set_item("workspace", mem.buffer_bytes[2])?;
        buffers.set_item("rgb_io", mem.buffer_bytes[3])?;

        let dict = PyDict::new(py);
        let tile_tuple = PyTuple::new(py, tile_shape.as_slice())?;
        dict.set_item("shape", &tile_tuple)?;
        dict.set_item("buffer_bytes", buffers)?;
        dict.set_item("shape_bytes", model_shape_bytes)?;
        dict.set_item("total_bytes", mem.buffer_bytes[0] + model_shape_bytes)?;
        dict.set_item("device_free_bytes", mem.device_free)?;
        dict.set_item("device_total_bytes", mem.device_total)?;
        dict.set_item("tile_shape", &tile_tuple)?;
        dict.set_item("tiling_arena_bytes", arena_bytes)?;
        dict.set_item("needed_bytes", needed_bytes)?;
        Ok(dict)
    }

    #[pyo3(signature = (
        height,
        width,
        *,
        default_tile,
        batch_size = 1,
        overlap = 0,
        candidates = vec![1024, 768],
        whole_page = false,
        max_whole_tile = 2048,
        tiling = "even".to_string(),
        overlap_method = "centered".to_string(),
        output_dtype = None,
        headroom_fraction = 0.125
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fit_tile_size<'py>(
        &self,
        py: Python<'py>,
        height: i64,
        width: i64,
        default_tile: i64,
        batch_size: i64,
        overlap: i64,
        candidates: Vec<i64>,
        whole_page: bool,
        max_whole_tile: i64,
        tiling: String,
        overlap_method: String,
        output_dtype: Option<Bound<'py, PyAny>>,
        headroom_fraction: f64,
    ) -> PyResult<i64> {
        if !(0.0..1.0).contains(&headroom_fraction) {
            return Err(PyValueError::new_err("headroom_fraction must be in [0, 1)"));
        }
        if whole_page {
            let alignment = {
                let guard = self.lock_session()?;
                i64::from(SHAPE_BUCKET.max(open_ref(&guard)?.tiling_constraints().alignment))
            };
            let min_whole = candidates.iter().copied().max().unwrap_or(default_tile);
            if let Some(whole) =
                whole_page_tile(height.max(width), min_whole, max_whole_tile, alignment)
                && let Ok(est) = self.estimate_tiled_memory(
                    py,
                    height,
                    width,
                    whole,
                    batch_size,
                    overlap,
                    tiling.clone(),
                    overlap_method.clone(),
                    output_dtype.clone(),
                )
            {
                let needed: u64 = estimate_u64(&est, "needed_bytes")?;
                let free: u64 = estimate_u64(&est, "device_free_bytes")?;
                if needed <= free {
                    return Ok(whole);
                }
            }
        }
        let mut filtered: Vec<i64> = candidates
            .into_iter()
            .filter(|&t| t > default_tile)
            .collect();
        filtered.sort_unstable_by(|a, b| b.cmp(a));
        for candidate in filtered {
            if let Ok(est) = self.estimate_tiled_memory(
                py,
                height,
                width,
                candidate,
                batch_size,
                overlap,
                tiling.clone(),
                overlap_method.clone(),
                output_dtype.clone(),
            ) {
                let needed: u64 = estimate_u64(&est, "needed_bytes")?;
                let free: u64 = estimate_u64(&est, "device_free_bytes")?;
                let total: u64 = estimate_u64(&est, "device_total_bytes")?;
                // `headroom_fraction` is in [0, 1), so this is in [0, total); float-to-int
                // casts saturate and never wrap.
                let headroom = (total as f64 * headroom_fraction) as u64;
                if needed <= free.saturating_sub(headroom) {
                    return Ok(candidate);
                }
            }
        }
        Ok(default_tile)
    }
}

#[pyfunction]
#[pyo3(signature = (side, *, min_tile = 1024, max_tile = 2048, alignment = 16))]
fn whole_page_tile(side: i64, min_tile: i64, max_tile: i64, alignment: i64) -> Option<i64> {
    if side > min_tile && side <= max_tile {
        Some(((side + alignment - 1) / alignment) * alignment)
    } else {
        None
    }
}

#[pyfunction]
#[pyo3(signature = (*directories, include_cufft = false))]
fn load_cuda_libraries<'py>(
    py: Python<'py>,
    directories: Vec<PathBuf>,
    include_cufft: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let refs: Vec<&Path> = directories.iter().map(PathBuf::as_path).collect();
    let paths = pemulih_gambar_rt::load_cuda_libraries(&refs, include_cufft)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    library_paths_dict(py, paths)
}

/// Lists the providers built into this package, in automatic selection order.
#[pyfunction]
fn get_providers() -> Vec<&'static str> {
    pemulih_gambar_rt::get_providers()
        .into_iter()
        .map(backend_str)
        .collect()
}

/// Lists providers whose runtime and at least one device pass a model-independent probe.
#[pyfunction]
fn available_providers(py: Python<'_>) -> Vec<&'static str> {
    py.detach(pemulih_gambar_rt::available_providers)
        .into_iter()
        .map(backend_str)
        .collect()
}

/// Preloads inference libraries and returns a library-to-error map, with None on success.
#[pyfunction]
#[pyo3(signature = (paths = None))]
fn preload_dll_libraries(
    py: Python<'_>,
    paths: Option<Vec<PathBuf>>,
) -> PyResult<BTreeMap<&'static str, Option<String>>> {
    py.detach(|| {
        let paths = paths.unwrap_or_default();
        let directories: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
        pemulih_gambar_rt::preload_dll_libraries(&directories)
    })
    .map_err(|error| match error {
        InferError::InvalidArgument(message) => PyValueError::new_err(message),
        error => PyRuntimeError::new_err(error.to_string()),
    })
}

/// Preloads the HIP runtime and optionally hipFFT, returning library names and paths.
#[pyfunction]
#[pyo3(signature = (*directories, include_hipfft = false))]
fn load_hip_libraries<'py>(
    py: Python<'py>,
    directories: Vec<PathBuf>,
    include_hipfft: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let refs: Vec<&Path> = directories.iter().map(PathBuf::as_path).collect();
    let paths = pemulih_gambar_rt::load_hip_libraries(&refs, include_hipfft)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    library_paths_dict(py, paths)
}

fn library_paths_dict(py: Python<'_>, paths: Vec<PathBuf>) -> PyResult<Bound<'_, PyDict>> {
    let loaded = PyDict::new(py);
    for path in paths {
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            loaded.set_item(name, to_py_path(py, &path)?)?;
        }
    }
    Ok(loaded)
}

/// Lists Vulkan GPUs in `device_id` order for `backend="vulkan"` sessions; empty in a
/// build without the Vulkan backend.
#[cfg(not(feature = "vulkan"))]
#[pyfunction]
fn vulkan_devices(_py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    Ok(Vec::new())
}

/// Lists Vulkan GPUs in `device_id` order for `backend="vulkan"` sessions.
#[cfg(feature = "vulkan")]
#[pyfunction]
fn vulkan_devices(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    let adapters =
        pemulih_gambar_rt::vulkan_adapters().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    adapters
        .into_iter()
        .map(|a| {
            let d = PyDict::new(py);
            d.set_item("index", a.index)?;
            d.set_item("device_name", a.device_name)?;
            d.set_item("driver_name", a.driver_name)?;
            d.set_item("driver_info", a.driver_info)?;
            d.set_item("api_version", a.api_version)?;
            d.set_item("vendor_id", a.vendor_id)?;
            d.set_item("device_id", a.device_id)?;
            d.set_item("device_type", a.device_type)?;
            d.set_item("subgroup_size", a.subgroup_size)?;
            d.set_item("shader_float16", a.shader_float16)?;
            d.set_item("storage_buffer16", a.storage_buffer16)?;
            d.set_item("cooperative_matrix", a.cooperative_matrix)?;
            Ok(d)
        })
        .collect()
}

/// Lists HIP GPUs in `device_id` order for `backend="hip"` sessions; empty in a
/// build without the HIP backend.
#[cfg(not(feature = "hip"))]
#[pyfunction]
fn hip_devices(_py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    Ok(Vec::new())
}

/// Lists HIP GPUs in `device_id` order for `backend="hip"` sessions.
#[cfg(feature = "hip")]
#[pyfunction]
fn hip_devices(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    let devices =
        pemulih_gambar_rt::hip_adapters().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    devices
        .into_iter()
        .map(|d| {
            let dict = PyDict::new(py);
            dict.set_item("index", d.index)?;
            dict.set_item("device_name", d.device_name)?;
            dict.set_item("driver_version", d.driver_version)?;
            dict.set_item("runtime_version", d.runtime_version)?;
            dict.set_item("compute_capability_major", d.compute_capability_major)?;
            dict.set_item("compute_capability_minor", d.compute_capability_minor)?;
            dict.set_item("multiprocessor_count", d.multiprocessor_count)?;
            dict.set_item("warp_size", d.warp_size)?;
            dict.set_item("max_threads_per_block", d.max_threads_per_block)?;
            dict.set_item(
                "max_threads_per_multiprocessor",
                d.max_threads_per_multiprocessor,
            )?;
            dict.set_item(
                "max_blocks_per_multiprocessor",
                d.max_blocks_per_multiprocessor,
            )?;
            dict.set_item("clock_rate_khz", d.clock_rate_khz)?;
            dict.set_item("memory_clock_rate_khz", d.memory_clock_rate_khz)?;
            dict.set_item("memory_bus_width_bits", d.memory_bus_width_bits)?;
            dict.set_item("l2_cache_size_bytes", d.l2_cache_size_bytes)?;
            dict.set_item("max_shared_memory_per_block", d.max_shared_memory_per_block)?;
            dict.set_item(
                "shared_memory_per_multiprocessor",
                d.shared_memory_per_multiprocessor,
            )?;
            dict.set_item("pci_bus_id", d.pci_bus_id)?;
            dict.set_item("pci_device_id", d.pci_device_id)?;
            dict.set_item("pci_domain_id", d.pci_domain_id)?;
            dict.set_item("integrated", d.integrated)?;
            dict.set_item("total_memory_bytes", d.total_memory_bytes)?;
            dict.set_item("free_memory_bytes", d.free_memory_bytes)?;
            Ok(dict)
        })
        .collect()
}

/// Returns current free/used/total VRAM for one HIP device.
#[cfg(not(feature = "hip"))]
#[pyfunction]
#[pyo3(signature = (device_id = 0))]
fn hip_device_memory(_py: Python<'_>, device_id: i32) -> PyResult<Bound<'_, PyDict>> {
    let _ = device_id;
    Err(PyRuntimeError::new_err(
        "This build has no HIP backend; rebuild with the `hip` feature",
    ))
}

/// Returns current free/used/total VRAM for one HIP device.
#[cfg(feature = "hip")]
#[pyfunction]
#[pyo3(signature = (device_id = 0))]
fn hip_device_memory(py: Python<'_>, device_id: i32) -> PyResult<Bound<'_, PyDict>> {
    let info = pemulih_gambar_rt::hip_device_vram_info(device_id)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let dict = PyDict::new(py);
    dict.set_item("device_id", device_id)?;
    dict.set_item("free_bytes", info.free_bytes)?;
    dict.set_item("total_bytes", info.total_bytes)?;
    dict.set_item(
        "used_bytes",
        info.total_bytes.saturating_sub(info.free_bytes),
    )?;
    Ok(dict)
}

/// Returns current free/used/total device-local memory for one Vulkan device.
#[cfg(not(feature = "vulkan"))]
#[pyfunction]
#[pyo3(signature = (device_id = 0))]
fn vulkan_device_memory(_py: Python<'_>, device_id: i32) -> PyResult<Bound<'_, PyDict>> {
    let _ = device_id;
    Err(PyRuntimeError::new_err(
        "This build has no Vulkan backend; rebuild with the `vulkan` feature",
    ))
}

/// Returns current free/used/total device-local memory for one Vulkan device.
#[cfg(feature = "vulkan")]
#[pyfunction]
#[pyo3(signature = (device_id = 0))]
fn vulkan_device_memory(py: Python<'_>, device_id: i32) -> PyResult<Bound<'_, PyDict>> {
    let info = pemulih_gambar_rt::vulkan_device_vram_info(device_id)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let dict = PyDict::new(py);
    dict.set_item("device_id", device_id)?;
    dict.set_item("free_bytes", info.free_bytes)?;
    dict.set_item("total_bytes", info.total_bytes)?;
    dict.set_item(
        "used_bytes",
        info.total_bytes.saturating_sub(info.free_bytes),
    )?;
    Ok(dict)
}

/// Returns current free/used/total memory budget for one Metal device.
#[cfg(not(all(feature = "metal", target_os = "macos")))]
#[pyfunction]
#[pyo3(signature = (device_id = 0))]
fn metal_device_memory(_py: Python<'_>, device_id: i32) -> PyResult<Bound<'_, PyDict>> {
    let _ = device_id;
    Err(PyRuntimeError::new_err(
        "This build has no Metal backend; rebuild on macOS with the `metal` feature",
    ))
}

/// Returns current free/used/total memory budget for one Metal device.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[pyfunction]
#[pyo3(signature = (device_id = 0))]
fn metal_device_memory(py: Python<'_>, device_id: i32) -> PyResult<Bound<'_, PyDict>> {
    let info = pemulih_gambar_rt::metal_device_vram_info(device_id)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let dict = PyDict::new(py);
    dict.set_item("device_id", device_id)?;
    dict.set_item("free_bytes", info.free_bytes)?;
    dict.set_item("total_bytes", info.total_bytes)?;
    dict.set_item(
        "used_bytes",
        info.total_bytes.saturating_sub(info.free_bytes),
    )?;
    Ok(dict)
}

/// Lists Metal GPUs in `device_id` order for `backend="metal"` sessions; empty in a
/// build without the Metal backend or outside macOS.
#[cfg(not(all(feature = "metal", target_os = "macos")))]
#[pyfunction]
fn metal_devices(_py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    Ok(Vec::new())
}

/// Lists Metal GPUs in `device_id` order for `backend="metal"` sessions.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[pyfunction]
fn metal_devices(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    let devices =
        pemulih_gambar_rt::metal_adapters().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    devices
        .into_iter()
        .map(|d| {
            let dict = PyDict::new(py);
            dict.set_item("index", d.index)?;
            dict.set_item("device_name", d.device_name)?;
            dict.set_item("apple_family", d.apple_family)?;
            dict.set_item("supports_metal3", d.supports_metal3)?;
            dict.set_item("supports_metal4", d.supports_metal4)?;
            dict.set_item("has_unified_memory", d.has_unified_memory)?;
            dict.set_item(
                "recommended_max_working_set_size",
                d.recommended_max_working_set_size,
            )?;
            dict.set_item("current_allocated_size", d.current_allocated_size)?;
            dict.set_item("max_buffer_length", d.max_buffer_length)?;
            dict.set_item(
                "max_threadgroup_memory_length",
                d.max_threadgroup_memory_length,
            )?;
            Ok(dict)
        })
        .collect()
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<SessionOptions>()?;
    m.add_class::<TensorInfo>()?;
    m.add_class::<InferenceSession>()?;
    m.add_class::<ModelSection>()?;
    m.add_class::<ModelInfo>()?;
    m.add_class::<GateRV3Model>()?;
    m.add_class::<GateRV2Model>()?;
    m.add_class::<MoESRModel>()?;
    m.add_class::<GFISRv2Model>()?;
    m.add_class::<SMoSRModel>()?;
    m.add_class::<FiGSRModel>()?;
    m.add_class::<MoSRModel>()?;
    m.add_class::<EsrganModel>()?;
    m.add_class::<Dat2Model>()?;
    m.add_class::<SpanModel>()?;
    m.add_class::<FdatModel>()?;
    m.add_function(wrap_pyfunction!(load_cuda_libraries, m)?)?;
    m.add_function(wrap_pyfunction!(preload_dll_libraries, m)?)?;
    m.add_function(wrap_pyfunction!(get_providers, m)?)?;
    m.add_function(wrap_pyfunction!(available_providers, m)?)?;
    m.add_function(wrap_pyfunction!(load_hip_libraries, m)?)?;
    m.add_function(wrap_pyfunction!(export_model, m)?)?;
    m.add_function(wrap_pyfunction!(peek_model, m)?)?;
    m.add_function(wrap_pyfunction!(whole_page_tile, m)?)?;
    m.add_function(wrap_pyfunction!(vulkan_devices, m)?)?;
    m.add_function(wrap_pyfunction!(vulkan_device_memory, m)?)?;
    m.add_function(wrap_pyfunction!(metal_devices, m)?)?;
    m.add_function(wrap_pyfunction!(metal_device_memory, m)?)?;
    m.add_function(wrap_pyfunction!(hip_devices, m)?)?;
    m.add_function(wrap_pyfunction!(hip_device_memory, m)?)?;
    Ok(())
}
