use std::path::{Path, PathBuf};

use pemulih_gambar_common::{
    Dat2Metadata, EsrganMetadata, FdatMetadata, FiGSRMetadata, GFISRv2Metadata, GateRV2Metadata,
    GateRV3Metadata, InspectError, MoESRMetadata, MoSRMetadata, ModelPayload, ModelSectionInfo,
    PackageModelInfo, SMoSRMetadata, SpanMetadata, inspect_model,
};
use pemulih_gambar_export::ExportError;
use pyo3::exceptions::{PyFileNotFoundError, PyIsADirectoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

pub(crate) fn to_py_path(py: Python<'_>, path: &Path) -> PyResult<Py<PyAny>> {
    let pathlib = py.import("pathlib")?;
    let cls = pathlib.getattr("Path")?;
    #[cfg(windows)]
    {
        if let Some(s) = path.to_str() {
            if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
                return Ok(cls.call1((format!(r"\\{rest}"),))?.unbind());
            }
            if let Some(rest) = s.strip_prefix(r"\\?\") {
                return Ok(cls.call1((rest,))?.unbind());
            }
        }
    }
    Ok(cls.call1((path.as_os_str(),))?.unbind())
}

/// Declares a frozen model-info pyclass with read-only fields, a `to_dict()`
/// holding every field in order, and a `__repr__` showing the listed fields.
macro_rules! model_class {
    (
        $name:ident { $($field:ident: $ty:ty),+ $(,)? }
        repr($($shown:ident),+ $(,)?)
    ) => {
        #[pyclass(module = "pemulih_gambar._native", frozen)]
        pub struct $name {
            $(
                #[pyo3(get)]
                pub $field: $ty,
            )+
        }

        #[pymethods]
        impl $name {
            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let d = PyDict::new(py);
                $(d.set_item(stringify!($field), &self.$field)?;)+
                Ok(d)
            }

            fn __repr__(&self) -> String {
                let shown = [$(format!(concat!(stringify!($shown), "={:?}"), self.$shown)),+];
                format!(concat!(stringify!($name), "({})"), shown.join(", "))
            }
        }
    };
}

model_class! {
    ModelSection {
        id: u32,
        name: String,
        offset: u64,
        length: u64,
    }
    repr(id, name, offset, length)
}

#[pyclass(module = "pemulih_gambar._native", frozen)]
pub struct GateRV3Model {
    #[pyo3(get)]
    pub input_channels: u32,
    #[pyo3(get)]
    pub output_channels: u32,
    #[pyo3(get)]
    pub base_channels: u32,
    #[pyo3(get)]
    pub scale: u32,
    #[pyo3(get)]
    pub alignment: u32,
    #[pyo3(get)]
    pub tensors: u32,
    #[pyo3(get)]
    pub operations: u32,
    #[pyo3(get)]
    pub weight_bytes: u64,
    #[pyo3(get)]
    pub checkpoint: Option<String>,
    op_kinds: Py<PyDict>,
}

#[pymethods]
impl GateRV3Model {
    #[getter]
    fn op_kinds(&self, py: Python<'_>) -> Py<PyDict> {
        self.op_kinds.clone_ref(py)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("input_channels", self.input_channels)?;
        d.set_item("output_channels", self.output_channels)?;
        d.set_item("base_channels", self.base_channels)?;
        d.set_item("scale", self.scale)?;
        d.set_item("alignment", self.alignment)?;
        d.set_item("tensors", self.tensors)?;
        d.set_item("operations", self.operations)?;
        d.set_item("weight_bytes", self.weight_bytes)?;
        d.set_item("checkpoint", &self.checkpoint)?;
        d.set_item("op_kinds", self.op_kinds.bind(py).copy()?)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "GateRV3Model(input_channels={}, output_channels={}, base_channels={}, scale={}, alignment={}, tensors={}, operations={}, weight_bytes={}, checkpoint={:?})",
            self.input_channels,
            self.output_channels,
            self.base_channels,
            self.scale,
            self.alignment,
            self.tensors,
            self.operations,
            self.weight_bytes,
            self.checkpoint
        )
    }
}

#[pyclass(module = "pemulih_gambar._native", frozen)]
pub struct GateRV2Model {
    #[pyo3(get)]
    pub input_channels: u32,
    #[pyo3(get)]
    pub output_channels: u32,
    #[pyo3(get)]
    pub base_channels: u32,
    #[pyo3(get)]
    pub scale: u32,
    #[pyo3(get)]
    pub alignment: u32,
    encoder_depths: Py<PyTuple>,
    decoder_depths: Py<PyTuple>,
    #[pyo3(get)]
    pub latent_blocks: u32,
    #[pyo3(get)]
    pub attention_eps: f32,
    #[pyo3(get)]
    pub parameters: usize,
    #[pyo3(get)]
    pub weight_bytes: u64,
    #[pyo3(get)]
    pub checkpoint: Option<String>,
}

#[pymethods]
impl GateRV2Model {
    #[getter]
    fn encoder_depths(&self, py: Python<'_>) -> Py<PyTuple> {
        self.encoder_depths.clone_ref(py)
    }

    #[getter]
    fn decoder_depths(&self, py: Python<'_>) -> Py<PyTuple> {
        self.decoder_depths.clone_ref(py)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("input_channels", self.input_channels)?;
        d.set_item("output_channels", self.output_channels)?;
        d.set_item("base_channels", self.base_channels)?;
        d.set_item("scale", self.scale)?;
        d.set_item("alignment", self.alignment)?;
        d.set_item("encoder_depths", self.encoder_depths.bind(py))?;
        d.set_item("decoder_depths", self.decoder_depths.bind(py))?;
        d.set_item("latent_blocks", self.latent_blocks)?;
        d.set_item("attention_eps", self.attention_eps)?;
        d.set_item("parameters", self.parameters)?;
        d.set_item("weight_bytes", self.weight_bytes)?;
        d.set_item("checkpoint", &self.checkpoint)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "GateRV2Model(base_channels={}, scale={}, alignment={}, latent_blocks={}, parameters={}, weight_bytes={})",
            self.base_channels,
            self.scale,
            self.alignment,
            self.latent_blocks,
            self.parameters,
            self.weight_bytes
        )
    }
}

model_class! {
    MoESRModel {
        input_channels: u32,
        output_channels: u32,
        scale: u32,
        alignment: u32,
        base_channels: u32,
        groups: u32,
        full_blocks: u32,
        reduced_blocks: u32,
        full_hidden: u32,
        reduced_hidden: u32,
        weight_bytes: u64,
        checkpoint: String,
    }
    repr(scale, base_channels, groups, full_blocks, reduced_blocks, weight_bytes)
}

model_class! {
    GFISRv2Model {
        input_channels: u32,
        output_channels: u32,
        scale: u32,
        base_channels: u32,
        blocks: u32,
        hidden_channels: u32,
        fourier_channels: u32,
        weight_bytes: u64,
        checkpoint: String,
    }
    repr(scale, base_channels, blocks, hidden_channels, fourier_channels, weight_bytes)
}

model_class! {
    SMoSRModel {
        input_channels: u32,
        output_channels: u32,
        scale: u32,
        reflection_padding: u32,
        base_channels: u32,
        first_blocks: u32,
        middle_blocks: u32,
        end_blocks: u32,
        weight_bytes: u64,
        checkpoint: String,
    }
    repr(scale, base_channels, first_blocks, middle_blocks, end_blocks, weight_bytes)
}

model_class! {
    FiGSRModel {
        input_channels: u32,
        output_channels: u32,
        scale: u32,
        reflection_padding: u32,
        alignment: u32,
        base_channels: u32,
        blocks_per_group: u32,
        hidden_channels: u32,
        fourier_channels: u32,
        square_kernel: u32,
        band_kernel: u32,
        weight_bytes: u64,
        checkpoint: String,
    }
    repr(scale, base_channels, blocks_per_group, hidden_channels, weight_bytes)
}

model_class! {
    MoSRModel {
        input_channels: u32,
        output_channels: u32,
        scale: u32,
        blocks: u32,
        dim: u32,
        hidden: u32,
        kernel_size: u32,
        upsampler: String,
        dysample_groups: u32,
        flags: u32,
        weight_bytes: u64,
        checkpoint: String,
    }
    repr(scale, blocks, dim, hidden, kernel_size, upsampler, weight_bytes)
}

model_class! {
    EsrganModel {
        input_channels: u32,
        output_channels: u32,
        scale: u32,
        shuffle_factor: u32,
        num_blocks: u32,
        num_filters: u32,
        growth_channels: u32,
        upsample_stages: u32,
        flags: u32,
        weight_bytes: u64,
        checkpoint: String,
    }
    repr(scale, shuffle_factor, num_blocks, num_filters, growth_channels, upsample_stages, weight_bytes)
}

model_class! {
    Dat2Model {
        input_channels: u32,
        output_channels: u32,
        scale: u32,
        embed_dim: u32,
        residual_groups: u32,
        depth: u32,
        heads: u32,
        split_h: u32,
        split_w: u32,
        hidden_channels: u32,
        feature_channels: u32,
        weight_bytes: u64,
        checkpoint: String,
    }
    repr(scale, embed_dim, residual_groups, depth, heads, split_h, split_w, weight_bytes)
}

model_class! {
    SpanModel {
        input_channels: u32,
        output_channels: u32,
        scale: u32,
        base_channels: u32,
        blocks: u32,
        weight_bytes: u64,
        checkpoint: String,
    }
    repr(scale, base_channels, blocks, weight_bytes)
}

model_class! {
    FdatModel {
        scale: u32,
        unshuffle: u32,
        embed_dim: u32,
        heads: u32,
        groups: u32,
        depth: u32,
        ffn_dim: u32,
        aim_dim: u32,
        weight_bytes: u64,
        checkpoint: String,
    }
    repr(scale, unshuffle, embed_dim, heads, groups, depth, weight_bytes)
}

#[pyclass(module = "pemulih_gambar._native", frozen)]
pub struct ModelInfo {
    path: Py<PyAny>,
    #[pyo3(get)]
    pub size: u64,
    #[pyo3(get)]
    pub version: u32,
    #[pyo3(get)]
    pub family: u32,
    #[pyo3(get)]
    pub family_name: Option<String>,
    #[pyo3(get)]
    pub schema: u32,
    #[pyo3(get)]
    pub digest: String,
    sections: Py<PyTuple>,
    payload: Option<Py<PyAny>>,
    problems: Py<PyTuple>,
    supported: bool,
}

#[pymethods]
impl ModelInfo {
    #[getter]
    fn path(&self, py: Python<'_>) -> Py<PyAny> {
        self.path.clone_ref(py)
    }

    #[getter]
    fn sections(&self, py: Python<'_>) -> Py<PyTuple> {
        self.sections.clone_ref(py)
    }

    #[getter]
    fn payload(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.payload.as_ref().map(|p| p.clone_ref(py))
    }

    #[getter]
    fn problems(&self, py: Python<'_>) -> Py<PyTuple> {
        self.problems.clone_ref(py)
    }

    #[getter]
    fn supported(&self) -> bool {
        self.supported
    }

    fn with_path(&self, py: Python<'_>, path: PathBuf) -> PyResult<ModelInfo> {
        let resolved = std::fs::canonicalize(&path).unwrap_or(path);
        Ok(ModelInfo {
            path: to_py_path(py, &resolved)?,
            size: self.size,
            version: self.version,
            family: self.family,
            family_name: self.family_name.clone(),
            schema: self.schema,
            digest: self.digest.clone(),
            sections: self.sections.clone_ref(py),
            payload: self.payload.as_ref().map(|p| p.clone_ref(py)),
            problems: self.problems.clone_ref(py),
            supported: self.supported,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "ModelInfo(family={}, family_name={:?}, schema={}, supported={}, size={})",
            self.family, self.family_name, self.schema, self.supported, self.size
        )
    }
}

fn convert_section(s: ModelSectionInfo) -> ModelSection {
    ModelSection {
        id: s.id,
        name: s.name,
        offset: s.offset,
        length: s.length,
    }
}

fn convert_gaterv3(py: Python<'_>, m: GateRV3Metadata) -> PyResult<Py<PyAny>> {
    let op_kinds = PyDict::new(py);
    for (k, v) in m.op_kinds {
        op_kinds.set_item(k, v)?;
    }
    let obj = GateRV3Model {
        input_channels: m.input_channels,
        output_channels: m.output_channels,
        base_channels: m.base_channels,
        scale: m.scale,
        alignment: m.alignment,
        tensors: m.tensors,
        operations: m.operations,
        weight_bytes: m.weight_bytes,
        checkpoint: m.checkpoint,
        op_kinds: op_kinds.unbind(),
    };
    Ok(Py::new(py, obj)?.into_any())
}

fn convert_gaterv2(py: Python<'_>, m: GateRV2Metadata) -> PyResult<Py<PyAny>> {
    let encoder_depths = PyTuple::new(py, m.encoder_depths)?.unbind();
    let decoder_depths = PyTuple::new(py, m.decoder_depths)?.unbind();
    let obj = GateRV2Model {
        input_channels: m.input_channels,
        output_channels: m.output_channels,
        base_channels: m.base_channels,
        scale: m.scale,
        alignment: m.alignment,
        encoder_depths,
        decoder_depths,
        latent_blocks: m.latent_blocks,
        attention_eps: m.attention_eps,
        parameters: m.parameters,
        weight_bytes: m.weight_bytes,
        checkpoint: m.checkpoint,
    };
    Ok(Py::new(py, obj)?.into_any())
}

fn convert_moesr(py: Python<'_>, m: MoESRMetadata) -> PyResult<Py<PyAny>> {
    let obj = MoESRModel {
        input_channels: m.input_channels,
        output_channels: m.output_channels,
        scale: m.scale,
        alignment: m.alignment,
        base_channels: m.base_channels,
        groups: m.groups,
        full_blocks: m.full_blocks,
        reduced_blocks: m.reduced_blocks,
        full_hidden: m.full_hidden,
        reduced_hidden: m.reduced_hidden,
        weight_bytes: m.weight_bytes,
        checkpoint: m.checkpoint,
    };
    Ok(Py::new(py, obj)?.into_any())
}

fn convert_gfisrv2(py: Python<'_>, m: GFISRv2Metadata) -> PyResult<Py<PyAny>> {
    let obj = GFISRv2Model {
        input_channels: m.input_channels,
        output_channels: m.output_channels,
        scale: m.scale,
        base_channels: m.base_channels,
        blocks: m.blocks,
        hidden_channels: m.hidden_channels,
        fourier_channels: m.fourier_channels,
        weight_bytes: m.weight_bytes,
        checkpoint: m.checkpoint,
    };
    Ok(Py::new(py, obj)?.into_any())
}

fn convert_smosr(py: Python<'_>, m: SMoSRMetadata) -> PyResult<Py<PyAny>> {
    let obj = SMoSRModel {
        input_channels: m.input_channels,
        output_channels: m.output_channels,
        scale: m.scale,
        reflection_padding: m.reflection_padding,
        base_channels: m.base_channels,
        first_blocks: m.first_blocks,
        middle_blocks: m.middle_blocks,
        end_blocks: m.end_blocks,
        weight_bytes: m.weight_bytes,
        checkpoint: m.checkpoint,
    };
    Ok(Py::new(py, obj)?.into_any())
}

fn convert_figsr(py: Python<'_>, m: FiGSRMetadata) -> PyResult<Py<PyAny>> {
    let obj = FiGSRModel {
        input_channels: m.input_channels,
        output_channels: m.output_channels,
        scale: m.scale,
        reflection_padding: m.reflection_padding,
        alignment: m.alignment,
        base_channels: m.base_channels,
        blocks_per_group: m.blocks_per_group,
        hidden_channels: m.hidden_channels,
        fourier_channels: m.fourier_channels,
        square_kernel: m.square_kernel,
        band_kernel: m.band_kernel,
        weight_bytes: m.weight_bytes,
        checkpoint: m.checkpoint,
    };
    Ok(Py::new(py, obj)?.into_any())
}

fn convert_mosr(py: Python<'_>, m: MoSRMetadata) -> PyResult<Py<PyAny>> {
    let obj = MoSRModel {
        input_channels: m.input_channels,
        output_channels: m.output_channels,
        scale: m.scale,
        blocks: m.blocks,
        dim: m.dim,
        hidden: m.hidden,
        kernel_size: m.kernel_size,
        upsampler: m.upsampler,
        dysample_groups: m.dysample_groups,
        flags: m.flags,
        weight_bytes: m.weight_bytes,
        checkpoint: m.checkpoint,
    };
    Ok(Py::new(py, obj)?.into_any())
}

fn convert_esrgan(py: Python<'_>, m: EsrganMetadata) -> PyResult<Py<PyAny>> {
    let obj = EsrganModel {
        input_channels: m.input_channels,
        output_channels: m.output_channels,
        scale: m.scale,
        shuffle_factor: m.shuffle_factor,
        num_blocks: m.num_blocks,
        num_filters: m.num_filters,
        growth_channels: m.growth_channels,
        upsample_stages: m.upsample_stages,
        flags: m.flags,
        weight_bytes: m.weight_bytes,
        checkpoint: m.checkpoint,
    };
    Ok(Py::new(py, obj)?.into_any())
}

fn convert_dat2(py: Python<'_>, m: Dat2Metadata) -> PyResult<Py<PyAny>> {
    let obj = Dat2Model {
        input_channels: m.input_channels,
        output_channels: m.output_channels,
        scale: m.scale,
        embed_dim: m.embed_dim,
        residual_groups: m.residual_groups,
        depth: m.depth,
        heads: m.heads,
        split_h: m.split_h,
        split_w: m.split_w,
        hidden_channels: m.hidden_channels,
        feature_channels: m.feature_channels,
        weight_bytes: m.weight_bytes,
        checkpoint: m.checkpoint,
    };
    Ok(Py::new(py, obj)?.into_any())
}

fn convert_span(py: Python<'_>, m: SpanMetadata) -> PyResult<Py<PyAny>> {
    let obj = SpanModel {
        input_channels: m.input_channels,
        output_channels: m.output_channels,
        scale: m.scale,
        base_channels: m.base_channels,
        blocks: m.blocks,
        weight_bytes: m.weight_bytes,
        checkpoint: m.checkpoint,
    };
    Ok(Py::new(py, obj)?.into_any())
}

fn convert_fdat(py: Python<'_>, m: FdatMetadata) -> PyResult<Py<PyAny>> {
    let obj = FdatModel {
        scale: m.layout.scale,
        unshuffle: m.layout.unshuffle,
        embed_dim: m.layout.embed_dim,
        heads: m.layout.heads,
        groups: m.layout.groups,
        depth: m.layout.depth,
        ffn_dim: m.layout.ffn_dim,
        aim_dim: m.layout.aim_dim,
        weight_bytes: m.weight_bytes,
        checkpoint: m.checkpoint,
    };
    Ok(Py::new(py, obj)?.into_any())
}

fn convert_model_info(py: Python<'_>, info: PackageModelInfo) -> PyResult<ModelInfo> {
    let supported = info.supported();
    let py_path = to_py_path(py, &info.path)?;
    let mut section_objs = Vec::with_capacity(info.sections.len());
    for s in info.sections {
        section_objs.push(Py::new(py, convert_section(s))?.into_any());
    }
    let sections = PyTuple::new(py, section_objs)?.unbind();
    let payload = match info.payload {
        None => None,
        Some(ModelPayload::GateRV3(m)) => Some(convert_gaterv3(py, m)?),
        Some(ModelPayload::GateRV2(m)) => Some(convert_gaterv2(py, m)?),
        Some(ModelPayload::MoESR(m)) => Some(convert_moesr(py, m)?),
        Some(ModelPayload::GFISRv2(m)) => Some(convert_gfisrv2(py, m)?),
        Some(ModelPayload::SMoSR(m)) => Some(convert_smosr(py, m)?),
        Some(ModelPayload::FiGSR(m)) => Some(convert_figsr(py, m)?),
        Some(ModelPayload::MoSR(m)) => Some(convert_mosr(py, m)?),
        Some(ModelPayload::ESRGAN(m)) => Some(convert_esrgan(py, m)?),
        Some(ModelPayload::Dat2(m)) => Some(convert_dat2(py, m)?),
        Some(ModelPayload::Span(m)) => Some(convert_span(py, m)?),
        Some(ModelPayload::Fdat(m)) => Some(convert_fdat(py, m)?),
    };
    let problems = PyTuple::new(py, info.problems)?.unbind();
    Ok(ModelInfo {
        path: py_path,
        size: info.size,
        version: info.version,
        family: info.family,
        family_name: info.family_name.map(str::to_string),
        schema: info.schema,
        digest: info.digest,
        sections,
        payload,
        problems,
        supported,
    })
}

#[pyfunction]
pub(crate) fn peek_model(py: Python<'_>, path: PathBuf) -> PyResult<ModelInfo> {
    let info = inspect_model(&path).map_err(|err| match err {
        InspectError::Io(io_err) => PyErr::from(io_err),
        InspectError::InvalidFormat(msg) => PyValueError::new_err(msg),
    })?;
    convert_model_info(py, info)
}

#[pyfunction]
#[pyo3(signature = (checkpoint, output, kernel = None))]
pub(crate) fn export_model(
    py: Python<'_>,
    checkpoint: PathBuf,
    output: PathBuf,
    kernel: Option<String>,
) -> PyResult<ModelInfo> {
    let info = py
        .detach(|| pemulih_gambar_export::export_model(&checkpoint, &output, kernel.as_deref()))
        .map_err(|err| match err {
            ExportError::Io(io_err) => PyErr::from(io_err),
            ExportError::Checkpoint(msg) if !checkpoint.exists() => {
                PyFileNotFoundError::new_err(msg)
            }
            ExportError::Checkpoint(msg) if checkpoint.is_dir() => {
                PyIsADirectoryError::new_err(msg)
            }
            ExportError::Checkpoint(msg) | ExportError::Unsupported(msg) => {
                PyValueError::new_err(msg)
            }
            ExportError::Tensor(err) => PyValueError::new_err(err.to_string()),
        })?;
    convert_model_info(py, info)
}
