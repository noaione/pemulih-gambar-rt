//! Convert PyTorch and SafeTensors checkpoints into `.ummodel` packages.

use std::io::Write;
use std::path::Path;

use pemulih_gambar_common::inspect::{PackageModelInfo, inspect_model};
use sha2::{Digest, Sha256};

// The module trees mirror everything `arch.py` builds; the packers read only
// the parts the native kernels support.
#[allow(dead_code)]
mod archs;
pub mod checkpoint;
mod pack;
pub mod package;
mod packers;
mod torch;

#[derive(Debug, thiserror::Error)]
pub enum ExportError {
    #[error("{0}")]
    Checkpoint(String),
    #[error("{0}")]
    Unsupported(String),
    #[error(transparent)]
    Tensor(#[from] candle_core::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, ExportError>;

/// A family's exported sections, without the checkpoint digest (section 4).
pub(crate) struct Model {
    pub family: u32,
    pub schema: u32,
    pub sections: Vec<(u32, Vec<u8>)>,
}

type Detect = fn(&checkpoint::State) -> bool;
/// The exporter gets the weights Resselt loads and the attention flags taken out.
type Exporter = fn(&checkpoint::State, &checkpoint::State) -> Result<Model>;

/// The Resselt architectures with a native kernel, in Resselt's registry
/// order: the name, its `detect` condition, and the exporter.
const FAMILIES: [(&str, Detect, Exporter); 11] = [
    ("esrgan", archs::esrgan::detect, esrgan),
    ("figsr", archs::figsr::detect, figsr),
    ("gaterv2", archs::gaterv2::detect, gaterv2),
    ("gaterv3", archs::gaterv3::detect, gaterv3),
    ("gfisrv2", archs::gfisrv2::detect, gfisrv2),
    ("moesr", archs::moesr::detect, moesr),
    ("mosr", archs::mosr::detect, mosr),
    ("smosr", archs::smosr::detect, smosr),
    ("dat2", archs::dat2::detect, dat2),
    ("span", archs::span::detect, span),
    ("fdat", archs::fdat::detect, fdat),
];

// Each exporter loads the model as Resselt does (`load`, then a strict
// `load_state_dict`) and packs it as the Python packer does.

fn esrgan(state: &checkpoint::State, _flags: &checkpoint::State) -> Result<Model> {
    let model = archs::esrgan::load(state)?;
    packers::esrgan::export(&model)
}

fn figsr(state: &checkpoint::State, _flags: &checkpoint::State) -> Result<Model> {
    let sd = torch::StateDict::new(state);
    let model = archs::figsr::load(&sd)?;
    sd.finish()?;
    packers::figsr::export(&model)
}

fn gaterv2(state: &checkpoint::State, _flags: &checkpoint::State) -> Result<Model> {
    let sd = torch::StateDict::new(state);
    let model = archs::gaterv2::load(&sd)?;
    sd.finish()?;
    packers::gaterv2::export(&model)
}

fn gaterv3(state: &checkpoint::State, flags: &checkpoint::State) -> Result<Model> {
    let sd = torch::StateDict::new(state);
    let mut model = archs::gaterv3::load(&sd)?;
    sd.finish()?;
    packers::gaterv3::export(&mut model, flags)
}

fn gfisrv2(state: &checkpoint::State, _flags: &checkpoint::State) -> Result<Model> {
    let sd = torch::StateDict::new(state);
    let model = archs::gfisrv2::load(&sd)?;
    sd.finish()?;
    packers::gfisrv2::export(&model)
}

fn moesr(state: &checkpoint::State, _flags: &checkpoint::State) -> Result<Model> {
    let sd = torch::StateDict::new(state);
    let model = archs::moesr::load(&sd)?;
    sd.finish()?;
    packers::moesr::export(&model)
}

fn mosr(state: &checkpoint::State, _flags: &checkpoint::State) -> Result<Model> {
    let sd = torch::StateDict::new(state);
    let model = archs::mosr::load(&sd)?;
    sd.finish()?;
    packers::mosr::export(&model)
}

fn smosr(state: &checkpoint::State, _flags: &checkpoint::State) -> Result<Model> {
    let sd = torch::StateDict::new(state);
    let mut model = archs::smosr::load(&sd)?;
    sd.finish()?;
    packers::smosr::export(&mut model)
}

fn dat2(state: &checkpoint::State, _flags: &checkpoint::State) -> Result<Model> {
    let sd = torch::StateDict::new(state);
    let model = archs::dat2::load(&sd)?;
    sd.finish()?;
    packers::dat2::export(&model)
}

fn span(state: &checkpoint::State, _flags: &checkpoint::State) -> Result<Model> {
    let sd = torch::StateDict::new(state);
    let filters = archs::span::load(&sd)?;
    sd.finish()?;
    packers::span::export(&filters)
}

fn fdat(state: &checkpoint::State, _flags: &checkpoint::State) -> Result<Model> {
    let sd = torch::StateDict::new(state);
    let (spec, parameters) = archs::fdat::load(&sd)?;
    sd.finish()?;
    packers::fdat::export(&spec, &parameters)
}

pub(crate) fn unsupported(message: impl Into<String>) -> ExportError {
    ExportError::Unsupported(message.into())
}

/// Export a SafeTensors or PyTorch checkpoint to a pemulih-gambar model package.
/// `kernel` can assert the detected native family.
pub fn export_model(
    checkpoint: &Path,
    output: &Path,
    kernel: Option<&str>,
) -> Result<PackageModelInfo> {
    let destination = std::path::absolute(output)?;
    if !destination
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("ummodel"))
    {
        return Err(ExportError::Unsupported(
            "The output filename must end in .ummodel".into(),
        ));
    }
    if !checkpoint.is_file() {
        return Err(ExportError::Checkpoint(format!(
            "Checkpoint not found: {}",
            checkpoint.display()
        )));
    }
    let digest = Sha256::digest(std::fs::read(checkpoint)?);
    let state = checkpoint::load(checkpoint)?;
    let (flags, state): (checkpoint::State, checkpoint::State) = if archs::gaterv3::detect(&state) {
        // Resselt does not register the old GateRV3 attention flags, so it
        // gets the checkpoint without them; the GateRV3 packer validates them.
        state
            .into_iter()
            .partition(|(name, _)| packers::gaterv3::is_attention_flag(name))
    } else {
        (checkpoint::State::new(), state)
    };
    let Some(&(family, _, export)) = FAMILIES.iter().find(|(_, detect, _)| detect(&state)) else {
        return Err(ExportError::Unsupported(format!(
            "No native packer supports the checkpoint in {}. Available: {}",
            checkpoint.display(),
            FAMILIES.map(|(name, _, _)| name).join(", ")
        )));
    };
    if let Some(kernel) = kernel
        && !kernel.eq_ignore_ascii_case(family)
    {
        return Err(ExportError::Unsupported(format!(
            "Requested native kernel {kernel:?}, but detected {family:?}"
        )));
    }
    let mut model = export(&state, &flags).map_err(|e| {
        ExportError::Unsupported(format!(
            "The {family} packer cannot export the checkpoint in {}: {e}",
            checkpoint.display()
        ))
    })?;
    model.sections.push((4, digest.to_vec()));
    let sections: Vec<(u32, &[u8])> = model
        .sections
        .iter()
        .map(|(kind, bytes)| (*kind, bytes.as_slice()))
        .collect();
    let package = package::write_package(model.family, model.schema, &sections)?;

    let parent = destination.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    file.write_all(&package)?;
    file.flush()?;
    let info = inspect_model(file.path()).map_err(|e| ExportError::Unsupported(e.to_string()))?;
    if !info.supported() {
        return Err(ExportError::Unsupported(format!(
            "Exported package failed validation: {}",
            info.problems.join("; ")
        )));
    }
    file.persist(&destination)
        .map_err(|e| ExportError::Io(e.error))?;
    inspect_model(&destination).map_err(|e| ExportError::Unsupported(e.to_string()))
}
