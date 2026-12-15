//! Read a checkpoint's tensors into a name-keyed state dictionary, as the
//! Python exporter's `_read_checkpoint` does.

use std::collections::BTreeMap;
use std::path::Path;

use candle_core::pickle::{TensorInfo, read_pth_tensor_info};
use candle_core::{Device, Tensor};

use crate::{ExportError, Result};

pub(crate) const FORMATS: [&str; 4] = ["safetensors", "pth", "pt", "ckpt"];
/// Wrapper keys that hold the state dictionary, tried in this order.
const WRAPPERS: [&str; 6] = [
    "state_dict",
    "model",
    "params",
    "net",
    "params_ema",
    "params-ema",
];

pub type State = BTreeMap<String, Tensor>;

pub fn load(path: &Path) -> Result<State> {
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if !FORMATS.contains(&extension.as_str()) {
        return Err(ExportError::Checkpoint(format!(
            "Unsupported checkpoint extension {extension:?}. Expected .safetensors, .pth, .pt, .ckpt"
        )));
    }
    let tensors: Vec<(String, Tensor)> = if extension == "safetensors" {
        candle_core::safetensors::load(path, &Device::Cpu)
            .map_err(|e| {
                ExportError::Checkpoint(format!(
                    "Cannot read a SafeTensors checkpoint from {}: {e}",
                    path.display()
                ))
            })?
            .into_iter()
            .collect()
    } else {
        read_pth(path)?
    };

    let mut state = State::new();
    for (key, value) in tensors {
        let name = key.strip_prefix("module.").unwrap_or(&key);
        let name = name.strip_prefix("netG.").unwrap_or(name).to_string();
        if state.contains_key(&name) {
            return Err(ExportError::Checkpoint(format!(
                "Duplicate checkpoint tensor {name:?} in {}",
                path.display()
            )));
        }
        state.insert(name, value);
    }
    if state.is_empty() {
        return Err(ExportError::Checkpoint(format!(
            "No tensors found in checkpoint {}",
            path.display()
        )));
    }
    Ok(state)
}

fn read_pth(path: &Path) -> Result<Vec<(String, Tensor)>> {
    let unreadable = |e: candle_core::Error| {
        ExportError::Checkpoint(format!(
            "Cannot read a PyTorch tensor state dictionary from {}: {e}",
            path.display()
        ))
    };
    let mut infos = Vec::new();
    for key in WRAPPERS {
        // A missing wrapper key is an error from candle; move on to the next one.
        if let Ok(found) = read_pth_tensor_info(path, false, Some(key))
            && !found.is_empty()
        {
            infos = found;
            break;
        }
    }
    if infos.is_empty() {
        infos = read_pth_tensor_info(path, false, None).map_err(unreadable)?;
    }
    let mut zip = zip::ZipArchive::new(std::io::BufReader::new(std::fs::File::open(path)?))
        .map_err(|e| unreadable(e.into()))?;
    infos
        .into_iter()
        .map(|info| {
            let tensor = read_dense(&mut zip, &info).map_err(unreadable)?;
            Ok((info.name, tensor))
        })
        .collect()
}

/// Read one tensor whose strides are any permutation of a dense layout, such
/// as channels-last convolution weights, which candle's own reader refuses.
fn read_dense<R: std::io::Read + std::io::Seek>(
    zip: &mut zip::ZipArchive<R>,
    info: &TensorInfo,
) -> candle_core::Result<Tensor> {
    use std::io::Read;
    let dims = info.layout.dims();
    let strides = info.layout.stride();
    // Stored order: outermost (largest stride) first; size-1 dims keep their place.
    let mut order: Vec<usize> = (0..dims.len()).collect();
    order.sort_by_key(|&d| (std::cmp::Reverse(strides[d]), d));
    let stored: Vec<usize> = order.iter().map(|&d| dims[d]).collect();
    let mut expected = 1;
    for &d in order.iter().rev() {
        if dims[d] != 1 && strides[d] != expected {
            candle_core::bail!("{} is not densely stored: {:?}", info.name, info.layout);
        }
        expected *= dims[d];
    }
    let mut reader = zip.by_name(&info.path).map_err(candle_core::Error::wrap)?;
    let skip = info.layout.start_offset() * info.dtype.size_in_bytes();
    std::io::copy(&mut reader.by_ref().take(skip as u64), &mut std::io::sink())?;
    let mut bytes = vec![0; dims.iter().product::<usize>() * info.dtype.size_in_bytes()];
    reader.read_exact(&mut bytes)?;
    let tensor = Tensor::from_raw_buffer(&bytes, info.dtype, &stored, &Device::Cpu)?;
    let mut inverse = vec![0; order.len()];
    for (position, &d) in order.iter().enumerate() {
        inverse[d] = position;
    }
    tensor.permute(inverse)?.contiguous()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Layout};

    #[test]
    fn channels_last_weight_reads_back_in_logical_order() {
        // A [2, 3, 1, 2] tensor stored channels-last: values in N, H, W, C order.
        let stored: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let bytes: Vec<u8> = stored.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut buffer = std::io::Cursor::new(Vec::new());
        let mut writer = zip::ZipWriter::new(&mut buffer);
        writer
            .start_file("archive/data/0", zip::write::SimpleFileOptions::default())
            .expect("start a zip entry");
        std::io::Write::write_all(&mut writer, &bytes).expect("write the tensor bytes");
        writer.finish().expect("finish the zip");
        let mut zip = zip::ZipArchive::new(buffer).expect("reopen the zip");
        let info = TensorInfo {
            name: "w".into(),
            dtype: DType::F32,
            layout: Layout::new((2, 3, 1, 2).into(), vec![6, 1, 6, 3], 0),
            path: "archive/data/0".into(),
            storage_size: 12,
        };
        let tensor = read_dense(&mut zip, &info).expect("read the tensor");
        let expected = Tensor::new(stored.as_slice(), &Device::Cpu)
            .and_then(|t| t.reshape((2, 1, 2, 3)))
            .and_then(|t| t.permute((0, 3, 1, 2)))
            .expect("build the expected tensor");
        let difference = (tensor - expected)
            .and_then(|t| t.abs())
            .and_then(|t| t.sum_all())
            .and_then(|t| t.to_scalar::<f32>())
            .expect("compare");
        assert_eq!(difference, 0.0);
    }
}
