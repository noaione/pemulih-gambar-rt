//! Resselt's FDAT: `archs/fdat/__init__.py` (detection and the sizes read from tensor shapes) and
//! `archs/fdat/arch.py`, with the `transpose+conv` upsampler only.

use candle_core::{DType, Tensor};
use pemulih_gambar_common::schema::{FDAT_WINDOW, FdatLayoutSpec};

use crate::archs::has_all;
use crate::checkpoint::State;
use crate::torch::StateDict;
use crate::{Result, unsupported};

/// `transpose+conv` in Resselt's `SampleMods3`, stored in `MetaUpsample`.
const TRANSPOSE_CONV: u32 = 5;

pub fn detect(state: &State) -> bool {
    has_all(
        state,
        &[
            "groups.0.blocks.0.attn.bias",
            "groups.0.blocks.0.inter.cg.1.weight",
            "groups.0.blocks.0.ffn.fc1.weight",
            "groups.0.blocks.0.n1.weight",
            "upsampler.MetaUpsample",
        ],
    )
}

fn layout(sd: &StateDict<'_>, unshuffle: bool) -> Result<FdatLayoutSpec> {
    let meta = sd
        .take("upsampler.MetaUpsample")?
        .flatten_all()?
        .to_dtype(DType::U32)?
        .to_vec1::<u32>()?;
    if meta.get(1) != Some(&TRANSPOSE_CONV) {
        return Err(unsupported(format!(
            "FDAT supports the transpose+conv upsampler only, the checkpoint has {meta:?}"
        )));
    }
    let block = "groups.0.blocks.0";
    let size = |key: &str, index| -> Result<u32> {
        u32::try_from(sd.dim(key, index)?).map_err(|_| unsupported(format!("{key} is too large")))
    };
    // The unshuffle models store scale 4, so the factor comes from the first convolution.
    let factor = if unshuffle {
        (size("conv_first.1.weight", 1)? / 3).isqrt()
    } else {
        1
    };
    let window = size(&format!("{block}.attn.bias"), 1)?.isqrt();
    let spec = FdatLayoutSpec {
        scale: 4 / factor.max(1),
        unshuffle: factor,
        embed_dim: size(&format!("{block}.n1.weight"), 0)?,
        heads: size(&format!("{block}.attn.bias"), 0)?,
        groups: sd.seq_len("groups") as u32,
        depth: sd.seq_len("groups.0.blocks") as u32,
        ffn_dim: size(&format!("{block}.ffn.fc1.weight"), 0)?,
        aim_dim: size(&format!("{block}.inter.cg.1.weight"), 0)?,
    };
    if meta.get(2) != Some(&4) || window != FDAT_WINDOW || !spec.is_valid() {
        return Err(unsupported(format!(
            "Unsupported FDAT configuration: {spec:?}, window {window}, upsampler {meta:?}"
        )));
    }
    Ok(spec)
}

/// The layout and every parameter in `FdatLayoutSpec::parameter_counts` order.
pub fn load(sd: &StateDict<'_>) -> Result<(FdatLayoutSpec, Vec<Tensor>)> {
    let unshuffle = sd.contains("conv_first.1.weight");
    let spec = layout(sd, unshuffle)?;
    let [d, heads, ffn, aim] =
        [spec.embed_dim, spec.heads, spec.ffn_dim, spec.aim_dim].map(|v| v as usize);
    let tokens = (FDAT_WINDOW * FDAT_WINDOW) as usize;
    let cin = (3 * spec.unshuffle * spec.unshuffle) as usize;
    let take = |key: &str, shape: &[usize]| -> Result<Tensor> {
        let tensor = sd.take(key)?;
        if tensor.dims() != shape {
            return Err(unsupported(format!(
                "Size mismatch for {key}: the checkpoint has {:?}, the FDAT model expects {shape:?}",
                tensor.dims()
            )));
        }
        Ok(tensor)
    };
    let conv = |key: &str, cout, cin| -> Result<Tensor> {
        Ok(take(key, &[cout, cin, 3, 3])?.permute((0, 2, 3, 1))?)
    };

    let first = if unshuffle {
        "conv_first.1"
    } else {
        "conv_first"
    };
    let mut out = vec![
        conv(&format!("{first}.weight"), d, cin)?,
        take(&format!("{first}.bias"), &[d])?,
    ];
    for group in 0..spec.groups {
        for block in 0..spec.depth {
            let at = |name: &str| format!("groups.{group}.blocks.{block}.{name}");
            let spatial = block % 2 == 0;
            out.push(take(&at("n1.weight"), &[d])?);
            out.push(take(&at("n1.bias"), &[d])?);
            out.push(take(&at("attn.qkv.weight"), &[3 * d, d])?);
            out.push(if spatial {
                take(&at("attn.bias"), &[heads, tokens, tokens])?
            } else {
                take(&at("attn.temp"), &[heads, 1, 1])?
            });
            out.push(take(&at("attn.proj.weight"), &[d, d])?);
            out.push(take(&at("attn.proj.bias"), &[d])?);
            out.push(take(&at("conv.0.weight"), &[d, 1, 3, 3])?);
            // Every block stores both maps and uses one.
            let reduce = take(&at("inter.cg.1.weight"), &[aim, d, 1, 1])?;
            let expand = take(&at("inter.cg.3.weight"), &[d, aim, 1, 1])?;
            let gate = take(&at("inter.sg.0.weight"), &[1, d, 1, 1])?;
            if spatial {
                out.extend([reduce, expand]);
            } else {
                out.push(gate);
            }
            out.push(take(&at("n2.weight"), &[d])?);
            out.push(take(&at("n2.bias"), &[d])?);
            out.push(take(&at("ffn.fc1.weight"), &[ffn, d])?);
            out.push(take(&at("ffn.smix.weight"), &[ffn, 1, 3, 3])?);
            out.push(take(&at("ffn.fc2.weight"), &[d, ffn])?);
        }
        out.push(conv(&format!("groups.{group}.conv.weight"), d, d)?);
    }
    out.push(conv("conv_after.weight", d, d)?);
    out.push(take("upsampler.0.weight", &[d, d, 4, 4])?);
    out.push(take("upsampler.0.bias", &[d])?);
    out.push(take("upsampler.2.weight", &[d, 3, 4, 4])?);
    out.push(take("upsampler.2.bias", &[3])?);
    out.push(conv("upsampler.3.weight", 3, 3)?);
    out.push(take("upsampler.3.bias", &[3])?);
    Ok((spec, out))
}
