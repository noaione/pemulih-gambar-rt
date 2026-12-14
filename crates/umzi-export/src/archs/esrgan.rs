//! Resselt's ESRGAN: `archs/esrgan/__init__.py` (detection, new-to-old key
//! mapping, and config read from tensor shapes) and `archs/esrgan/arch.py`.

use std::collections::BTreeMap;

use candle_nn::VarBuilder;

use crate::archs::has_all;
use crate::checkpoint::State;
use crate::torch::{Conv2d, StateDict, conv2d, padding};
use crate::{Result, unsupported};

pub fn detect(state: &State) -> bool {
    has_all(state, &["model.0.weight", "model.1.sub.0.RDB1.conv1.0.weight"])
        || has_all(
            state,
            &[
                "conv_first.weight",
                "body.0.rdb1.conv1.weight",
                "conv_body.weight",
                "conv_last.weight",
            ],
        )
        || has_all(
            state,
            &[
                "conv_first.weight",
                "RRDB_trunk.0.RDB1.conv1.weight",
                "trunk_conv.weight",
                "conv_last.weight",
            ],
        )
        || has_all(
            state,
            &["model.0.weight", "model.1.sub.0.RDB1.conv1x1.weight"],
        )
}

fn parse_rdb_key(key: &str) -> Option<(usize, usize, usize, &str)> {
    let rest = key
        .strip_prefix("body.")
        .or_else(|| key.strip_prefix("RRDB_trunk."))?;
    let mut parts = rest.split('.');
    let block = parts.next()?.parse::<usize>().ok()?;
    let rdb_str = parts.next()?;
    let rdb = rdb_str
        .strip_prefix("rdb")
        .or_else(|| rdb_str.strip_prefix("RDB"))?
        .parse::<usize>()
        .ok()?;
    let conv_str = parts.next()?;
    let conv = conv_str.strip_prefix("conv")?.parse::<usize>().ok()?;
    let kind = parts.next()?;
    if parts.next().is_some() || !(1..=3).contains(&rdb) || !(1..=5).contains(&conv) {
        return None;
    }
    Some((block, rdb, conv, kind))
}

fn parse_upconv_key(key: &str) -> Option<(usize, &str)> {
    let rest = key
        .strip_prefix("conv_up")
        .or_else(|| key.strip_prefix("upconv"))?;
    let (idx_str, kind) = rest.split_once('.')?;
    let idx = idx_str.parse::<usize>().ok()?;
    Some((idx, kind))
}

/// Normalize new-arch (Real-ESRGAN / BSRGAN) keys to old-arch `model.*` keys.
pub fn normalize_state(state: &State) -> Result<State> {
    if !state.contains_key("conv_first.weight") {
        return Ok(state.clone());
    }
    let mut max_block: Option<usize> = None;
    for key in state.keys() {
        if let Some((block, _, _, _)) = parse_rdb_key(key) {
            max_block = Some(max_block.map_or(block, |prev| prev.max(block)));
        }
    }
    let num_blocks = max_block
        .ok_or_else(|| unsupported("Cannot determine ESRGAN block count"))?
        + 1;

    let mut out: State = BTreeMap::new();
    let mut max_upconv = 0usize;
    for (key, tensor) in state {
        let mapped = match key.as_str() {
            "conv_first.weight" => "model.0.weight".to_string(),
            "conv_first.bias" => "model.0.bias".to_string(),
            "trunk_conv.weight" | "conv_body.weight" => {
                format!("model.1.sub.{num_blocks}.weight")
            }
            "trunk_conv.bias" | "conv_body.bias" => {
                format!("model.1.sub.{num_blocks}.bias")
            }
            _ => {
                if let Some((block, rdb, conv, kind)) = parse_rdb_key(key) {
                    format!("model.1.sub.{block}.RDB{rdb}.conv{conv}.0.{kind}")
                } else if let Some((idx, kind)) = parse_upconv_key(key) {
                    max_upconv = max_upconv.max(idx * 3);
                    format!("model.{}.{kind}", idx * 3)
                } else {
                    key.clone()
                }
            }
        };
        if mapped == *key
            && !matches!(
                key.as_str(),
                "HRconv.weight"
                    | "conv_hr.weight"
                    | "HRconv.bias"
                    | "conv_hr.bias"
                    | "conv_last.weight"
                    | "conv_last.bias"
            )
        {
            return Err(unsupported(format!("Unexpected ESRGAN tensor key: {key}")));
        }
        if matches!(
            key.as_str(),
            "HRconv.weight"
                | "conv_hr.weight"
                | "HRconv.bias"
                | "conv_hr.bias"
                | "conv_last.weight"
                | "conv_last.bias"
        ) {
            continue;
        }
        out.insert(mapped, tensor.clone());
    }
    for (key, tensor) in state {
        let mapped = match key.as_str() {
            "HRconv.weight" | "conv_hr.weight" => format!("model.{}.weight", max_upconv + 2),
            "HRconv.bias" | "conv_hr.bias" => format!("model.{}.bias", max_upconv + 2),
            "conv_last.weight" => format!("model.{}.weight", max_upconv + 4),
            "conv_last.bias" => format!("model.{}.bias", max_upconv + 4),
            _ => continue,
        };
        out.insert(mapped, tensor.clone());
    }
    Ok(out)
}

#[derive(Debug)]
pub struct ResidualDenseBlock5C {
    pub convs: [Conv2d; 5],
}

impl ResidualDenseBlock5C {
    fn new(nf: usize, gc: usize, vb: VarBuilder) -> Result<Self> {
        let c1 = conv2d(nf, gc, 3, padding(1), vb.pp("conv1").pp(0))?;
        let c2 = conv2d(nf + gc, gc, 3, padding(1), vb.pp("conv2").pp(0))?;
        let c3 = conv2d(nf + 2 * gc, gc, 3, padding(1), vb.pp("conv3").pp(0))?;
        let c4 = conv2d(nf + 3 * gc, gc, 3, padding(1), vb.pp("conv4").pp(0))?;
        let c5 = conv2d(nf + 4 * gc, nf, 3, padding(1), vb.pp("conv5").pp(0))?;
        Ok(Self {
            convs: [c1, c2, c3, c4, c5],
        })
    }
}

#[derive(Debug)]
pub struct Rrdb {
    pub rdbs: [ResidualDenseBlock5C; 3],
}

impl Rrdb {
    fn new(nf: usize, gc: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            rdbs: [
                ResidualDenseBlock5C::new(nf, gc, vb.pp("RDB1"))?,
                ResidualDenseBlock5C::new(nf, gc, vb.pp("RDB2"))?,
                ResidualDenseBlock5C::new(nf, gc, vb.pp("RDB3"))?,
            ],
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Args {
    pub in_nc: usize,
    pub out_nc: usize,
    pub num_filters: usize,
    pub growth_channels: usize,
    pub num_blocks: usize,
    pub internal_scale: usize,
    pub upsample_stages: usize,
    pub shuffle_factor: usize,
    pub net_scale: usize,
}

#[derive(Debug)]
pub struct RRDBNet {
    pub args: Args,
    pub conv_first: Conv2d,
    pub blocks: Vec<Rrdb>,
    pub conv_body: Conv2d,
    pub upconvs: Vec<Conv2d>,
    pub hr_conv0: Conv2d,
    pub hr_conv1: Conv2d,
}

pub fn load(state: &State) -> Result<RRDBNet> {
    if state.keys().any(|k| k.contains(".conv1x1.")) {
        return Err(unsupported("ESRGAN+ (conv1x1) is not supported"));
    }
    let normalized = normalize_state(state)?;
    let sd = StateDict::new(&normalized);

    let model_seq_len = sd.seq_len("model");
    if model_seq_len < 5 || !(model_seq_len - 5).is_multiple_of(3) {
        return Err(unsupported(format!(
            "Unsupported ESRGAN model sequence length {model_seq_len}"
        )));
    }
    let upsample_stages = (model_seq_len - 5) / 3;
    if upsample_stages > 3 {
        return Err(unsupported(format!(
            "Unsupported ESRGAN upsample stage count {upsample_stages}"
        )));
    }
    let internal_scale = 1usize << upsample_stages;
    let in_nc_internal = sd.dim("model.0.weight", 1)?;
    let num_filters = sd.dim("model.0.weight", 0)?;
    let growth_channels = sd.dim("model.1.sub.0.RDB1.conv1.0.weight", 0)?;
    let out_nc = sd.dim(&format!("model.{}.weight", model_seq_len - 1), 0)?;
    let sub_len = sd.seq_len("model.1.sub");
    if sub_len < 2 {
        return Err(unsupported("ESRGAN body must contain at least 1 RRDB"));
    }
    let num_blocks = sub_len - 1;

    let shuffle_factor = if in_nc_internal == out_nc * 4 {
        2
    } else if in_nc_internal == out_nc * 16 {
        4
    } else {
        1
    };
    if !internal_scale.is_multiple_of(shuffle_factor) {
        return Err(unsupported(format!(
            "ESRGAN internal scale {internal_scale} is not divisible by shuffle factor {shuffle_factor}"
        )));
    }
    let in_nc = in_nc_internal / (shuffle_factor * shuffle_factor);
    let net_scale = internal_scale / shuffle_factor;

    let vb = sd.vb().pp("model");
    let conv_first = conv2d(in_nc_internal, num_filters, 3, padding(1), vb.pp(0))?;
    let sub = vb.pp(1).pp("sub");
    let mut blocks = Vec::with_capacity(num_blocks);
    for i in 0..num_blocks {
        blocks.push(Rrdb::new(num_filters, growth_channels, sub.pp(i))?);
    }
    let conv_body = conv2d(num_filters, num_filters, 3, padding(1), sub.pp(num_blocks))?;
    let mut upconvs = Vec::with_capacity(upsample_stages);
    for stage in 0..upsample_stages {
        let idx = 3 + stage * 3;
        upconvs.push(conv2d(num_filters, num_filters, 3, padding(1), vb.pp(idx))?);
    }
    let hr_conv0 = conv2d(
        num_filters,
        num_filters,
        3,
        padding(1),
        vb.pp(model_seq_len - 3),
    )?;
    let hr_conv1 = conv2d(
        num_filters,
        out_nc,
        3,
        padding(1),
        vb.pp(model_seq_len - 1),
    )?;

    sd.finish()?;

    Ok(RRDBNet {
        args: Args {
            in_nc,
            out_nc,
            num_filters,
            growth_channels,
            num_blocks,
            internal_scale,
            upsample_stages,
            shuffle_factor,
            net_scale,
        },
        conv_first,
        blocks,
        conv_body,
        upconvs,
        hr_conv0,
        hr_conv1,
    })
}
