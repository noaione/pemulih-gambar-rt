//! Resselt's DAT2: `archs/dat/arch.py` with the fixed 2x/4x-class
//! IllustrationJaNai layout (dim 180, six groups of six dual-attention blocks,
//! split windows 8x32, SGFN expansion 2).

use candle_core::Tensor;

use crate::archs::has_all;
use crate::checkpoint::State;
use crate::torch::StateDict;
use crate::{Result, unsupported};

pub const GROUPS: usize = 6;
pub const DEPTH: usize = 6;

pub fn detect(state: &State) -> bool {
    has_all(
        state,
        &[
            "conv_first.weight",
            "before_RG.1.weight",
            "layers.0.blocks.0.attn.qkv.weight",
            "layers.0.blocks.0.ffn.sg.conv.weight",
            "layers.5.blocks.5.norm2.weight",
            "conv_last.weight",
        ],
    )
}

pub struct Conv {
    pub weight: Tensor,
    pub bias: Tensor,
}

pub struct Norm {
    pub weight: Tensor,
    pub bias: Tensor,
}

pub struct BatchNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub running_mean: Tensor,
    pub running_var: Tensor,
}

pub struct PosBias {
    pub proj_w: Tensor,
    pub proj_b: Tensor,
    pub ln1_w: Tensor,
    pub ln1_b: Tensor,
    pub lin1_w: Tensor,
    pub lin1_b: Tensor,
    pub ln2_w: Tensor,
    pub ln2_b: Tensor,
    pub lin2_w: Tensor,
    pub lin2_b: Tensor,
    pub ln3_w: Tensor,
    pub ln3_b: Tensor,
    pub lin3_w: Tensor,
    pub lin3_b: Tensor,
    pub rpe: Tensor,
}

pub struct Block {
    pub norm1: Norm,
    pub norm2: Norm,
    pub qkv_w: Tensor,
    pub qkv_b: Tensor,
    pub dwconv_w: Tensor,
    pub dwconv_b: Tensor,
    pub dwconv_bn: BatchNorm,
    pub ci_w1: Tensor,
    pub ci_b1: Tensor,
    pub ci_bn: BatchNorm,
    pub ci_w2: Tensor,
    pub ci_b2: Tensor,
    pub si_w1: Tensor,
    pub si_b1: Tensor,
    pub si_bn: BatchNorm,
    pub si_w2: Tensor,
    pub si_b2: Tensor,
    pub proj_w: Tensor,
    pub proj_b: Tensor,
    pub fc1_w: Tensor,
    pub fc1_b: Tensor,
    pub sg_norm: Norm,
    pub sg_conv_w: Tensor,
    pub sg_conv_b: Tensor,
    pub fc2_w: Tensor,
    pub fc2_b: Tensor,
    pub temperature: Option<Tensor>,
    pub pos: Option<[PosBias; 2]>,
}

pub struct Group {
    pub blocks: Vec<Block>,
    pub conv: Conv,
}

pub struct Dat2Model {
    pub conv_first: Conv,
    pub before_rg: Norm,
    pub groups: Vec<Group>,
    pub norm: Norm,
    pub conv_after_body: Conv,
    pub conv_before_upsample: Conv,
    pub upsample0: Conv,
    pub upsample2: Conv,
    pub conv_last: Conv,
}

pub fn shifted_block(group: usize, block: usize) -> bool {
    (group.is_multiple_of(2) && block == 2) || (group % 2 == 1 && (block == 0 || block == 4))
}

fn take(sd: &StateDict<'_>, key: &str, shape: &[usize]) -> Result<Tensor> {
    let tensor = sd.take(key)?;
    if tensor.dims() != shape {
        return Err(unsupported(format!(
            "Size mismatch for {key}: the checkpoint has {:?}, the DAT2 model expects {shape:?}",
            tensor.dims()
        )));
    }
    Ok(tensor)
}

fn conv(sd: &StateDict<'_>, prefix: &str, weight: &[usize], bias: usize) -> Result<Conv> {
    Ok(Conv {
        weight: take(sd, &format!("{prefix}.weight"), weight)?,
        bias: take(sd, &format!("{prefix}.bias"), &[bias])?,
    })
}

fn norm(sd: &StateDict<'_>, prefix: &str, channels: usize) -> Result<Norm> {
    Ok(Norm {
        weight: take(sd, &format!("{prefix}.weight"), &[channels])?,
        bias: take(sd, &format!("{prefix}.bias"), &[channels])?,
    })
}

fn batch_norm(sd: &StateDict<'_>, prefix: &str, channels: usize) -> Result<BatchNorm> {
    let _tracked = take(sd, &format!("{prefix}.num_batches_tracked"), &[])?;
    Ok(BatchNorm {
        weight: take(sd, &format!("{prefix}.weight"), &[channels])?,
        bias: take(sd, &format!("{prefix}.bias"), &[channels])?,
        running_mean: take(sd, &format!("{prefix}.running_mean"), &[channels])?,
        running_var: take(sd, &format!("{prefix}.running_var"), &[channels])?,
    })
}

fn linear(
    sd: &StateDict<'_>,
    prefix: &str,
    out_features: usize,
    in_features: usize,
) -> Result<(Tensor, Tensor)> {
    Ok((
        take(
            sd,
            &format!("{prefix}.weight"),
            &[out_features, in_features],
        )?,
        take(sd, &format!("{prefix}.bias"), &[out_features])?,
    ))
}

fn pos_bias(sd: &StateDict<'_>, prefix: &str) -> Result<PosBias> {
    let proj_w = take(sd, &format!("{prefix}.pos.pos_proj.weight"), &[5, 2])?;
    let proj_b = take(sd, &format!("{prefix}.pos.pos_proj.bias"), &[5])?;
    let ln1_w = take(sd, &format!("{prefix}.pos.pos1.0.weight"), &[5])?;
    let ln1_b = take(sd, &format!("{prefix}.pos.pos1.0.bias"), &[5])?;
    let lin1_w = take(sd, &format!("{prefix}.pos.pos1.2.weight"), &[5, 5])?;
    let lin1_b = take(sd, &format!("{prefix}.pos.pos1.2.bias"), &[5])?;
    let ln2_w = take(sd, &format!("{prefix}.pos.pos2.0.weight"), &[5])?;
    let ln2_b = take(sd, &format!("{prefix}.pos.pos2.0.bias"), &[5])?;
    let lin2_w = take(sd, &format!("{prefix}.pos.pos2.2.weight"), &[5, 5])?;
    let lin2_b = take(sd, &format!("{prefix}.pos.pos2.2.bias"), &[5])?;
    let ln3_w = take(sd, &format!("{prefix}.pos.pos3.0.weight"), &[5])?;
    let ln3_b = take(sd, &format!("{prefix}.pos.pos3.0.bias"), &[5])?;
    let lin3_w = take(sd, &format!("{prefix}.pos.pos3.2.weight"), &[3, 5])?;
    let lin3_b = take(sd, &format!("{prefix}.pos.pos3.2.bias"), &[3])?;
    let rpe = take(sd, &format!("{prefix}.rpe_biases"), &[945, 2])?;
    let _index = take(
        sd,
        &format!("{prefix}.relative_position_index"),
        &[256, 256],
    )?;
    Ok(PosBias {
        proj_w,
        proj_b,
        ln1_w,
        ln1_b,
        lin1_w,
        lin1_b,
        ln2_w,
        ln2_b,
        lin2_w,
        lin2_b,
        ln3_w,
        ln3_b,
        lin3_w,
        lin3_b,
        rpe,
    })
}

fn load_block(sd: &StateDict<'_>, group: usize, block: usize) -> Result<Block> {
    let prefix = format!("layers.{group}.blocks.{block}");
    let attn = format!("{prefix}.attn");
    let ffn = format!("{prefix}.ffn");
    let spatial = block.is_multiple_of(2);
    let (qkv_w, qkv_b) = linear(sd, &format!("{attn}.qkv"), 540, 180)?;
    let (proj_w, proj_b) = linear(sd, &format!("{attn}.proj"), 180, 180)?;
    let (fc1_w, fc1_b) = linear(sd, &format!("{ffn}.fc1"), 360, 180)?;
    let (fc2_w, fc2_b) = linear(sd, &format!("{ffn}.fc2"), 180, 180)?;
    let dwconv = conv(sd, &format!("{attn}.dwconv.0"), &[180, 1, 3, 3], 180)?;
    let dwconv_bn = batch_norm(sd, &format!("{attn}.dwconv.1"), 180)?;
    let ci1 = conv(
        sd,
        &format!("{attn}.channel_interaction.1"),
        &[22, 180, 1, 1],
        22,
    )?;
    let ci_bn = batch_norm(sd, &format!("{attn}.channel_interaction.2"), 22)?;
    let ci2 = conv(
        sd,
        &format!("{attn}.channel_interaction.4"),
        &[180, 22, 1, 1],
        180,
    )?;
    let si1 = conv(
        sd,
        &format!("{attn}.spatial_interaction.0"),
        &[11, 180, 1, 1],
        11,
    )?;
    let si_bn = batch_norm(sd, &format!("{attn}.spatial_interaction.1"), 11)?;
    let si2 = conv(
        sd,
        &format!("{attn}.spatial_interaction.3"),
        &[1, 11, 1, 1],
        1,
    )?;
    let (ci_w1, ci_b1, ci_w2, ci_b2) = (ci1.weight, ci1.bias, ci2.weight, ci2.bias);
    let (si_w1, si_b1, si_w2, si_b2) = (si1.weight, si1.bias, si2.weight, si2.bias);

    let (temperature, pos) = if spatial {
        if shifted_block(group, block) {
            let _mask0 = take(sd, &format!("{attn}.attn_mask_0"), &[16, 256, 256])?;
            let _mask1 = take(sd, &format!("{attn}.attn_mask_1"), &[16, 256, 256])?;
        }
        let p0 = pos_bias(sd, &format!("{attn}.attns.0"))?;
        let p1 = pos_bias(sd, &format!("{attn}.attns.1"))?;
        (None, Some([p0, p1]))
    } else {
        let temperature = take(sd, &format!("{attn}.temperature"), &[6, 1, 1])?;
        (Some(temperature), None)
    };

    let sg_conv = conv(sd, &format!("{ffn}.sg.conv"), &[180, 1, 3, 3], 180)?;

    Ok(Block {
        norm1: norm(sd, &format!("{prefix}.norm1"), 180)?,
        norm2: norm(sd, &format!("{prefix}.norm2"), 180)?,
        qkv_w,
        qkv_b,
        dwconv_w: dwconv.weight,
        dwconv_b: dwconv.bias,
        dwconv_bn,
        ci_w1,
        ci_b1,
        ci_bn,
        ci_w2,
        ci_b2,
        si_w1,
        si_b1,
        si_bn,
        si_w2,
        si_b2,
        proj_w,
        proj_b,
        fc1_w,
        fc1_b,
        sg_norm: norm(sd, &format!("{ffn}.sg.norm"), 180)?,
        sg_conv_w: sg_conv.weight,
        sg_conv_b: sg_conv.bias,
        fc2_w,
        fc2_b,
        temperature,
        pos,
    })
}

pub fn load(sd: &StateDict<'_>) -> Result<Dat2Model> {
    let conv_first = conv(sd, "conv_first", &[180, 3, 3, 3], 180)?;
    let before_rg = norm(sd, "before_RG.1", 180)?;
    let mut groups = Vec::with_capacity(GROUPS);
    for group in 0..GROUPS {
        let mut blocks = Vec::with_capacity(DEPTH);
        for block in 0..DEPTH {
            blocks.push(load_block(sd, group, block)?);
        }
        let conv = conv(sd, &format!("layers.{group}.conv"), &[180, 180, 3, 3], 180)?;
        groups.push(Group { blocks, conv });
    }
    let norm = norm(sd, "norm", 180)?;
    let conv_after_body = conv(sd, "conv_after_body", &[180, 180, 3, 3], 180)?;
    let conv_before_upsample = conv(sd, "conv_before_upsample.0", &[64, 180, 3, 3], 64)?;
    let upsample0 = conv(sd, "upsample.0", &[256, 64, 3, 3], 256)?;
    let upsample2 = conv(sd, "upsample.2", &[256, 64, 3, 3], 256)?;
    let conv_last = conv(sd, "conv_last", &[3, 64, 3, 3], 3)?;
    Ok(Dat2Model {
        conv_first,
        before_rg,
        groups,
        norm,
        conv_after_body,
        conv_before_upsample,
        upsample0,
        upsample2,
        conv_last,
    })
}
