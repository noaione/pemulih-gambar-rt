//! Pack a DAT2 checkpoint into the native FP32 layout: all 180-channel
//! tensors are stored in the six-head slot layout (32 slots per head, two
//! zero padding slots), dense convolutions in cuDNN's NHWC KRSC order, and
//! norm1/norm2 affine parameters folded into the following linear layers.

use candle_core::{DType, Tensor};
use umzi_common::schema::{DAT2_CONFIG, dat2_slot};
use umzi_common::ModelFamily;

use crate::archs::dat2::{BatchNorm, Block, Conv, Dat2Model, Norm, PosBias, GROUPS};
use crate::pack::Weights;
use crate::{Model, Result, unsupported};

const DIM: usize = 180;
const PAD: usize = 192;
const QKV: usize = 576;
const HIDDEN: usize = 384;
const POS: usize = 945 * 3;

fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    let out = tensor
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    if !out.iter().all(|v| v.is_finite()) {
        return Err(unsupported("Non-finite parameter"));
    }
    Ok(out)
}

fn put(weights: &mut Weights, data: &[f32]) -> Result<()> {
    if !data.iter().all(|v| v.is_finite()) {
        return Err(unsupported("Non-finite parameter"));
    }
    weights.write(data.iter().flat_map(|v| v.to_le_bytes()));
    Ok(())
}

fn map_slots(map: &mut [f32], src: &[f32]) -> Result<()> {
    if src.len() != DIM {
        return Err(unsupported("Unexpected DAT2 channel tensor"));
    }
    for (c, &value) in src.iter().enumerate() {
        map[dat2_slot(c)] = value;
    }
    Ok(())
}

fn pack_norm_pair(weights: &mut Weights, norm: &Norm) -> Result<()> {
    let gamma = values(&norm.weight)?;
    let beta = values(&norm.bias)?;
    let mut g = vec![0f32; PAD];
    let mut b = vec![0f32; PAD];
    map_slots(&mut g, &gamma)?;
    map_slots(&mut b, &beta)?;
    put(weights, &g)?;
    put(weights, &b)
}

fn pack_conv_bias(weights: &mut Weights, conv: &Conv, pad: usize, slot_map: bool) -> Result<()> {
    let src = values(&conv.bias)?;
    let mut out = vec![0f32; pad];
    if slot_map {
        map_slots(&mut out, &src)?;
    } else {
        out[..src.len()].copy_from_slice(&src);
    }
    put(weights, &out)
}

fn pack_conv_krsc(
    weights: &mut Weights,
    conv: &Conv,
    cout: usize,
    cin: usize,
    cout_pad: usize,
    cin_pad: usize,
    out_slots: bool,
    in_slots: bool,
) -> Result<()> {
    let src = values(&conv.weight)?;
    if src.len() != cout * cin * 9 {
        return Err(unsupported("Unexpected DAT2 convolution weight size"));
    }
    let mut dst = vec![0f32; cout_pad * 9 * cin_pad];
    for o in 0..cout {
        let o_slot = if out_slots { dat2_slot(o) } else { o };
        for i in 0..cin {
            let i_slot = if in_slots { dat2_slot(i) } else { i };
            for tap in 0..9 {
                dst[(o_slot * 9 + tap) * cin_pad + i_slot] = src[(o * cin + i) * 9 + tap];
            }
        }
    }
    put(weights, &dst)
}

fn pack_linear_padded(
    weights: &mut Weights,
    weight: &[f32],
    bias: &[f32],
    cout: usize,
    out_row: impl Fn(usize) -> Option<usize>,
    n_pad: usize,
    norm: Option<(&[f32], &[f32])>,
) -> Result<()> {
    if weight.len() != cout * DIM || bias.len() != cout {
        return Err(unsupported("Unexpected DAT2 linear weight size"));
    }
    let mut dst = vec![0f32; n_pad * PAD];
    let mut dst_bias = vec![0f32; n_pad];
    let gamma = norm.map(|n| n.0);
    let beta = norm.map(|n| n.1);
    for o in 0..cout {
        let Some(row) = out_row(o) else { continue };
        let mut beta_sum = 0f32;
        for i in 0..DIM {
            let w = weight[o * DIM + i];
            let scaled = match gamma {
                Some(g) => w * g[i],
                None => w,
            };
            dst[row * PAD + dat2_slot(i)] = scaled;
            if let Some(be) = beta {
                beta_sum += w * be[i];
            }
        }
        dst_bias[row] = bias[o] + beta_sum;
    }
    put(weights, &dst)?;
    put(weights, &dst_bias)
}

fn fold_bn(bn: &BatchNorm, conv_bias: &[f32], channels: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let gamma = values(&bn.weight)?;
    let beta = values(&bn.bias)?;
    let mean = values(&bn.running_mean)?;
    let var = values(&bn.running_var)?;
    if gamma.len() != channels || conv_bias.len() != channels {
        return Err(unsupported("Unexpected DAT2 BatchNorm size"));
    }
    let mut scale = vec![0f32; channels];
    let mut out_bias = vec![0f32; channels];
    for c in 0..channels {
        let factor = gamma[c] / (var[c] + 1e-5).sqrt();
        scale[c] = factor;
        out_bias[c] = (conv_bias[c] - mean[c]) * factor + beta[c];
    }
    Ok((scale, out_bias))
}

fn pack_depthwise(
    weights: &mut Weights,
    weight: &Tensor,
    bias: &Tensor,
    channels: usize,
    bn: Option<&BatchNorm>,
) -> Result<()> {
    let src = values(weight)?;
    let src_bias = values(bias)?;
    if src.len() != channels * 9 || src_bias.len() != channels {
        return Err(unsupported("Unexpected DAT2 depthwise weight size"));
    }
    let (scale, out_bias) = match bn {
        Some(bn) => fold_bn(bn, &src_bias, channels)?,
        None => (vec![1f32; channels], src_bias),
    };
    let mut dst = vec![0f32; 9 * PAD];
    let mut dst_bias = vec![0f32; PAD];
    for c in 0..channels {
        let slot = dat2_slot(c);
        for tap in 0..9 {
            dst[tap * PAD + slot] = src[c * 9 + tap] * scale[c];
        }
        dst_bias[slot] = out_bias[c];
    }
    put(weights, &dst)?;
    put(weights, &dst_bias)
}

fn pack_channel_interaction(weights: &mut Weights, block: &Block) -> Result<()> {
    let ci_bias = values(&block.ci_b1)?;
    let (scale, bias1) = fold_bn(&block.ci_bn, &ci_bias, 22)?;
    let w1 = values(&block.ci_w1)?;
    if w1.len() != 22 * DIM {
        return Err(unsupported("Unexpected DAT2 channel interaction size"));
    }
    let mut dst_w1 = vec![0f32; 22 * PAD];
    for o in 0..22 {
        for i in 0..DIM {
            dst_w1[o * PAD + dat2_slot(i)] = w1[o * DIM + i] * scale[o];
        }
    }
    put(weights, &dst_w1)?;
    put(weights, &bias1)?;

    let w2 = values(&block.ci_w2)?;
    let b2 = values(&block.ci_b2)?;
    if w2.len() != DIM * 22 {
        return Err(unsupported("Unexpected DAT2 channel interaction size"));
    }
    let mut dst_w2 = vec![0f32; PAD * 22];
    let mut dst_b2 = vec![0f32; PAD];
    for o in 0..DIM {
        let slot = dat2_slot(o);
        dst_w2[slot * 22..(slot + 1) * 22].copy_from_slice(&w2[o * 22..(o + 1) * 22]);
        dst_b2[slot] = b2[o];
    }
    put(weights, &dst_w2)?;
    put(weights, &dst_b2)
}

fn pack_spatial_interaction(weights: &mut Weights, block: &Block) -> Result<()> {
    let si_bias = values(&block.si_b1)?;
    let (scale, bias1) = fold_bn(&block.si_bn, &si_bias, 11)?;
    let w1 = values(&block.si_w1)?;
    if w1.len() != 11 * DIM {
        return Err(unsupported("Unexpected DAT2 spatial interaction size"));
    }
    let mut dst_w1 = vec![0f32; 11 * PAD];
    for o in 0..11 {
        for i in 0..DIM {
            dst_w1[o * PAD + dat2_slot(i)] = w1[o * DIM + i] * scale[o];
        }
    }
    put(weights, &dst_w1)?;
    put(weights, &bias1)?;
    put(weights, &values(&block.si_w2)?)?;
    put(weights, &values(&block.si_b2)?)
}

fn linear_f32(x: &[f32], w: &[f32], b: &[f32], out: usize, inp: usize) -> Vec<f32> {
    let mut y = vec![0f32; out];
    for o in 0..out {
        let mut sum = b[o];
        for i in 0..inp {
            sum += w[o * inp + i] * x[i];
        }
        y[o] = sum;
    }
    y
}

fn layernorm_f32(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0f32 / (var + eps).sqrt();
    for i in 0..x.len() {
        x[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

fn relu_vec(x: &mut [f32]) {
    for v in x {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

fn eval_pos_bias(p: &PosBias) -> Result<Vec<f32>> {
    let rpe = values(&p.rpe)?;
    if rpe.len() != 945 * 2 {
        return Err(unsupported("Unexpected DAT2 rpe_biases size"));
    }
    let proj_w = values(&p.proj_w)?;
    let proj_b = values(&p.proj_b)?;
    let ln1_w = values(&p.ln1_w)?;
    let ln1_b = values(&p.ln1_b)?;
    let lin1_w = values(&p.lin1_w)?;
    let lin1_b = values(&p.lin1_b)?;
    let ln2_w = values(&p.ln2_w)?;
    let ln2_b = values(&p.ln2_b)?;
    let lin2_w = values(&p.lin2_w)?;
    let lin2_b = values(&p.lin2_b)?;
    let ln3_w = values(&p.ln3_w)?;
    let ln3_b = values(&p.ln3_b)?;
    let lin3_w = values(&p.lin3_w)?;
    let lin3_b = values(&p.lin3_b)?;
    let mut table = Vec::with_capacity(945 * 3);
    for idx in 0..945 {
        let x = [rpe[idx * 2], rpe[idx * 2 + 1]];
        let mut h = linear_f32(&x, &proj_w, &proj_b, 5, 2);
        layernorm_f32(&mut h, &ln1_w, &ln1_b, 1e-5);
        relu_vec(&mut h);
        let mut h = linear_f32(&h, &lin1_w, &lin1_b, 5, 5);
        layernorm_f32(&mut h, &ln2_w, &ln2_b, 1e-5);
        relu_vec(&mut h);
        let mut h = linear_f32(&h, &lin2_w, &lin2_b, 5, 5);
        layernorm_f32(&mut h, &ln3_w, &ln3_b, 1e-5);
        relu_vec(&mut h);
        let out = linear_f32(&h, &lin3_w, &lin3_b, 3, 5);
        table.extend_from_slice(&out);
    }
    Ok(table)
}

fn pack_pos_pair(weights: &mut Weights, pos: &[PosBias; 2]) -> Result<()> {
    for p in pos {
        let table = eval_pos_bias(p)?;
        debug_assert_eq!(table.len(), POS);
        put(weights, &table)?;
    }
    Ok(())
}

fn pack_block(weights: &mut Weights, block: &Block) -> Result<()> {
    let norm1_g = values(&block.norm1.weight)?;
    let norm1_b = values(&block.norm1.bias)?;
    let norm2_g = values(&block.norm2.weight)?;
    let norm2_b = values(&block.norm2.bias)?;

    pack_linear_padded(
        weights,
        &values(&block.qkv_w)?,
        &values(&block.qkv_b)?,
        540,
        |o| Some((o / DIM) * PAD + dat2_slot(o % DIM)),
        QKV,
        Some((&norm1_g, &norm1_b)),
    )?;

    if let Some(pos) = &block.pos {
        pack_pos_pair(weights, pos)?;
    } else if let Some(temp) = &block.temperature {
        let t = values(temp)?;
        if t.len() != 6 {
            return Err(unsupported("Unexpected DAT2 temperature size"));
        }
        put(weights, &t)?;
    } else {
        return Err(unsupported("DAT2 block has neither position bias nor temperature"));
    }

    pack_depthwise(
        weights,
        &block.dwconv_w,
        &block.dwconv_b,
        DIM,
        Some(&block.dwconv_bn),
    )?;
    pack_channel_interaction(weights, block)?;
    pack_spatial_interaction(weights, block)?;

    pack_linear_padded(
        weights,
        &values(&block.proj_w)?,
        &values(&block.proj_b)?,
        DIM,
        |o| Some(dat2_slot(o)),
        PAD,
        None,
    )?;
    pack_linear_padded(
        weights,
        &values(&block.fc1_w)?,
        &values(&block.fc1_b)?,
        360,
        |o| Some((o / DIM) * PAD + dat2_slot(o % DIM)),
        HIDDEN,
        Some((&norm2_g, &norm2_b)),
    )?;
    pack_norm_pair(weights, &block.sg_norm)?;
    pack_depthwise(weights, &block.sg_conv_w, &block.sg_conv_b, DIM, None)?;
    pack_linear_padded(
        weights,
        &values(&block.fc2_w)?,
        &values(&block.fc2_b)?,
        DIM,
        |o| Some(dat2_slot(o)),
        PAD,
        None,
    )
}

pub fn export(model: &Dat2Model) -> Result<Model> {
    if model.groups.len() != GROUPS {
        return Err(unsupported("Unexpected DAT2 residual group count"));
    }
    let mut weights = Weights::default();
    pack_conv_krsc(&mut weights, &model.conv_first, 180, 3, PAD, 8, true, false)?;
    pack_conv_bias(&mut weights, &model.conv_first, PAD, true)?;
    pack_norm_pair(&mut weights, &model.before_rg)?;
    for group in &model.groups {
        for block in &group.blocks {
            pack_block(&mut weights, block)?;
        }
        pack_conv_krsc(
            &mut weights,
            &group.conv,
            DIM,
            DIM,
            PAD,
            PAD,
            true,
            true,
        )?;
        pack_conv_bias(&mut weights, &group.conv, PAD, true)?;
    }
    pack_norm_pair(&mut weights, &model.norm)?;
    pack_conv_krsc(
        &mut weights,
        &model.conv_after_body,
        DIM,
        DIM,
        PAD,
        PAD,
        true,
        true,
    )?;
    pack_conv_bias(&mut weights, &model.conv_after_body, PAD, true)?;
    pack_conv_krsc(
        &mut weights,
        &model.conv_before_upsample,
        64,
        DIM,
        64,
        PAD,
        false,
        true,
    )?;
    pack_conv_bias(&mut weights, &model.conv_before_upsample, 64, false)?;
    for conv in [&model.upsample0, &model.upsample2] {
        pack_conv_krsc(&mut weights, conv, 256, 64, 256, 64, false, false)?;
        pack_conv_bias(&mut weights, conv, 256, false)?;
    }
    pack_conv_krsc(&mut weights, &model.conv_last, 3, 64, 8, 64, false, false)?;
    pack_conv_bias(&mut weights, &model.conv_last, 8, false)?;

    let arch: Vec<u8> = DAT2_CONFIG.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok(Model {
        family: ModelFamily::DAT2.id(),
        schema: ModelFamily::DAT2.expected_schema(),
        sections: vec![(1, arch), (3, weights.bytes)],
    })
}
